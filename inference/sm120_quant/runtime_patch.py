"""Non-invasive runtime loader and SM120 NVFP4 patcher for MAGI-2-Preview-SM120.

When `MAGI2_CKPT_ROOT` points to a quantized checkpoint produced by `magi2-quant`,
calling `install_magi2_quant_runtime()` automatically:
  1. Loads pre-packed NVFP4/FP8 shards directly without allocating full BF16 weights.
  2. Preserves exact Expert-Parallel (EP) dim-0 slicing for any `ep_size`.
  3. Attaches fused SM120 NVFP4 kernels to:
       - Preview `CoreMultiHeadMoE` (fused Triton `tl.dot_scaled` MH-MoE)
       - Preview `GroupedLinearBase` (FlashInfer `mm_fp4` / `svdquant_linear`)
       - Refiner `BaseLinear` (FlashInfer `mm_fp4` / `svdquant_linear` with K-pad & N-slice)
       - `Qwen35TextEncoder` (`NVFP4LinearModule` for all Transformer linear layers)
  4. Registers `nvfp4-sm120` in `sm120_preview_attention.BACKENDS` and `sm120_options`.
"""

from __future__ import annotations

import gc
import os
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import torch
import torch.nn as nn
from safetensors import safe_open

from inference.sm120_quant.format import (
    FP8_SCALE_SUFFIX,
    FP8_WEIGHT_SUFFIX,
    NVFP4_GLOBAL_SCALE_SUFFIX,
    NVFP4_SCALE_SUFFIX,
    NVFP4_WEIGHT_SUFFIX,
    SMOOTH_SCALE_SUFFIX,
    SVD_L1_SUFFIX,
    SVD_L2_SUFFIX,
    is_quantized_dir,
    load_quant_meta,
    strip_quant_suffix,
)
from inference.sm120_quant.sm120_nvfp4_attention import nvfp4_sm120_attention
from inference.sm120_quant.sm120_nvfp4_linear import NVFP4LinearModule, nvfp4_linear_forward
from inference.sm120_quant.sm120_nvfp4_moe import fused_triton_nvfp4_mh_moe

_INSTALLED = False


def _resolve_module_by_weight_key(model: nn.Module, weight_key: str) -> tuple[nn.Module, str]:
    parts = weight_key.split(".")
    mod = model
    for p in parts[:-1]:
        mod = getattr(mod, p)
    return mod, parts[-1]


def _attach_nvfp4_linear_to_module(
    mod: nn.Module,
    tensors: dict[str, torch.Tensor],
    meta: dict[str, Any],
    device: torch.device,
) -> None:
    """Attach pre-packed NVFP4 buffers to a Preview GroupedLinearBase or Refiner BaseLinear."""
    mod._m2q_meta = meta
    w_q = tensors[NVFP4_WEIGHT_SUFFIX].to(device, non_blocking=True)
    w_sf = tensors[NVFP4_SCALE_SUFFIX].to(device, non_blocking=True)
    w_gs = tensors[NVFP4_GLOBAL_SCALE_SUFFIX].to(device, dtype=torch.float32, non_blocking=True)

    mod.register_buffer("_m2q_w_q", w_q, persistent=False)
    mod.register_buffer("_m2q_w_sf", w_sf, persistent=False)
    mod.register_buffer("_m2q_w_gs", w_gs, persistent=False)

    if SMOOTH_SCALE_SUFFIX in tensors:
        sm = tensors[SMOOTH_SCALE_SUFFIX].to(device, dtype=torch.bfloat16, non_blocking=True)
        mod.register_buffer("_m2q_smooth", sm, persistent=False)
    else:
        mod._m2q_smooth = None

    if SVD_L1_SUFFIX in tensors and SVD_L2_SUFFIX in tensors:
        l1 = tensors[SVD_L1_SUFFIX].to(device, dtype=torch.bfloat16, non_blocking=True)
        l2 = tensors[SVD_L2_SUFFIX].to(device, dtype=torch.bfloat16, non_blocking=True)
        mod.register_buffer("_m2q_svd_l1", l1, persistent=False)
        if mod._m2q_smooth is not None:
            l2t = (mod._m2q_smooth.float().unsqueeze(-1) * l2.float()).to(torch.bfloat16).contiguous()
        else:
            l2t = l2.contiguous()
        mod.register_buffer("_m2q_svd_l2t", l2t, persistent=False)
    else:
        mod._m2q_svd_l1 = None
        mod._m2q_svd_l2t = None

    # Free the dummy BF16 weight parameter to reclaim VRAM
    if hasattr(mod, "weight") and isinstance(mod.weight, nn.Parameter):
        mod.weight = nn.Parameter(torch.empty(0, device=device, dtype=torch.bfloat16), requires_grad=False)


def _read_quant_dir_ep_aware(
    checkpoint_dir: str,
    model: nn.Module | None,
    ep_aware: bool = False,
) -> tuple[dict[str, torch.Tensor], dict[str, dict[str, torch.Tensor]], dict[str, Any]]:
    """Read a quantized safetensors directory, splitting plain vs quantized tensors.

    When `ep_aware=True`, dim-0 slices MoE tensors (both BF16 router/gate and quantized
    NVFP4/FP8 W_gate/W_up/W_down) to the local EP rank's slice before moving to GPU.
    """
    from inference.infra.checkpoint.magi2_checkpointing import read_safetensors_weight_map
    from inference.infra.distributed import psm

    qmeta = load_quant_meta(checkpoint_dir)
    tmeta = qmeta["tensors"]
    weight_map = read_safetensors_weight_map(checkpoint_dir)

    targets: dict[str, torch.Tensor] = {}
    if model is not None:
        targets = dict(model.state_dict())

    ep_size = psm.get_world_size("ep") if ep_aware else 1
    ep_rank = psm.get_local_rank("ep") if ep_aware else 0

    def _slice_dim0_if_moe(handle, full_key: str, base_key: str) -> torch.Tensor:
        if not ep_aware or ep_size <= 1 or ".moe_mlp." not in base_key:
            return handle.get_tensor(full_key)
        is_ep_key = base_key.endswith((
            "moe_mlp.gate",
            "moe_mlp.W_gate",
            "moe_mlp.W_up",
            "moe_mlp.W_down",
            "moe_mlp.router.expert_bias",
            "moe_mlp.router.expert_bias_ema",
        ))
        if not is_ep_key:
            return handle.get_tensor(full_key)
        target = targets.get(base_key)
        if target is None:
            return handle.get_tensor(full_key)
        view = handle.get_slice(full_key)
        real_rows = view.get_shape()[0]
        shard_rows = target.shape[0]
        if shard_rows == real_rows:
            return handle.get_tensor(full_key)
        start = ep_rank * shard_rows
        if start >= real_rows:
            shape = (shard_rows, *view.get_shape()[1:])
            sample = view[0:1]
            return torch.zeros(shape, dtype=sample.dtype)
        rows = slice(start, min(start + shard_rows, real_rows))
        chunk = view[rows]
        if chunk.shape[0] == shard_rows:
            return chunk
        pad = torch.zeros((shard_rows - chunk.shape[0], *chunk.shape[1:]), dtype=chunk.dtype)
        return torch.cat([chunk, pad], dim=0)

    by_shard: dict[str, list[str]] = defaultdict(list)
    for key, path in weight_map.items():
        by_shard[path].append(key)

    def _read_one(item):
        path, keys = item
        plain_p: dict[str, torch.Tensor] = {}
        quant_p: dict[str, dict[str, torch.Tensor]] = defaultdict(dict)
        with safe_open(path, framework="pt", device="cpu") as h:
            for k in keys:
                base, sfx = strip_quant_suffix(k)
                tensor = _slice_dim0_if_moe(h, k, base)
                if sfx is not None and base in tmeta:
                    quant_p[base][sfx] = tensor
                else:
                    plain_p[k] = tensor
        return plain_p, quant_p

    plain_sd: dict[str, torch.Tensor] = {}
    quant_sd: dict[str, dict[str, torch.Tensor]] = defaultdict(dict)
    with ThreadPoolExecutor(max_workers=8) as ex:
        for p_part, q_part in ex.map(_read_one, by_shard.items()):
            plain_sd.update(p_part)
            for base, d in q_part.items():
                quant_sd[base].update(d)

    return plain_sd, quant_sd, qmeta


def _patch_grouped_linear_forward() -> None:
    from inference.model.magi2_preview import GroupedLinearBase, _m_splits_from, _maybe_gather

    if getattr(GroupedLinearBase, "_m2q_patched", False):
        return
    orig_forward = GroupedLinearBase.forward

    def _m2q_grouped_forward(self, input, cu_seqlens=None, m_splits=None, gather_ids=None):
        if hasattr(self, "_m2q_w_q") and input.is_cuda and not torch.is_grad_enabled():
            meta = self._m2q_meta
            num_exp = meta["num_experts"]
            bias_v = (
                self.bias.view(num_exp, meta["orig_out"])
                if self.bias is not None
                else None
            )
            if num_exp == 1:
                return nvfp4_linear_forward(
                    input,
                    self._m2q_w_q[0],
                    self._m2q_w_sf[0],
                    self._m2q_w_gs[0],
                    orig_out=meta["orig_out"],
                    orig_in=meta["orig_in"],
                    pad_out=meta["pad_out"],
                    pad_in=meta["pad_in"],
                    bias=None if bias_v is None else bias_v[0],
                    smooth_scale=None if self._m2q_smooth is None else self._m2q_smooth[0],
                    svd_l1=None if self._m2q_svd_l1 is None else self._m2q_svd_l1[0],
                    svd_l2t_smoothed=None if self._m2q_svd_l2t is None else self._m2q_svd_l2t[0],
                )
            splits = _m_splits_from(cu_seqlens, m_splits)
            x_in = _maybe_gather(input, gather_ids)
            chunks = torch.split(x_in, splits, dim=0)
            outs = []
            for e, c in enumerate(chunks):
                outs.append(
                    nvfp4_linear_forward(
                        c,
                        self._m2q_w_q[e],
                        self._m2q_w_sf[e],
                        self._m2q_w_gs[e],
                        orig_out=meta["orig_out"],
                        orig_in=meta["orig_in"],
                        pad_out=meta["pad_out"],
                        pad_in=meta["pad_in"],
                        bias=None if bias_v is None else bias_v[e],
                        smooth_scale=None if self._m2q_smooth is None else self._m2q_smooth[e],
                        svd_l1=None if self._m2q_svd_l1 is None else self._m2q_svd_l1[e],
                        svd_l2t_smoothed=None if self._m2q_svd_l2t is None else self._m2q_svd_l2t[e],
                    )
                )
            return torch.cat(outs, dim=0)
        return orig_forward(self, input, cu_seqlens=cu_seqlens, m_splits=m_splits, gather_ids=gather_ids)

    GroupedLinearBase.forward = _m2q_grouped_forward
    GroupedLinearBase._m2q_patched = True


def _patch_core_moe_forward() -> None:
    from inference.model.magi2_preview import CoreMultiHeadMoE, _mh_moe_global_sort

    if getattr(CoreMultiHeadMoE, "_m2q_patched", False):
        return
    orig_flash_forward = CoreMultiHeadMoE._flash_forward

    def _m2q_flash_forward(self, x_heads, topk_probs, topk_indices):
        if hasattr(self, "_m2q_wg_q"):
            fixed = os.getenv("MAGI2_SM120_FIXED_COMBINE", "1") == "1"
            routing = _mh_moe_global_sort(
                topk_probs=topk_probs,
                topk_indices=topk_indices,
                num_experts=self.num_experts,
                return_order=fixed,
            )
            gather_ids, probs, expert_offsets = routing[:3]
            return fused_triton_nvfp4_mh_moe(
                x_heads,
                gather_ids,
                probs,
                expert_offsets,
                (self._m2q_wg_q, self._m2q_wg_sf, self._m2q_wg_gs),
                (self._m2q_wu_q, self._m2q_wu_sf, self._m2q_wu_gs),
                (self._m2q_wd_q, self._m2q_wd_sf, self._m2q_wd_gs),
                sorted_order=routing[3] if fixed else None,
            )
        return orig_flash_forward(self, x_heads, topk_probs, topk_indices)

    CoreMultiHeadMoE._flash_forward = _m2q_flash_forward
    CoreMultiHeadMoE._m2q_patched = True


def _patch_refiner_base_linear() -> None:
    from inference.model.magi2_refiner import BaseLinear, NativeMoELinear

    if getattr(BaseLinear, "_m2q_patched", False):
        return
    orig_base_forward = BaseLinear.forward
    orig_moe_forward = NativeMoELinear.forward

    def _m2q_refiner_base_forward(self, input, output_dtype=None, modality_dispatcher=None):
        if hasattr(self, "_m2q_w_q") and input.is_cuda and not torch.is_grad_enabled():
            meta = self._m2q_meta
            target_dtype = input.dtype if output_dtype is None else output_dtype
            out = nvfp4_linear_forward(
                input,
                self._m2q_w_q[0],
                self._m2q_w_sf[0],
                self._m2q_w_gs[0],
                orig_out=meta["orig_out"],
                orig_in=meta["orig_in"],
                pad_out=meta["pad_out"],
                pad_in=meta["pad_in"],
                bias=self.bias,
                smooth_scale=None if self._m2q_smooth is None else self._m2q_smooth[0],
                svd_l1=None if self._m2q_svd_l1 is None else self._m2q_svd_l1[0],
                svd_l2t_smoothed=None if self._m2q_svd_l2t is None else self._m2q_svd_l2t[0],
            )
            return out.to(target_dtype)
        return orig_base_forward(self, input, output_dtype=output_dtype, modality_dispatcher=modality_dispatcher)

    def _m2q_refiner_moe_forward(self, input, output_dtype=None, modality_dispatcher=None):
        if hasattr(self, "_m2q_w_q") and input.is_cuda and not torch.is_grad_enabled():
            meta = self._m2q_meta
            target_dtype = input.dtype if output_dtype is None else output_dtype
            input_list = modality_dispatcher.dispatch(input)
            bias_chunked = self.bias.chunk(self.num_experts, dim=0) if self.bias is not None else None
            for i in range(self.num_experts):
                input_list[i] = nvfp4_linear_forward(
                    input_list[i],
                    self._m2q_w_q[i],
                    self._m2q_w_sf[i],
                    self._m2q_w_gs[i],
                    orig_out=meta["orig_out"],
                    orig_in=meta["orig_in"],
                    pad_out=meta["pad_out"],
                    pad_in=meta["pad_in"],
                    bias=None if bias_chunked is None else bias_chunked[i],
                    smooth_scale=None if self._m2q_smooth is None else self._m2q_smooth[i],
                    svd_l1=None if self._m2q_svd_l1 is None else self._m2q_svd_l1[i],
                    svd_l2t_smoothed=None if self._m2q_svd_l2t is None else self._m2q_svd_l2t[i],
                ).to(target_dtype)
            return modality_dispatcher.undispatch(*input_list)
        return orig_moe_forward(self, input, output_dtype=output_dtype, modality_dispatcher=modality_dispatcher)

    BaseLinear.forward = _m2q_refiner_base_forward
    NativeMoELinear.forward = _m2q_refiner_moe_forward
    BaseLinear._m2q_patched = True


def _patch_preview_attention_and_options() -> None:
    import inference.common.sm120_options as sm120_opt
    import inference.model.sm120_preview_attention as prev_attn

    prev_attn.BACKENDS["nvfp4-sm120"] = nvfp4_sm120_attention

    if not getattr(sm120_opt, "_m2q_patched", False):
        orig_validate = sm120_opt.validate_precision_options

        def _m2q_validate(get_capability, deterministic_algorithms=False):
            # Allow MAGI2_SM120_PREVIEW_ATTN=nvfp4-sm120 cleanly
            saved = os.environ.get("MAGI2_SM120_PREVIEW_ATTN")
            if saved == "nvfp4-sm120":
                if get_capability() != (12, 0):
                    raise ValueError("SM120 is required for MAGI2_SM120_PREVIEW_ATTN=nvfp4-sm120")
                os.environ["MAGI2_SM120_PREVIEW_ATTN"] = "fa2"
                try:
                    return orig_validate(get_capability, deterministic_algorithms=deterministic_algorithms)
                finally:
                    os.environ["MAGI2_SM120_PREVIEW_ATTN"] = saved
            return orig_validate(get_capability, deterministic_algorithms=deterministic_algorithms)

        sm120_opt.validate_precision_options = _m2q_validate
        sm120_opt._m2q_patched = True


def _patch_loaders() -> None:
    import inference.infra.checkpoint.load_checkpoint as lc
    import inference.model.qwen35 as q35
    from inference.infra.checkpoint.magi2_checkpointing import _apply_router_bias_ema
    from inference.utils import env_is_true, print_rank_0

    if getattr(lc, "_m2q_patched", False):
        return

    orig_load_preview = lc.load_magi2_model
    orig_load_refiner = lc.load_magi2_refiner

    def _m2q_load_magi2_model(config):
        ckpt_dir = config.engine_config.load
        if env_is_true("SKIP_LOAD_MODEL") or not is_quantized_dir(ckpt_dir):
            return orig_load_preview(config)

        from inference.common.sm120_options import validate_precision_options
        from inference.model.magi2_preview import Transformer, TransformerLayer

        validate_precision_options(
            lambda: torch.cuda.get_device_capability() if torch.cuda.is_available() else None,
            deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
        )
        device = torch.device(f"cuda:{torch.cuda.current_device()}")
        arch = config.arch_config
        print_rank_0(f"[magi2-quant] Loading pre-quantized preview from {ckpt_dir}")
        model = Transformer(arch, ep_size=config.engine_config.ep_size)

        plain_sd, quant_sd, qmeta = _read_quant_dir_ep_aware(ckpt_dir, model, ep_aware=True)
        plain_sd = _apply_router_bias_ema(plain_sd)
        # Load unquantized tensors (norms, router, mHC, embeddings, biases, adapters)
        model.load_state_dict(plain_sd, strict=False)
        del plain_sd

        # Move small unquantized parameters to GPU, then attach quantized tensors directly on GPU
        tmeta = qmeta["tensors"]
        moe_attached = 0
        dense_attached = 0

        # First zero-size replaced BF16 parameters before moving model to GPU so we save VRAM!
        for base_key in quant_sd:
            mod, attr = _resolve_module_by_weight_key(model, base_key)
            if hasattr(mod, attr) and isinstance(getattr(mod, attr), nn.Parameter):
                setattr(mod, attr, nn.Parameter(torch.empty(0, dtype=torch.bfloat16), requires_grad=False))

        model = model.to(device)

        for base_key, qdict in quant_sd.items():
            meta = tmeta[base_key]
            mod, attr = _resolve_module_by_weight_key(model, base_key)
            fmt = meta["format"]
            if fmt == "nvfp4_moe":
                if not getattr(mod, "has_real_moe_heads", True):
                    continue
                short = {"W_gate": "wg", "W_up": "wu", "W_down": "wd"}[attr]
                mod.register_buffer(f"_m2q_{short}_q", qdict[NVFP4_WEIGHT_SUFFIX].to(device), persistent=False)
                mod.register_buffer(f"_m2q_{short}_sf", qdict[NVFP4_SCALE_SUFFIX].to(device), persistent=False)
                mod.register_buffer(f"_m2q_{short}_gs", qdict[NVFP4_GLOBAL_SCALE_SUFFIX].to(device, dtype=torch.float32), persistent=False)
                moe_attached += 1
            elif fmt == "fp8_moe":
                if not getattr(mod, "has_real_moe_heads", True):
                    continue
                w_fp8 = qdict[FP8_WEIGHT_SUFFIX].view(torch.float8_e4m3fn).to(device)
                sc = qdict[FP8_SCALE_SUFFIX].to(device, dtype=torch.float32)
                setattr(mod, attr, nn.Parameter(w_fp8, requires_grad=False))
                mod.register_buffer(f"{attr}_scale", sc, persistent=False)
                moe_attached += 1
            elif fmt == "nvfp4_linear":
                _attach_nvfp4_linear_to_module(mod, qdict, meta, device)
                dense_attached += 1

        del quant_sd
        if os.environ.get("MAGI2_SM120_MHC") == "bf16x2":
            for layer in model.modules():
                if isinstance(layer, TransformerLayer) and hasattr(layer, "mhc_norm"):
                    layer.pack_mhc_projections()

        model.eval()
        gc.collect()
        torch.cuda.empty_cache()
        print_rank_0(
            f"[magi2-quant] Preview ready ({qmeta['recipe']}): "
            f"moe_tensors={moe_attached}, dense_modules={dense_attached}"
        )
        return model

    def _m2q_load_magi2_refiner(config):
        ckpt_dir = config.evaluation_config.magi2_refiner_model_path
        if env_is_true("SKIP_LOAD_MODEL") or not is_quantized_dir(ckpt_dir):
            return orig_load_refiner(config)

        from inference.model.magi2_refiner import Transformer as Magi2RefinerModel

        device = torch.device(f"cuda:{torch.cuda.current_device()}")
        print_rank_0(f"[magi2-quant] Loading pre-quantized refiner from {ckpt_dir}")
        model = Magi2RefinerModel(config.magi2_refiner_arch_config)
        plain_sd, quant_sd, qmeta = _read_quant_dir_ep_aware(ckpt_dir, None, ep_aware=False)
        model.load_state_dict(plain_sd, strict=False)
        del plain_sd

        tmeta = qmeta["tensors"]
        for base_key in quant_sd:
            mod, attr = _resolve_module_by_weight_key(model, base_key)
            if hasattr(mod, attr) and isinstance(getattr(mod, attr), nn.Parameter):
                setattr(mod, attr, nn.Parameter(torch.empty(0, dtype=torch.bfloat16), requires_grad=False))

        # Keep refiner on CPU initially if offload moves it later; wait — attach on CPU and let .to(device) move buffers!
        for base_key, qdict in quant_sd.items():
            meta = tmeta[base_key]
            mod, _ = _resolve_module_by_weight_key(model, base_key)
            _attach_nvfp4_linear_to_module(mod, qdict, meta, torch.device("cpu"))

        del quant_sd
        gc.collect()
        model.eval()
        print_rank_0(
            f"[magi2-quant] Refiner ready ({qmeta['recipe']}): dense_modules={len(tmeta)}"
        )
        return model

    lc.load_magi2_model = _m2q_load_magi2_model
    lc.load_magi2_refiner = _m2q_load_magi2_refiner
    lc._m2q_patched = True

    # Patch Qwen35TextEncoder to load pre-quantized NVFP4 checkpoints seamlessly!
    orig_qwen_init = q35.Qwen35TextEncoder.__init__

    def _m2q_qwen_init(
        self,
        model_path: str,
        device: str = "cuda",
        precision: torch.dtype = torch.bfloat16,
        max_length: int = 7000,
        skip_layer: int = 0,
    ):
        if not is_quantized_dir(model_path):
            return orig_qwen_init(self, model_path, device=device, precision=precision, max_length=max_length, skip_layer=skip_layer)

        from tokenizers import Regex, pre_tokenizers
        from transformers import AutoConfig, AutoTokenizer, Qwen3_5TextModel

        self.device = device
        self.max_length = max_length
        self.skip_layer = skip_layer
        self.dtype = precision
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, padding_side="right")
        cjk_split = pre_tokenizers.Split(
            pattern=Regex(
                r"([\u1100-\u11ff\u2e80-\ua4cf\ua840-\uD7AF\uF900-\uFAFF\uFE30-\uFE4F\uFF65-\uFFDC\U00020000-\U0002FFFF])"
            ),
            behavior="isolated",
        )
        original_pre_tokenizer = self.tokenizer.backend_tokenizer.pre_tokenizer
        self.tokenizer.backend_tokenizer.pre_tokenizer = pre_tokenizers.Sequence(
            [cjk_split, original_pre_tokenizer]
        )

        cfg = AutoConfig.from_pretrained(model_path)
        text_cfg = getattr(cfg, "text_config", cfg)
        plain_sd, quant_sd, qmeta = _read_quant_dir_ep_aware(model_path, None, ep_aware=False)
        tmeta = qmeta["tensors"]

        # Build model structure with low memory, replace quantized nn.Linear with NVFP4LinearModule
        with torch.device("meta"):
            text_model = Qwen3_5TextModel(text_cfg)

        # Strip checkpoint prefix ("model.language_model." or "model.") for Qwen3_5TextModel
        all_keys = list(plain_sd.keys()) + list(quant_sd.keys())
        strip_prefix = ""
        if any(k.startswith("model.language_model.") for k in all_keys):
            strip_prefix = "model.language_model."
        elif any(k.startswith("model.") for k in all_keys) and not hasattr(text_model, "model"):
            strip_prefix = "model."

        def _norm_key(k: str) -> str:
            return k[len(strip_prefix):] if strip_prefix and k.startswith(strip_prefix) else k

        # Materialize non-quantized params from plain_sd
        norm_plain = {_norm_key(k): v for k, v in plain_sd.items()}
        del plain_sd

        # Replace quantized Linear modules first
        for base_key, qdict in quant_sd.items():
            nk = _norm_key(base_key)
            meta = tmeta[base_key]
            parts = nk.split(".")
            parent = text_model
            for p in parts[:-2]:
                parent = getattr(parent, p)
            mod_name = parts[-2]
            bias_key = nk.replace(".weight", ".bias")
            bias_t = norm_plain.pop(bias_key, None)
            nv_mod = NVFP4LinearModule(
                orig_out=meta["orig_out"],
                orig_in=meta["orig_in"],
                pad_out=meta["pad_out"],
                pad_in=meta["pad_in"],
                w_q=qdict[NVFP4_WEIGHT_SUFFIX],
                w_sf=qdict[NVFP4_SCALE_SUFFIX],
                w_gs=qdict[NVFP4_GLOBAL_SCALE_SUFFIX],
                bias=bias_t,
                smooth_scale=qdict.get(SMOOTH_SCALE_SUFFIX),
                svd_l1=qdict.get(SVD_L1_SUFFIX),
                svd_l2=qdict.get(SVD_L2_SUFFIX),
            )
            setattr(parent, mod_name, nv_mod)
        del quant_sd

        # Load remaining unquantized tensors (embed_tokens, norms, conv1d, rotary)
        text_model.load_state_dict(norm_plain, strict=False, assign=True)
        # Re-initialize any non-persistent meta buffers (e.g., rotary inv_freq)
        for name, buf in list(text_model.named_buffers()):
            if buf.is_meta:
                parts = name.split(".")
                parent = text_model
                for p in parts[:-1]:
                    parent = getattr(parent, p)
                parent.register_buffer(parts[-1], torch.zeros(buf.shape, dtype=buf.dtype), persistent=False)
        if hasattr(text_model, "rotary_emb") and hasattr(text_model.rotary_emb, "inv_freq"):
            # Recompute standard RoPE inv_freq on CPU
            rope_theta = getattr(text_cfg, "rope_theta", 10000000.0)
            head_dim = getattr(text_cfg, "head_dim", text_cfg.hidden_size // text_cfg.num_attention_heads)
            partial = getattr(text_cfg, "partial_rotary_factor", 1.0)
            dim = int(head_dim * partial)
            inv_freq = 1.0 / (rope_theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
            text_model.rotary_emb.register_buffer("inv_freq", inv_freq, persistent=False)

        self.text_model = text_model
        self.to(device)
        self.text_model.eval()
        self.text_model.requires_grad_(False)
        print_rank_0(f"[magi2-quant] Qwen3.5 TextEncoder ready ({qmeta['recipe']}): nvfp4_layers={len(tmeta)}")

    q35.Qwen35TextEncoder.__init__ = _m2q_qwen_init


def install_magi2_quant_runtime() -> None:
    """Install all magi2-quant runtime hooks idempotently."""

    # Safety default: force SHARED_OVERLAP=0 unless explicitly overridden, because
    # flashinfer.gemm.gemm_base._get_cache_buf keys its mm_fp4 workspace solely by
    # (name, device) without CUDA stream isolation.
    os.environ.setdefault("MAGI2_SM120_SHARED_OVERLAP", "0")
    global _INSTALLED
    if _INSTALLED:
        return
    _patch_grouped_linear_forward()
    _patch_core_moe_forward()
    _patch_refiner_base_linear()
    _patch_preview_attention_and_options()
    _patch_loaders()
    _INSTALLED = True
