# Copyright (c) 2026 SandAI. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Checkpoint loading for MAGI-2 models."""

import gc
import os

import torch

from inference.common.magi2_config import Magi2Config
from inference.infra.checkpoint.magi2_checkpointing import (
    load_magi2_model_state_dict,
    load_safetensors_dir,
)
from inference.utils import env_is_true, print_rank_0


def load_magi2_model(config: Magi2Config) -> torch.nn.Module:
    """Load the MAGI-2 DiT model from checkpoint."""
    from inference.model.magi2_preview import Transformer

    from inference.common.sm120_options import validate_precision_options

    validate_precision_options(
        lambda: torch.cuda.get_device_capability() if torch.cuda.is_available() else None,
        deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
    )
    moe_backend = os.environ.get("MAGI2_SM120_MOE")
    if moe_backend == "nvfp4":
        from inference.flash_mh_moe.nvfp4 import native_library
        native_library()

    arch = config.arch_config
    print_rank_0(
        f"[magi2] Building model: layers={arch.num_layers}, "
        f"hidden={arch.hidden_size}, MoE experts={arch.moe_config.num_experts}"
    )

    model = Transformer(arch, ep_size=config.engine_config.ep_size)
    print_rank_0(f"[magi2] Model built, params_dtype={arch.params_dtype}")

    if env_is_true("SKIP_LOAD_MODEL"):
        # Transformer.__init__ already filled in synthetic weights. Shapes,
        # compilation and memory footprint stay real; only the read is skipped.
        print_rank_0("[magi2] SKIP_LOAD_MODEL=1: synthetic weights, no checkpoint read")
    else:
        state_dict = load_magi2_model_state_dict(model, config.engine_config)
        model.load_state_dict(state_dict, strict=True)
        print_rank_0("[magi2] Checkpoint loaded successfully")

        del state_dict
        gc.collect()

    expert_offload = os.getenv("MAGI2_SM120_EXPERT_OFFLOAD", "resident")
    if expert_offload not in ("resident", "trim-padding", "prefetch"):
        raise ValueError(f"Unknown routed expert offload mode {expert_offload!r}")
    if expert_offload in ("trim-padding", "prefetch"):
        from inference.model.sm120_expert_offload import trim_padding
        trim_padding(model)
    if expert_offload == "prefetch":
        if (os.getenv("MAGI2_SM120_MOE") != "fp8" or os.getenv("MAGI2_DETERMINISTIC") == "1"
                or torch.cuda.get_device_capability() != (12, 0)):
            raise ValueError("Expert prefetch requires SM120 with the FP8 expert backend enabled")
        from inference.model.sm120_expert_offload import prepare as prepare_expert_offload
        prepare_expert_offload(model, torch.device("cuda", torch.cuda.current_device()))
    model = model.to(f"cuda:{torch.cuda.current_device()}")
    if (os.environ.get("MAGI2_SM120_MHC") == "bf16x2"
            and torch.cuda.get_device_capability() == (12, 0)):
        from inference.model.magi2_preview import TransformerLayer
        for layer in model.modules():
            if isinstance(layer, TransformerLayer) and hasattr(layer, "mhc_norm"):
                layer.pack_mhc_projections()
    if (expert_offload != "prefetch" and moe_backend in ("fp8", "nvfp4")
            and os.environ.get("MAGI2_DETERMINISTIC") != "1"
            and torch.cuda.get_device_capability() == (12, 0)):
        from inference.model.magi2_preview import CoreMultiHeadMoE

        for module in model.modules():
            if isinstance(module, CoreMultiHeadMoE):
                if moe_backend == "nvfp4":
                    module.pack_nvfp4_weights()
                else:
                    module.pack_fp8_weights()
    attention_projection = os.getenv("MAGI2_SM120_ATTN_PROJ")
    if (attention_projection not in (None, "", "bf16") and os.getenv("MAGI2_DETERMINISTIC") != "1"
            and torch.cuda.get_device_capability() == (12, 0)):
        from inference.model.sm120_int8_projection import prepare

        calibration = {}
        if attention_projection == "int8-smooth":
            path = os.getenv("MAGI2_SM120_ATTN_CALIBRATION")
            if not path:
                raise ValueError("int8-smooth requires MAGI2_SM120_ATTN_CALIBRATION pointing to the calibration .pt")
            calibration = torch.load(path, map_location="cpu", weights_only=True)
        for name, module in model.named_modules():
            if name.endswith((".attention.linear_qkv", ".attention.linear_proj")):
                prepare(module, attention_projection, calibration.get(name))
    if (os.environ.get("MAGI2_SM120_DENSE") == "fp8"
            and os.environ.get("MAGI2_DETERMINISTIC") != "1"
            and torch.cuda.get_device_capability() == (12, 0)):
        for name, module in model.named_modules():
            if (name.endswith(".mlp.split_linear")
                    or (name.endswith(".attention.linear_qkv") and not attention_projection)):
                module.prepare_sm120_fp8_projection()
    model.eval()
    gc.collect()
    torch.cuda.empty_cache()
    return model


def load_magi2_refiner(config: Magi2Config) -> torch.nn.Module:
    """Load the super-resolution model."""
    from inference.model.magi2_refiner import Transformer as Magi2RefinerModel

    refiner_config = config.magi2_refiner_arch_config
    print_rank_0(
        f"[magi2] Building magi2_refiner: layers={refiner_config.num_layers}, "
        f"hidden={refiner_config.hidden_size}"
    )

    model = Magi2RefinerModel(refiner_config)
    if env_is_true("SKIP_LOAD_MODEL"):
        print_rank_0("[magi2] SKIP_LOAD_MODEL=1: synthetic refiner weights, no checkpoint read")
        model.eval()
        return model

    model_path = config.evaluation_config.magi2_refiner_model_path
    print_rank_0(f"[magi2] Loading magi2_refiner checkpoint from {model_path}")

    state_dict = load_safetensors_dir(model_path, desc="Loading magi2_refiner shards")

    model.load_state_dict(state_dict, strict=True)
    print_rank_0("[magi2] magi2_refiner checkpoint loaded successfully")

    del state_dict
    gc.collect()
    model.eval()
    return model
