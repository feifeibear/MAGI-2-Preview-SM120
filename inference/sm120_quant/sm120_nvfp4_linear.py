"""SM120 NVFP4 Dense Linear execution kernels (RTN, 4/6, SmoothQuant, SVDQuant).

Supports:
  - Plain / 4/6 NVFP4 via `flashinfer.nvfp4_quantize` + `flashinfer.mm_fp4`
    (auto-selects cuDNN for wide projections like N=21840 and CUTLASS otherwise).
  - SmoothQuant NVFP4 via fused `flashinfer.nvfp4_quantize_smooth` + `mm_fp4`.
  - SVDQuant NVFP4 via native SM120 CuTe-DSL fused `flashinfer.svdquant_linear`.
  - Automatic K-dimension zero-padding (e.g. Refiner down_proj K=10920 -> 10944)
    and N-dimension output slicing (e.g. Refiner up_gate N=21840 -> 21856).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

NVFP4_GLOBAL_NUM = 448.0 * 6.0


def _pick_mm_fp4_backend(m: int, n: int, k: int) -> str:
    # Benchmarked on SM120: cuDNN excels on wide-N Refiner up_gate (N >= 16384),
    # while CUTLASS is fastest for standard DiT QKV / Out / Down projections.
    if n >= 16384 and m >= 256:
        return "cudnn"
    return "cutlass"


def nvfp4_linear_forward(
    x: torch.Tensor,
    w_q: torch.Tensor,
    w_sf_u8: torch.Tensor,
    w_inv_gs: torch.Tensor,
    *,
    orig_out: int,
    orig_in: int,
    pad_out: int,
    pad_in: int,
    bias: torch.Tensor | None = None,
    smooth_scale: torch.Tensor | None = None,
    svd_l1: torch.Tensor | None = None,
    svd_l2t_smoothed: torch.Tensor | None = None,
) -> torch.Tensor:
    """Execute one NVFP4 linear projection on `[..., orig_in] -> [..., orig_out]`."""
    import flashinfer

    orig_shape = x.shape[:-1]
    orig_dtype = x.dtype
    x_2d = x.reshape(-1, orig_in)
    m = x_2d.shape[0]
    if m == 0:
        return torch.empty((*orig_shape, orig_out), device=x.device, dtype=orig_dtype)

    if x_2d.dtype != torch.bfloat16:
        x_2d = x_2d.to(torch.bfloat16)
    if pad_in > orig_in:
        x_2d = F.pad(x_2d, (0, pad_in - orig_in), value=0.0)
    x_2d = x_2d.contiguous()

    # Path A: Native SM120 CuTe-DSL fused SVDQuant (SmoothQuant + NVFP4 + rank-r BF16)
    if (
        svd_l1 is not None
        and svd_l2t_smoothed is not None
        and smooth_scale is not None
        and pad_out % 32 == 0
        and pad_in % 32 == 0
        and m >= 16
    ):
        # Compute dynamic activation global scale on smoothed activations
        # Note: x_scaled max is bounded accurately via channel-wise absmax * smooth_scale
        x_chan_max = x_2d.abs().amax(dim=0).float()
        x_eff_max = (x_chan_max * smooth_scale.float().abs()).amax().clamp_min(1e-12)
        x_gs = (NVFP4_GLOBAL_NUM / x_eff_max).to(dtype=torch.float32)
        inv_alpha = (x_gs * w_inv_gs).to(dtype=torch.float32)
        alpha = (1.0 / inv_alpha).reshape(1)
        l1_scaled = (svd_l1.float() * inv_alpha).to(torch.bfloat16).contiguous()

        # When pad_out > orig_out and bias is present, add bias after slicing
        fused_bias = bias.to(torch.bfloat16).contiguous() if (bias is not None and pad_out == orig_out) else None
        out = flashinfer.svdquant_linear(
            x_2d,
            w_q,
            w_sf_u8.view(torch.uint8),
            alpha,
            smooth_scale,
            svd_l2t_smoothed,
            l1_scaled,
            x_gs,
            bias=fused_bias,
            backend="cute-dsl",
        )
        if pad_out > orig_out:
            out = out[:, :orig_out]
            if bias is not None:
                out = out + bias.to(out.dtype)
        return out.to(orig_dtype).reshape(*orig_shape, orig_out)

    # Path B: SmoothQuant + mm_fp4 (or fallback for tiny M in SVDQuant)
    w_sf_fp8 = w_sf_u8.view(torch.float8_e4m3fn)
    if smooth_scale is not None:
        x_chan_max = x_2d.abs().amax(dim=0).float()
        x_eff_max = (x_chan_max * smooth_scale.float().abs()).amax().clamp_min(1e-12)
        x_gs = (NVFP4_GLOBAL_NUM / x_eff_max).to(dtype=torch.float32)
        x_q, x_sf = flashinfer.nvfp4_quantize_smooth(x_2d, smooth_scale, x_gs)
        sf_cols = ((pad_in // 16 + 3) // 4) * 4
        x_sf_fp8 = x_sf.view(torch.float8_e4m3fn).view(-1, sf_cols)
    else:
        x_eff_max = x_2d.abs().amax().float().clamp_min(1e-12)
        x_gs = (NVFP4_GLOBAL_NUM / x_eff_max).to(dtype=torch.float32)
        x_q, x_sf = flashinfer.nvfp4_quantize(
            x_2d, x_gs, sfLayout=flashinfer.SfLayout.layout_128x4
        )
        x_sf_fp8 = x_sf.view(torch.float8_e4m3fn)

    alpha = (1.0 / (x_gs * w_inv_gs)).reshape(1)
    backend = _pick_mm_fp4_backend(m, pad_out, pad_in)
    out = flashinfer.mm_fp4(x_q, w_q.T, x_sf_fp8, w_sf_fp8.T, alpha, torch.bfloat16, backend=backend)

    # If SVD branch exists (fallback when M < 16 or unaligned), add exact BF16 residual
    if svd_l1 is not None and svd_l2t_smoothed is not None:
        down = torch.matmul(x_2d, svd_l2t_smoothed)
        out = out + torch.matmul(down, svd_l1.T)

    if pad_out > orig_out:
        out = out[:, :orig_out]
    if bias is not None:
        out = out + bias.to(out.dtype)
    return out.to(orig_dtype).reshape(*orig_shape, orig_out)


class NVFP4LinearModule(nn.Module):
    """Drop-in replacement for `nn.Linear` (used for Qwen3.5 Text Encoder & generic Linear)."""

    def __init__(
        self,
        orig_out: int,
        orig_in: int,
        pad_out: int,
        pad_in: int,
        w_q: torch.Tensor,
        w_sf: torch.Tensor,
        w_gs: torch.Tensor,
        bias: torch.Tensor | None = None,
        smooth_scale: torch.Tensor | None = None,
        svd_l1: torch.Tensor | None = None,
        svd_l2: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.orig_out = orig_out
        self.orig_in = orig_in
        self.pad_out = pad_out
        self.pad_in = pad_in
        # Squeeze leading E=1 dim if stored as [1, ...]
        if w_q.ndim == 3 and w_q.shape[0] == 1:
            w_q = w_q[0]
        if w_sf.ndim >= 2 and w_sf.shape[0] == 1:
            w_sf = w_sf[0]
        if w_gs.ndim == 1 and w_gs.shape[0] == 1:
            w_gs = w_gs[0]
        self.register_buffer("w_q", w_q.contiguous())
        self.register_buffer("w_sf", w_sf.contiguous())
        self.register_buffer("w_gs", w_gs.float().contiguous())
        if bias is not None:
            self.register_buffer("bias", bias.contiguous())
        else:
            self.bias = None
        if smooth_scale is not None:
            if smooth_scale.ndim == 2 and smooth_scale.shape[0] == 1:
                smooth_scale = smooth_scale[0]
            self.register_buffer("smooth_scale", smooth_scale.to(torch.bfloat16).contiguous())
        else:
            self.smooth_scale = None
        if svd_l1 is not None and svd_l2 is not None:
            if svd_l1.ndim == 3 and svd_l1.shape[0] == 1:
                svd_l1 = svd_l1[0]
            if svd_l2.ndim == 3 and svd_l2.shape[0] == 1:
                svd_l2 = svd_l2[0]
            self.register_buffer("svd_l1", svd_l1.to(torch.bfloat16).contiguous())
            l2t = (
                (self.smooth_scale.float()[:, None] * svd_l2.float()).to(torch.bfloat16).contiguous()
                if self.smooth_scale is not None
                else svd_l2.to(torch.bfloat16).contiguous()
            )
            self.register_buffer("svd_l2t_smoothed", l2t)
        else:
            self.svd_l1 = None
            self.svd_l2t_smoothed = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not x.is_cuda:
            # Safe fallback if text encoder runs on CPU: temporarily run on current CUDA device
            dev = torch.device(f"cuda:{torch.cuda.current_device()}") if torch.cuda.is_available() else x.device
            if dev.type == "cuda":
                out = nvfp4_linear_forward(
                    x.to(dev),
                    self.w_q.to(dev),
                    self.w_sf.to(dev),
                    self.w_gs.to(dev),
                    orig_out=self.orig_out,
                    orig_in=self.orig_in,
                    pad_out=self.pad_out,
                    pad_in=self.pad_in,
                    bias=None if self.bias is None else self.bias.to(dev),
                    smooth_scale=None if self.smooth_scale is None else self.smooth_scale.to(dev),
                    svd_l1=None if self.svd_l1 is None else self.svd_l1.to(dev),
                    svd_l2t_smoothed=None if self.svd_l2t_smoothed is None else self.svd_l2t_smoothed.to(dev),
                )
                return out.to(x.device)
        return nvfp4_linear_forward(
            x,
            self.w_q,
            self.w_sf,
            self.w_gs,
            orig_out=self.orig_out,
            orig_in=self.orig_in,
            pad_out=self.pad_out,
            pad_in=self.pad_in,
            bias=self.bias,
            smooth_scale=self.smooth_scale,
            svd_l1=self.svd_l1,
            svd_l2t_smoothed=self.svd_l2t_smoothed,
        )
