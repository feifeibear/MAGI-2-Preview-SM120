"""FP8 QKV and split projections. Weight packing is an inference initialization step."""

import torch
import triton
import triton.language as tl


@triton.jit
def _cast_fp8_kernel(x_ptr, y_ptr, scale_ptr, size, BLOCK: tl.constexpr):
    offset = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offset, offset < size, other=0.0).to(tl.float32)
    x /= tl.load(scale_ptr)
    tl.store(y_ptr + offset, tl.clamp(x, -448.0, 448.0).to(tl.float8e4nv), offset < size)


def quantize_tensor(x):
    x = x.contiguous()
    scale = (x.abs().amax().float() / 448.0).clamp_min_(1.0e-12)
    out = torch.empty_like(x, dtype=torch.float8_e4m3fn)
    _cast_fp8_kernel[(triton.cdiv(x.numel(), 1024),)](x, out, scale, x.numel(), BLOCK=1024)
    return out, scale


def fp8_linear(x, packed_weight, weight_scale):
    x8, scale = quantize_tensor(x)
    return torch._scaled_mm(
        x8,
        packed_weight.T,
        scale_a=scale,
        scale_b=weight_scale,
        out_dtype=torch.bfloat16,
        use_fast_accum=False,
    )
