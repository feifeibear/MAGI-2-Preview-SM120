"""W8A8 QKV/output projections with dynamic token and independent weight-row scales."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _pack(X, Y, S, CHANNEL, K: tl.constexpr, GROUP: tl.constexpr, B: tl.constexpr, SMOOTH: tl.constexpr):
    row, group = tl.program_id(0), tl.program_id(1)
    col = group * GROUP + tl.arange(0, B)
    valid = (col < K) & (col < (group + 1) * GROUP)
    values = tl.load(X + row * K + col, valid, 0).to(tl.float32)
    if SMOOTH:
        values /= tl.load(CHANNEL + col, valid, 1.0).to(tl.float32)
    scale = tl.maximum(tl.max(tl.abs(values), 0), 1e-12) / 127.0
    bits = libdevice.rint(tl.clamp(values / scale, -127.0, 127.0)).to(tl.int8)
    tl.store(Y + row * K + col, bits, valid)
    tl.store(S + row * tl.cdiv(K, GROUP) + group, scale)


def pack_rows(x, group_size, channel_scale=None):
    x = x.contiguous()
    n, k = x.shape
    g = group_size or k
    packed = torch.empty_like(x, dtype=torch.int8)
    scale = torch.empty((n, triton.cdiv(k, g)), dtype=torch.float32, device=x.device)
    if n:
        _pack[(n, scale.shape[1])](
            x,
            packed,
            scale,
            channel_scale if channel_scale is not None else scale,
            k,
            g,
            triton.next_power_of_2(g),
            channel_scale is not None,
        )
    return packed, scale


@triton.jit
def _linear(
    X,
    W,
    XS,
    WS,
    Y,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    GROUP: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    group_m = 8
    pid = tl.program_id(0)
    n_m, n_n = tl.cdiv(M, BM), tl.cdiv(N, BN)
    first_m = pid // (group_m * n_n) * group_m
    size_m = tl.minimum(n_m - first_m, group_m)
    in_group = pid % (group_m * n_n)
    rows = (first_m + in_group % size_m) * BM + tl.arange(0, BM)
    cols = (in_group // size_m) * BN + tl.arange(0, BN)
    ks = tl.arange(0, BK)
    result = tl.full((BM, BN), 0, tl.float32)
    for g in range(tl.cdiv(K, GROUP)):
        accum = tl.full((BM, BN), 0, tl.int32)
        for b in range(tl.cdiv(GROUP, BK)):
            k = g * GROUP + b * BK + ks
            a = tl.load(X + rows[:, None] * K + k[None, :], rows[:, None] < M, 0)
            w = tl.load(W + cols[:, None] * K + k[None, :], cols[:, None] < N, 0)
            accum = tl.dot(a, tl.trans(w), acc=accum, out_dtype=tl.int32)
        sa = tl.load(XS + rows * tl.cdiv(K, GROUP) + g, rows < M, other=0.0)
        sw = tl.load(WS + cols * tl.cdiv(K, GROUP) + g, cols < N, other=0.0)
        result += accum.to(tl.float32) * (sa[:, None] * sw[None, :])
    tl.store(Y + rows[:, None] * N + cols[None, :], result, (rows[:, None] < M) & (cols[None, :] < N))


def linear(x, w8, ws, group_size, channel_scale=None):
    rows, k = x.shape
    n = w8.shape[0]
    group = group_size or k
    if k % group or group % 64:
        raise ValueError("W8A8 projections require K divisible by group and groups divisible by 64")
    out = torch.empty((rows, n), dtype=x.dtype, device=x.device)
    if rows:
        x8, xs = pack_rows(x, group, channel_scale)
        grid = (triton.cdiv(rows, 64) * triton.cdiv(n, 128),)
        _linear[grid](x8, w8, xs, ws, out, rows, n, k, group, 64, 128, 64, num_warps=8)
    return out


def smoothing_scale(weight, activation_max):
    weight_max = weight.abs().amax(0).float().clamp_min_(1e-8)
    activation_max = activation_max.to(device=weight.device, dtype=torch.float32)
    if weight_max.shape != activation_max.shape:
        raise ValueError("SmoothQuant calibration has the wrong input-channel count")
    return (activation_max.clamp_min(1e-8) / weight_max).sqrt_().clamp_(1e-4, 1e4)


def apply(module, x, i):
    channels = getattr(module, "_attention_smooth_scale", None)
    return linear(
        x,
        module._attention_w8[i],
        module._attention_ws[i],
        module._attention_int8_group,
        channels[i] if channels is not None else None,
    )


def prepare(module, mode, calibration=None):
    if mode not in ("int8-row", "int8-group128", "int8-smooth"):
        raise ValueError(f"Unknown attention projection mode {mode!r}")
    group = 128 if mode == "int8-group128" else 0
    weight = module.weight.detach()
    if mode == "int8-smooth":
        if calibration is None or calibration.shape != (module.num_experts, module.in_features):
            raise ValueError("SmoothQuant calibration must match checkpoint modalities and input width")
        w3 = weight.reshape(module.num_experts, module.out_features, module.in_features)
        channels = torch.stack([smoothing_scale(w3[i], calibration[i]) for i in range(module.num_experts)])
        module.register_buffer("_attention_smooth_scale", channels, persistent=False)
        weight = (w3.float() * channels[:, None]).reshape_as(weight)
    w, scale = pack_rows(weight, group)
    module._attention_int8_group = group
    module.register_buffer(
        "_attention_w8", w.reshape(module.num_experts, module.out_features, -1), persistent=False
    )
    module.register_buffer(
        "_attention_ws", scale.reshape(module.num_experts, module.out_features, -1), persistent=False
    )
