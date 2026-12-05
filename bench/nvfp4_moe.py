"""Compare native SM120 W4A4, BF16 and FP8 routed experts with identical routes and weights."""

import argparse
import json
import os
from pathlib import Path
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.distributed as dist
from inference.flash_mh_moe.route import (
    compute_topk_probs_and_indices,
    flash_mh_moe_global_sort,
)
from inference.flash_mh_moe.fwd import flash_mh_moe_fwd
from inference.flash_mh_moe.triton.mh_moe_fwd import pack_expert_weights
from inference.flash_mh_moe.nvfp4 import (
    pack_weights,
    routed_forward,
    _pack_matrices,
    _routed_activation,
    _gemm,
    native_library,
)
from production_bench import read_expert_weights


def quant_ref(x, global_scale):
    """Independent nearest-even E2M1, block16 E4M3, tensor-level FP32 dequantization."""
    x = x.float()
    blocks = x.reshape(*x.shape[:-1], -1, 16)
    local = (
        (blocks.abs().amax(-1) / (6 * global_scale))
        .clamp_max(448)
        .to(torch.float8_e4m3fn)
        .float()
    )
    scale = (local * global_scale).unsqueeze(-1)
    a = (blocks / torch.where(scale > 0, scale, 1)).abs()
    code = torch.zeros_like(a, dtype=torch.int32)
    # At an exact midpoint the low mantissa bit of the selected E2M1 code must be even.
    for i, threshold in enumerate((0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)):
        code += (a >= threshold) if i % 2 else (a > threshold)
    lut = x.new_tensor((0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0))
    return (blocks.sign() * lut[code.long()] * scale).reshape(x.shape)


def packed_reference_check(device):
    # Heterogeneous scale vectors, all-zero rows, ties, sign, clipping and packed nibble order.
    levels = torch.tensor(
        [
            0.0,
            0.25,
            0.5,
            0.75,
            1.0,
            1.25,
            1.5,
            1.75,
            2.0,
            2.5,
            3.0,
            3.5,
            4.0,
            5.0,
            6.0,
            -6.0,
        ],
        device=device,
    )
    scale = torch.tensor([0.125, 0.5, 1.0, 3.0, 12.0, 0.03125, 2.0, 4.0], device=device)
    src = (scale[:, None] * levels[None, :]).reshape(1, 1, 128).repeat(1, 128, 1)
    src[:, 1::2] *= -1
    src[:, 4] = 0
    packed, sf, gs = _pack_matrices((src.transpose(-1, -2).contiguous(),))
    row = torch.arange(128, device=device)[:, None]
    block = torch.arange(8, device=device)[None, :]
    addr = block // 4 * 512 + (row % 32) * 16 + (row // 32) * 4 + block % 4
    factors = sf.flatten()[addr].view(torch.float8_e4m3fn).float() * gs
    codes = torch.stack((packed & 15, packed >> 4), dim=-1).reshape(128, 128).long()
    levels_signed = src.new_tensor(
        (0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6)
    )
    decoded = levels_signed[codes] * factors.repeat_interleave(16, dim=-1)
    expected = quant_ref(src[0], gs.item())
    err = (decoded - expected).abs().amax().item()
    if err != 0:
        raise AssertionError(f"NVFP4 packed reference mismatch: {err}")
    return err


def decode_matrix(packed, scales, global_scale):
    rows, half_k = packed.shape
    blocks = half_k // 8
    row = torch.arange(rows, device=packed.device)[:, None]
    b = torch.arange(blocks, device=packed.device)[None, :]
    at = (
        (row // 128 * (blocks // 4) + b // 4) * 512
        + row % 32 * 16
        + (row % 128) // 32 * 4
        + b % 4
    )
    sf = scales.flatten()[at].view(torch.float8_e4m3fn).float() * global_scale
    code = torch.stack((packed & 15, packed >> 4), dim=-1).flatten(1).long()
    table = torch.tensor(
        (0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6),
        device=packed.device,
    )
    return table[code] * sf.repeat_interleave(16, dim=-1)


def native_gemm_check(device):
    # Unequal non-tile-aligned groups, one empty group, and multiple scale rows/K tiles.
    rows, n, k = 333, 256, 256
    x = torch.randn((rows, 1, k), device=device, dtype=torch.bfloat16)
    weights = torch.randn((4, k, n), device=device, dtype=torch.bfloat16)
    order = torch.arange(rows, device=device, dtype=torch.int64)
    cuts = (0, 19, 19, 200, rows)
    offsets = torch.tensor(cuts, device=device)
    packed = _pack_matrices((weights,))
    act = _routed_activation(x, order, offsets, rows, 1, k, False)
    sms = torch.cuda.get_device_properties(device).multi_processor_count
    size = native_library().magi_nvfp4_workspace(4, device.index, sms)
    y = _gemm(act, packed, offsets, torch.empty(size, device=device, dtype=torch.uint8))
    reference, activation_error, weight_error = [], [], []
    for e, (first, end) in enumerate(zip(cuts, cuts[1:])):
        if end == first:
            continue
        start = ((first + 127 * e) // 128) * 128
        a = decode_matrix(act[0][first:end], act[1][start:], act[2])
        w = decode_matrix(packed[0][e], packed[1][e], packed[2][e])
        reference.append((a @ w.T).bfloat16())
        activation_error.append(
            (a - quant_ref(x[first:end, 0], act[2])).abs().max().item()
        )
        weight_error.append(
            (w - quant_ref(weights[e].T, packed[2][e])).abs().max().item()
        )
    ref = torch.cat(reference).float()
    gemm_error = ((y.float() - ref).norm() / ref.norm()).item()
    if not gemm_error < 0.002:
        raise AssertionError(
            f"Native grouped GEMM with decoded operands differs by {gemm_error}"
        )
    return gemm_error, max(activation_error), max(weight_error)


def sampled_reference(x, ids, prob, offsets, weights, output, full_precision=False):
    device = x.device
    gs_a = x.abs().amax().float().clamp_min(1e-12) / (6 * 448)
    diffs, refs = [], []
    for token in (0, x.shape[0] // 2, x.shape[0] - 1):
        pos = torch.where(ids == token)[0]
        experts = torch.bucketize(pos, offsets[1:].contiguous(), right=True).tolist()
        per_head = [torch.zeros(x.shape[-1], device=device) for _ in range(x.shape[1])]
        for slot, e in zip(pos.tolist(), experts):
            head = e // (weights[0].shape[0] // x.shape[1])
            gate, up, down = [w[e].T.contiguous().float() for w in weights]
            a = x[token, head].float()
            if not full_precision:
                ag = torch.maximum(gate.abs().max(), up.abs().max()).clamp_min(
                    1e-12
                ) / (6 * 448)
                dg = down.abs().max().clamp_min(1e-12) / (6 * 448)
                gate, up, down = (
                    quant_ref(gate, ag),
                    quant_ref(up, ag),
                    quant_ref(down, dg),
                )
                a = quant_ref(a, gs_a)
            g, u = (gate @ a), (up @ a)
            if not full_precision:
                g, u = g.bfloat16().float(), u.bfloat16().float()
            g = g.clamp_max(7.0)
            hidden = g * torch.sigmoid(1.702 * g) * (u.clamp(-7, 7) + 1.0)
            if not full_precision:
                hidden = quant_ref(hidden, 56.0 / (6 * 448))
            y = down @ hidden
            if not full_precision:
                y = y.bfloat16().float()
            per_head[head] += prob[slot] * y
        ref = torch.stack(per_head)
        if not full_precision:
            ref = ref.bfloat16().float()
        diffs.append((output[token].float() - ref).flatten())
        refs.append(ref.flatten())
    return (torch.cat(diffs).norm() / torch.cat(refs).norm().clamp_min(1e-12)).item()


def run():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tokens", type=int, default=115444)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--weights", type=Path, default=Path("/weights/preview"))
    p.add_argument(
        "--synthetic",
        action="store_true",
        help="One small fixture with empty experts and an uneven tail",
    )
    args = p.parse_args()
    if args.tokens <= 0 or args.repeats <= 0:
        p.error("--tokens and --repeats must be positive")
    rank = int(os.environ.get("LOCAL_RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    if world > 1:
        if world != 8:
            raise ValueError("Use one GPU or torchrun --nproc_per_node=8")
        dist.init_process_group("nccl")
    torch.manual_seed(42 + rank)
    torch.backends.cuda.matmul.allow_tf32 = False
    active = rank < 6
    check = packed_reference_check(device)
    direct_gemm = native_gemm_check(device)
    if active:
        if args.synthetic:
            seq, heads, dim, width, per_head, topk = 29, 2, 128, 256, 9, 3
            gate = torch.randn((heads * per_head, dim), device=device)
            bias = torch.full((heads, per_head), -5.0, device=device)
            bias[:, :3] = 5.0  # force empty experts
            weights = [
                torch.randn(
                    (heads * per_head, k, n), device=device, dtype=torch.bfloat16
                )
                / k**0.5
                for k, n in ((dim, width), (dim, width), (width, dim))
            ]
        else:
            heads, per_head, dim, topk = 2, 256, 256, 6
            seq = (args.tokens + 7) // 8 * 8
            gate, bias, *weights = read_expert_weights(args.weights, rank)
        x = torch.randn((seq, heads, dim), device=device, dtype=torch.bfloat16)
        logits = torch.einsum(
            "shd,hed->hse", x.float(), gate.reshape(heads, per_head, dim).float()
        )
        p, sel = compute_topk_probs_and_indices(
            logits, topk, "sigmoid", bias.reshape(heads, per_head), route_norm=True
        )
        ids, prob, ofs, order = flash_mh_moe_global_sort(
            p * 4.9, sel, per_head, return_order=True
        )
        del logits, p, sel
        gu, down = pack_weights(*weights)
        fp8, scales = pack_expert_weights(weights)
        runs = {
            "bf16": lambda: flash_mh_moe_fwd(
                x, ids, prob, ofs, *weights, sorted_order=order
            ),
            "fp8": lambda: flash_mh_moe_fwd(
                x, ids, prob, ofs, *fp8, weight_scales=scales, sorted_order=order
            ),
            "nvfp4": lambda: routed_forward(x, prob, ofs, order, gu, down),
        }

    def max_rank(value):
        t = torch.tensor(value, device=device, dtype=torch.float64)
        if world > 1:
            dist.all_reduce(t, op=dist.ReduceOp.MAX)
        return t.tolist()

    samples = {}
    for name in ("bf16", "fp8", "nvfp4"):
        if active:
            runs[name]()
        torch.cuda.synchronize()
        elapsed = []
        for _ in range(args.repeats):
            if world > 1:
                dist.barrier()
            s, e = (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
            s.record()
            if active:
                out = runs[name]()
            e.record()
            e.synchronize()
            elapsed.append(max_rank(s.elapsed_time(e)))
        samples[name] = elapsed
        if active and name == "bf16":
            ref = out
        if rank == 0:
            print(name, elapsed, flush=True)
    err = [0.0, 0.0, 0.0, 0.0]
    if active:
        diff = out.float() - ref.float()
        err = [
            (diff.norm() / ref.float().norm()).item(),
            diff.abs().max().item(),
            sampled_reference(x, ids, prob, ofs, weights, out),
            sampled_reference(x, ids, prob, ofs, weights, ref, full_precision=True),
        ]
    err = max_rank(err)
    max_gemm = max_rank(direct_gemm)
    if err[2] > 0.015 or any(not torch.isfinite(torch.tensor(i)) for i in err):
        raise AssertionError(
            f"NVFP4 native output differs from the independent packed-math reference: {err}"
        )
    if rank == 0:
        print(
            json.dumps(
                dict(
                    kind="routed_moe_native_nvfp4",
                    world=world,
                    active=min(world, 6),
                    weights="synthetic" if args.synthetic else "release-layer-2",
                    gpu=torch.cuda.get_device_name(),
                    tokens=seq,
                    heads_per_active_rank=heads,
                    topk=topk,
                    source="seeded Gaussian input and checkpoint router",
                    timing_boundary="sorted CSR to combined output",
                    max_rank_ms=samples,
                    median_ms={k: statistics.median(v) for k, v in samples.items()},
                    quantization_fixture_max_abs=check,
                    native_gemm_vs_decoded_rel_l2=max_gemm[0],
                    activation_pack_vs_independent_max_abs=max_gemm[1],
                    weight_pack_vs_independent_max_abs=max_gemm[2],
                    w4a4_vs_bf16_rel_l2=err[0],
                    w4a4_vs_bf16_max_abs=err[1],
                    sampled_native_vs_nvfp4_reference_rel_l2=err[2],
                    sampled_bf16_vs_fp32_rel_l2=err[3],
                )
            ),
            flush=True,
        )
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    with torch.inference_mode():
        run()
