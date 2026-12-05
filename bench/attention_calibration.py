"""Calibrate on denoising step 1, then test projection error on held-out step 3."""

import json
from pathlib import Path

import torch
import torch.distributed as dist

from inference.model.sm120_int8_projection import linear, pack_rows, smoothing_scale


def install(model, output):
    output = Path(output)
    targets = {
        n: m
        for n, m in model.named_modules()
        if n.endswith((".attention.linear_qkv", ".attention.linear_proj"))
    }
    maxima = {
        n: m.weight.new_zeros((m.num_experts, m.in_features), dtype=torch.float32) for n, m in targets.items()
    }
    # Use three layers spanning both shared and modality-specific weights.
    tested = {n for i, n in enumerate(targets) if i // 2 in (0, 19, 39)}
    stats = {}
    step = [0]

    def hook(name):
        def after(module, args, kwargs, result):
            if step[0] != 1 and (step[0] != 3 or name not in tested):
                return
            x = args[0]
            splits = [x.shape[0]] if module.num_experts == 1 else kwargs["modality_dispatcher"].group_size_cpu
            for mod, (local, ref) in enumerate(zip(x.split(splits), result.split(splits))):
                if local.shape[0] == 0:
                    continue
                if step[0] == 1:
                    maxima[name][mod].copy_(local.detach().abs().amax(0))
                    continue
                ix = torch.linspace(0, len(local) - 1, min(16, len(local)), device=x.device).round().long()
                selected, ref = local[ix], ref[ix].float()
                weight = module.weight.view(module.num_experts, module.out_features, module.in_features)[mod]
                for mode in ("int8-row", "int8-group128", "int8-smooth"):
                    group = 128 if mode == "int8-group128" else 0
                    channel = smoothing_scale(weight, maxima[name][mod]) if mode == "int8-smooth" else None
                    w, ws = pack_rows(weight.float() * channel if channel is not None else weight, group)
                    actual = linear(selected, w, ws, group, channel).float()
                    err = actual - ref
                    stats[(name, mod, mode)] = [
                        len(ix),
                        float(err.square().sum()),
                        float(ref.square().sum()),
                        float(err.abs().amax()),
                    ]

        return after

    def begin(*args):
        step[0] += 1

    def finish(*args):
        if step[0] == 1:
            all_maxima = torch.cat([a.flatten() for a in maxima.values()])
            dist.all_reduce(all_maxima, op=dist.ReduceOp.MAX)
            for name, sl in zip(maxima, all_maxima.split([a.numel() for a in maxima.values()])):
                maxima[name] = sl.view_as(maxima[name])
            if dist.get_rank() == 0:
                torch.save({n: v.cpu() for n, v in maxima.items()}, output / "projection-calibration.pt")
        elif step[0] == 3:
            all_stats = [None] * dist.get_world_size()
            dist.all_gather_object(all_stats, stats)
            if dist.get_rank() == 0:
                rows = []
                for key in sorted({k for d in all_stats for k in d}):
                    values = [d[key] for d in all_stats if key in d]
                    count, err, ref = map(sum, zip(*(a[:3] for a in values)))
                    rows.append(
                        dict(
                            layer_module=key[0],
                            modality_weight_index=key[1],
                            mode=key[2],
                            sampled_rows=count,
                            squared_error=err,
                            squared_ref=ref,
                            relative_l2=(err / ref) ** 0.5,
                            max_abs=max(a[-1] for a in values),
                        )
                    )
                (output / "projection-errors.json").write_text(json.dumps(rows, indent=2) + "\n")

    model.register_forward_pre_hook(begin)
    model.register_forward_hook(finish)
    for name, module in targets.items():
        module.register_forward_hook(hook(name), with_kwargs=True)
