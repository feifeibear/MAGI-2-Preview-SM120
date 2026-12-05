"""Regenerate assets/latency-stages.svg with Python and Matplotlib (tested with 3.10.8)."""

import json
import math
from pathlib import Path

import matplotlib as mpl
from matplotlib.figure import Figure


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "measurements/primary"
OUTPUT = ROOT / "assets/latency-stages.svg"
MODES = {
    "full": "BF16 baseline",
    "fusedfull": "Quantized DiT, original VAE",
    "finalfull": "latency · CPU Qwen",
    "gpuqwen": "latency · GPU Qwen",
    "balanced": "balanced · FP8",
    "balanced8": "FP8 + W8A8 projections",
    "mixed4": "mixed4 · NVFP4 / W8A8 proj.",
    "strict4": "NVFP4 + INT8 QK/PV",
    "highfull": "mfu · BF16 attention",
    "highparallel": "usp-ep4-bf16 · FA2 / FP8",
}
STAGES = ("Pre", "Preview", "Refiner", "Media", "Other")
COLORS = ("#94a6b8", "#365e7d", "#75a7a3", "#d6ae75", "#716d77")


def read_run(mode):
    run = json.loads((DATA / f"{mode}_metrics.json").read_text())
    if (run["mode"] != mode or not run["completed"] or run["returncode"] != 0
            or run["cards"] != 8 or run["requested_steps"] != 100 or len(run["step_seconds"]) != 100):
        raise ValueError(f"{mode} is not a completed eight-GPU, 100-step request")
    stages = run["stage_seconds"]
    if len(stages["refiner_forward_rank0"]) != 10:
        raise ValueError(f"{mode} does not have the five measured pairs of refiner CFG forwards")
    # Each timing must describe exactly one request. Component hooks are nested inside these stages.
    total, = stages["request_after_model_initialization"]
    before, = run["stage_start_offsets_from_request_s"]["preview_sampler_rank0"]
    preview, = stages["preview_sampler_rank0"]
    refiner, = stages["refiner_stage_rank0"]
    media, = stages["vae_decode_rank0"]
    values = [before, preview, refiner, media]
    values.append(total - math.fsum(values))
    if not all(math.isfinite(t) and t >= 0 for t in values):
        raise ValueError(f"{mode} contains invalid or overlapping stage timings")
    return values, total


def main():
    selected = ["full", "finalfull", "balanced", "mixed4"]
    for mode in ("balanced8", "strict4", "highparallel", "fusedfull", "gpuqwen", "highfull"):
        if len(selected) < 7 and (DATA / f"{mode}_metrics.json").is_file():
            selected.append(mode)
    rows = [(label, *read_run(m)) for m, label in MODES.items() if m in selected]

    mpl.rcParams.update({"svg.fonttype": "none", "svg.hashsalt": "magi2-stage-latency",
                         "font.family": "DejaVu Sans", "text.color": "#24343f"})
    n = len(rows)
    fig = Figure(figsize=(12.4, (135 + 32 * n) / 72), facecolor="white")
    ax = fig.add_axes((0.025, 0, 0.95, 1))
    ax.set(xlim=(0, 1), ylim=(112 + 32 * n, -23))
    ax.set_axis_off()
    ax.text(0, 2, "Full request latency by stage", fontsize=18, weight="bold")
    ax.text(0, 22, "8 × RTX PRO 6000 Blackwell Server Edition   ·   10 s, 1080p preset   ·   "
            "one request per configuration   ·   seed 42",
            fontsize=10, color="#405667")

    # The middle column uses a shared linear scale. The matching stage columns give short bars exact labels.
    left, width = 0.215, 0.345
    limit = math.ceil(max(total for _, _, total in rows) / 200) * 200
    columns = (0.621, 0.690, 0.762, 0.831, 0.908, 0.997)
    header_y = 60
    ax.text(0, header_y, "Configuration", size=10, weight="bold")
    for x, label, color in zip(columns, (*STAGES, "Total"), (*COLORS, "#24343f")):
        ax.text(x, header_y, label, ha="right", size=10, weight="bold")
        ax.plot([x - 0.030, x], [header_y + 5] * 2, color=color, lw=2, solid_capstyle="butt")
    for tick in (0, limit / 2, limit):
        x = left + width * tick / limit
        ax.text(x, header_y, f"{tick:,.0f} s", size=9, ha="center", color="#52616c")
        ax.plot([x, x], [header_y + 6, 91 + 32 * (n - 1)], color="#dde3e6", lw=0.6, zorder=0)

    for i, (label, values, total) in enumerate(rows):
        y = 83 + 32 * i
        ax.text(0, y, label, va="center", size=10.4)
        start = left
        for duration, color in zip(values, COLORS):
            length = width * duration / limit
            ax.barh(y, length, height=14, left=start, color=color, linewidth=0)
            start += length
        for x, value in zip(columns[:-1], values):
            ax.text(x, y, f"{value:,.2f}", ha="right", va="center", size=10)
        ax.text(columns[-1], y, f"{total:,.2f}", ha="right", va="center", size=10.5, weight="bold")

    footer = 84 + 32 * n
    ax.text(0, footer, "Seconds from the ready model receiving the request through saving the MP4. "
            "Pre ends when the 100-step preview starts. Refiner runs 5 steps.", size=9.4)
    ax.text(0, footer + 15, "Media covers audio/video decoding and pixel conversion. "
            "Other includes stage transitions, encoding and muxing. Values rounded independently.", size=9.4)
    fig.savefig(OUTPUT, metadata={"Date": None, "Creator": None, "Title": "Full request latency by stage",
                                 "Description": "Each bar is one full request from measurements/primary. "
                                                "The adjacent columns give its stage and total durations in seconds."})
    # The SVG contains only local shapes and text and needs no external DTD.
    svg = OUTPUT.read_text()
    start = svg.find("<!DOCTYPE")
    if start >= 0:
        svg = svg[:start] + svg[svg.index(">", start) + 2:]
    OUTPUT.write_text("\n".join(line.rstrip() for line in svg.splitlines()) + "\n")


if __name__ == "__main__":
    main()
