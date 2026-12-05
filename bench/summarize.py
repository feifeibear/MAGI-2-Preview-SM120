"""Print steady-state preview measurements for each finished run."""
import argparse
import json
from pathlib import Path


def summarize(path):
    data = json.loads(path.read_text())
    if not data.get("completed") or data.get("returncode") != 0:
        raise ValueError(f"{path.name} has no successful completion record")
    stats = data["summaries"]["after_warmup"]
    return {
        "variant": data["mode"],
        "steady_steps": stats["timed_steps"],
        "seconds_per_step": stats["preview_forward_seconds"] / stats["timed_steps"],
        "useful_tflops_per_gpu": stats["useful_tflops_per_gpu"],
        "bf16_reference_mfu_percent": stats["bf16_reference_mfu_percent"],
        "precision_weighted_mfu_percent": [
            stats["weighted_mfu_percent_fp32_operands_at_tf32_peak"],
            stats["weighted_mfu_percent_fp32_operands_at_fp32_peak"],
        ],
        "cold_wall_seconds": data["cold_start_wall_s"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metrics", nargs="+", type=Path)
    print(json.dumps([summarize(p) for p in parser.parse_args().metrics], indent=2))
