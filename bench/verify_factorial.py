"""Run preview_only.py and record which kernels executed in the U4/CFG factorial."""
import atexit
from collections import Counter
from functools import wraps
import json
import os
from pathlib import Path
import runpy
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inference.infra.parallelism import sm120_exchange, sm120_ring_attention
from inference.model import sm120_int8_projection
from inference.infra.checkpoint import load_checkpoint

counts = Counter()


def count_calls(module, name):
    original = getattr(module, name)

    @wraps(original)
    def wrapped(*args, **kwargs):
        counts[name] += 1
        return original(*args, **kwargs)

    setattr(module, name, wrapped)


def record_projection_weights():
    original = load_checkpoint.load_magi2_model

    @wraps(original)
    def load(*args, **kwargs):
        model = original(*args, **kwargs)
        for name, module in model.named_modules():
            if name.endswith((".attention.linear_qkv", ".attention.linear_proj", ".mlp.split_linear")):
                kind = name.rsplit(".", 1)[-1]
                if hasattr(module, "_attention_w8"):
                    counts[kind + "_int8_weights"] += 1
                elif hasattr(module, "_fp8_weight"):
                    counts[kind + "_fp8_weights"] += 1
        return model

    load_checkpoint.load_magi2_model = load


if __name__ == "__main__":
    import sageattention
    count_calls(sageattention, "sageattn_qk_int8_pv_fp8_cuda")
    count_calls(sm120_exchange, "exchange_qkv")
    count_calls(sm120_ring_attention, "_cfg_attention")
    count_calls(sm120_int8_projection, "apply")
    record_projection_weights()
    rank = int(os.environ["LOCAL_RANK"])
    path = Path(f"/out/factorial-paths-{rank}.json")
    atexit.register(lambda: path.write_text(json.dumps(dict(counts))))
    runpy.run_path(str(Path(__file__).with_name("preview_only.py")), run_name="__main__")
