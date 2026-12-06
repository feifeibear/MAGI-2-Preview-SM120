"""Self-describing safetensors checkpoint format for magi2-quant.

Every quantized component directory (`preview/`, `refiner/`, `text_encoder/`) stores:
  - `model-XXXXX-of-YYYYY.safetensors` + `model.safetensors.index.json`
  - `quant_meta.json`: per-tensor metadata recording original shape, padded shape,
    format (`nvfp4_moe`, `nvfp4_linear`, `fp8_moe`), algorithm, scale layout, and
    optional SmoothQuant / SVDQuant auxiliary tensor suffixes.

Tensor naming convention (for an original parameter key `K`, e.g. `...linear_qkv.weight`
or `...moe_mlp.W_gate`):
  - NVFP4 Routed MoE (`format="nvfp4_moe"`):
      `{K}.nvfp4_weight`       : [E, N_out, K_in//2] uint8 (E2M1x2)
      `{K}.nvfp4_scale`        : [E, N_out, K_in//16] uint8 (raw float8_e4m3fn bytes, linear layout)
      `{K}.nvfp4_global_scale` : [E] float32 (inv_global_scale = 448*6 / amax)
      Note: Dim 0 is ALWAYS E (= num_heads * num_experts), preserving EP slicing.
  - NVFP4 Dense / GroupedLinear (`format="nvfp4_linear"`):
      `{K}.nvfp4_weight`       : [E, N_pad, K_pad//2] uint8 (E=1 for standard 2D Linear)
      `{K}.nvfp4_scale`        : [E, sf_bytes...] uint8 (float8_e4m3fn bytes in layout_128x4)
      `{K}.nvfp4_global_scale` : [E] float32 (inv_global_scale = 448*6 / amax)
      `{K}.smooth_scale`       : [E, K_pad] bfloat16 (optional: inv_s = 1 / s for input scaling)
      `{K}.svd_l1`             : [E, N_pad, rank] bfloat16 (optional)
      `{K}.svd_l2`             : [E, K_pad, rank] bfloat16 (optional)
  - FP8 Routed MoE (`format="fp8_moe"`):
      `{K}.fp8_weight`         : [E, K_in, N_out] uint8 (raw float8_e4m3fn bytes)
      `{K}.fp8_scale`          : [E] float32 (amax / 448)
"""

from __future__ import annotations

import json
import os
from typing import Any

QUANT_FORMAT_VERSION = "1.0"
QUANT_META_FILENAME = "quant_meta.json"
QUANT_MANIFEST_FILENAME = "quant_manifest.json"

NVFP4_WEIGHT_SUFFIX = ".nvfp4_weight"
NVFP4_SCALE_SUFFIX = ".nvfp4_scale"
NVFP4_GLOBAL_SCALE_SUFFIX = ".nvfp4_global_scale"
SMOOTH_SCALE_SUFFIX = ".smooth_scale"
SVD_L1_SUFFIX = ".svd_l1"
SVD_L2_SUFFIX = ".svd_l2"
FP8_WEIGHT_SUFFIX = ".fp8_weight"
FP8_SCALE_SUFFIX = ".fp8_scale"

ALL_QUANT_SUFFIXES = (
    NVFP4_WEIGHT_SUFFIX,
    NVFP4_SCALE_SUFFIX,
    NVFP4_GLOBAL_SCALE_SUFFIX,
    SMOOTH_SCALE_SUFFIX,
    SVD_L1_SUFFIX,
    SVD_L2_SUFFIX,
    FP8_WEIGHT_SUFFIX,
    FP8_SCALE_SUFFIX,
)


def is_quantized_dir(checkpoint_dir: str) -> bool:
    return os.path.isfile(os.path.join(checkpoint_dir, QUANT_META_FILENAME))


def load_quant_meta(checkpoint_dir: str) -> dict[str, Any]:
    path = os.path.join(checkpoint_dir, QUANT_META_FILENAME)
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_quant_meta(checkpoint_dir: str, meta: dict[str, Any]) -> str:
    path = os.path.join(checkpoint_dir, QUANT_META_FILENAME)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, sort_keys=True)
    return path


def save_quant_manifest(root_dir: str, manifest: dict[str, Any]) -> str:
    path = os.path.join(root_dir, QUANT_MANIFEST_FILENAME)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)
    return path


def strip_quant_suffix(key: str) -> tuple[str, str | None]:
    for sfx in ALL_QUANT_SUFFIXES:
        if key.endswith(sfx):
            return key[: -len(sfx)], sfx
    return key, None
