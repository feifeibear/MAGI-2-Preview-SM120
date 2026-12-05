"""Validate explicitly requested SM120 precision modes before reading weights."""

import os


def validate_precision_options(get_capability, deterministic_algorithms=False):
    # (ordinary modes, low-precision modes). Empty or absent optional switches
    # retain upstream behavior without probing the device.
    choices = {
        "MOE": (("bf16", "compat"), ("fp8", "nvfp4")),
        "DENSE": (("bf16",), ("fp8",)),
        "EXCHANGE": (("bf16",), ("fp8",)),
        "ATTN_PROJ": (("bf16",), ("int8-row", "int8-group128", "int8-smooth")),
        "PREVIEW_ATTN": (("fa2",), ("triton-fp8", "sage-int8-fp8", "sage2-batched",
                                     "sage3-fp4", "sage3-fp4-global", "int8-qk-pv", "int8-qk-pv-smooth")),
        "MHC": (("fp32",), ("bf16x2",)),
    }
    requested = {}
    for name, (ordinary, quantized) in choices.items():
        key = f"MAGI2_SM120_{name}"
        value = os.getenv(key)
        if value is None or (value == "" and name != "PREVIEW_ATTN"):
            continue
        if value not in ordinary + quantized:
            raise ValueError(f"{key}={value!r} is invalid. Expected one of {', '.join(ordinary + quantized)}")
        if value in quantized:
            requested[name] = f"{key}={value}"

    if not requested:
        return
    if get_capability() != (12, 0):
        raise ValueError(f"SM120 is required for {', '.join(requested.values())}")
    if deterministic_algorithms or os.getenv("MAGI2_DETERMINISTIC") == "1":
        # The vendored global deterministic path switches experts, dense
        # projections, and exchanges back to BF16. Quantized attention does
        # not consume the deterministic argument passed to FlashAttention.
        conflicts = [flag for name, flag in requested.items() if name != "MHC"]
        if conflicts:
            raise ValueError(f"Global deterministic algorithms (MAGI2_DETERMINISTIC) are incompatible with {', '.join(conflicts)}")
