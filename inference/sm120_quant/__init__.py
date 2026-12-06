"""SM120 NVFP4 online inference kernels & quantized checkpoint runtime loader.

Loads offline-quantized checkpoints produced by MAGI-2-Preview-Quant (QUANT_FORMAT_VERSION = "1.0").
"""

from inference.sm120_quant.format import QUANT_FORMAT_VERSION
from inference.sm120_quant.runtime_patch import install_magi2_quant_runtime

__all__ = ["QUANT_FORMAT_VERSION", "install_magi2_quant_runtime"]
