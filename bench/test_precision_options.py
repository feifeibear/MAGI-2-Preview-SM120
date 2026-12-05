"""CPU regressions for explicit SM120 requests and the unchanged generic default."""
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "inference" / "common"))
from sm120_options import validate_precision_options


class PrecisionRequests(unittest.TestCase):
    def test_generic_defaults_do_not_probe_hardware(self):
        for values in ({}, {"MAGI2_SM120_MOE": "bf16", "MAGI2_SM120_ATTN_PROJ": "bf16"}):
            with self.subTest(values=values), patch.dict(os.environ, values, clear=True):
                device = Mock()
                validate_precision_options(device)
                device.assert_not_called()

    def test_quantized_requests_require_sm120(self):
        for option, mode in (("MOE", "fp8"), ("MOE", "nvfp4"), ("DENSE", "fp8"),
                             ("EXCHANGE", "fp8"), ("ATTN_PROJ", "int8-row"),
                             ("PREVIEW_ATTN", "sage-int8-fp8"), ("MHC", "bf16x2")):
            key = f"MAGI2_SM120_{option}"
            with self.subTest(mode=mode), patch.dict(os.environ, {key: mode}, clear=True):
                validate_precision_options(lambda: (12, 0))
                for capability in ((9, 0), None):
                    with self.assertRaisesRegex(ValueError, key):
                        validate_precision_options(lambda: capability)
                if option != "MHC":
                    os.environ["MAGI2_DETERMINISTIC"] = "1"
                    with self.assertRaisesRegex(ValueError, "MAGI2_DETERMINISTIC"):
                        validate_precision_options(lambda: (12, 0))

    def test_external_torch_deterministic_mode(self):
        with patch.dict(os.environ, {"MAGI2_SM120_MOE": "nvfp4"}, clear=True):
            with self.assertRaisesRegex(ValueError, "deterministic"):
                validate_precision_options(lambda: (12, 0), deterministic_algorithms=True)

    def test_typo_does_not_select_bf16(self):
        key = "MAGI2_SM120_MOE"
        with patch.dict(os.environ, {key: "f8p"}, clear=True):
            with self.assertRaisesRegex(ValueError, key):
                validate_precision_options(lambda: (12, 0))


if __name__ == "__main__":
    unittest.main()
