"""Exercise the precision diagnostic with genuine native attention and a small CPU model."""

from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM
from transformers.models.qwen3 import modeling_qwen3 as qwen


class PrecisionControl(unittest.TestCase):
    def test_native_packed_cache_and_common_teacher(self):
        root = Path(__file__).resolve().parents[1]
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(sys, "path", [str(root / "harness"), tmp, *sys.path]),
            torch.random.fork_rng(devices=[]),
        ):
            (Path(tmp) / "kv_executor.py").write_bytes(
                subprocess.check_output(
                    [
                        "git",
                        "show",
                        "96b5b5e4a776be8375f019131fad234dcf2f8231:harness/kv_executor.py",
                    ],
                    cwd=root,
                )
            )
            import kv_full_prefix_precision as d

            torch.manual_seed(1817)
            config = Qwen3Config(
                vocab_size=83,
                hidden_size=32,
                intermediate_size=44,
                num_hidden_layers=7,
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=8,
            )
            m = Qwen3ForCausalLM(config).eval()
            m.config._attn_implementation = "eager"
            case = dict(tokens=list(range(1, 73)), prefix=11, start=19, length=10)
            stock = qwen.Qwen3Attention.forward
            result, _ = d.diagnose(m, case)
            self.assertIs(qwen.Qwen3Attention.forward, stock)
            self.assertEqual(
                result["teacher"], [r["argmax"] for r in result["tops"]["dense"][:3]]
            )
            for v in result["pairs"].values():
                self.assertEqual(len(v["last_token_residual_max_by_block"]), 7)
                self.assertEqual(len(v["logits"]), 4)
                self.assertTrue(
                    all(z["same_top"] and z["max_abs"] < 1e-5 for z in v["logits"])
                )
            self.assertTrue(
                all(max(v) < 1e-5 for v in result["cache_max_by_block"].values())
            )
            teacher = [77, 75, 71]
            result, _ = d.diagnose(m, case, teacher)
            self.assertEqual(result["teacher"], teacher)
            self.assertIs(qwen.Qwen3Attention.forward, stock)
