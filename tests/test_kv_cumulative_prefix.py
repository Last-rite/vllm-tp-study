import subprocess
import sys
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM
from transformers.models.qwen3 import modeling_qwen3 as qwen


class PrefixContinuation(unittest.TestCase):
    def test_cached_prefix_and_noncontiguous_interior_against_full_prefill(self):
        # Reproduce the reference from the team's Git object, also on fresh checkouts.
        root = Path(__file__).resolve().parents[1]
        source = "96b5b5e4a776be8375f019131fad234dcf2f8231:harness/kv_executor.py"
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(sys, "path", [str(root / "harness"), tmp, *sys.path]),
            patch.object(qwen.Qwen3Attention, "forward", qwen.Qwen3Attention.forward),
            patch.object(qwen.Qwen3Attention, "_kvexec_patched", False, create=True),
            patch.object(
                qwen.ALL_ATTENTION_FUNCTIONS,
                "get_interface",
                getattr(
                    qwen.ALL_ATTENTION_FUNCTIONS,
                    "get_interface",
                    qwen.ALL_ATTENTION_FUNCTIONS.get,
                ),
                create=True,
            ),
        ):
            (Path(tmp) / "kv_executor.py").write_bytes(
                subprocess.check_output(["git", "show", source], cwd=root)
            )
            import kv_cumulative_prefix as runner

            with torch.random.fork_rng(devices=[]), torch.inference_mode():
                torch.manual_seed(719)
                cfg = Qwen3Config(
                    vocab_size=79,
                    hidden_size=32,
                    intermediate_size=48,
                    num_hidden_layers=7,
                    num_attention_heads=4,
                    num_key_value_heads=2,
                    head_dim=8,
                )
                model = Qwen3ForCausalLM(cfg).eval()
                model.config._attn_implementation = "eager"
                runner.prepare_reference()
                tokens = list(range(1, 29))
                case = dict(
                    tokens=tokens,
                    matched=list(range(9, 17)),
                    anchors=[23, 24, 25, 26, 27],
                )
                src = dict(tokens=[50] * 6 + tokens[9:17], start=6)
                donor = runner.donor_state(model, src, 8)
                dense, all_kv = runner.forward(model, tokens)
                for p in (1, 6, 9):
                    _, prefix = runner.forward(model, tokens[:p])
                    snapshot = [
                        (x.keys.clone(), x.values.clone()) for x in prefix.layers
                    ]
                    logits, kv = runner.forward(model, tokens[p:], prefix)
                    torch.testing.assert_close(logits, dense, atol=1e-5, rtol=1e-5)
                    modes = [
                        None,
                        list(range(28)),
                        [i for i in range(28) if i not in (9, 12, 16)],
                    ]
                    for forced in modes:
                        # Same donor, score rule and logical key positions, once from
                        # scratch and once continuing from a resident dense prefix.
                        _, empty = runner.forward(model, tokens[:1])
                        empty.crop(0)
                        ref, ref_cache, ref_scores = runner.hybrid(
                            model, case, donor, empty, 3, 0.002, forced
                        )
                        got, actual, scores = runner.hybrid(
                            model, case, donor, prefix, 3, 0.002, forced
                        )
                        torch.testing.assert_close(got, ref, atol=1e-5, rtol=1e-5)
                        reference_cache = (
                            all_kv if forced == list(range(28)) else ref_cache
                        )
                        for layer, expected in zip(
                            actual.layers, reference_cache.layers, strict=True
                        ):
                            torch.testing.assert_close(
                                layer.keys, expected.keys, atol=1e-5, rtol=1e-5
                            )
                            torch.testing.assert_close(
                                layer.values, expected.values, atol=1e-5, rtol=1e-5
                            )
                        if forced is None:
                            torch.testing.assert_close(
                                scores, ref_scores, atol=1e-5, rtol=1e-5
                            )
                        for name, checks in runner.compare_continuations(
                            model, dict(dense=(ref, ref_cache), combined=(got, actual))
                        ).items():
                            self.assertTrue(
                                all(
                                    c["same_top"] and c["max_abs"] < 1e-5
                                    for c in checks
                                ),
                                name,
                            )
                    self.assertEqual(prefix.get_seq_length(), p)
                    for layer, (k, v) in zip(prefix.layers, snapshot, strict=True):
                        self.assertTrue(
                            torch.equal(layer.keys, k) and torch.equal(layer.values, v)
                        )
