"""Independent native-prefix diagnostic on five trained Qwen3 blocks and the first stopped case."""

import argparse
from pathlib import Path

import torch
import transformers
from transformers import DynamicCache

from analysis.kv_e1_probe import Probe, SHARD_SHA
from analysis.kv_cache_residency import read, digest
from analysis.kv_long_agent_external import keep
from analysis.kv_openhands_cumulative_prefix import OUT, ROOT, STAGE, SEAL
from analysis.kv_overnight_screen import private_rows
from analysis.kv_recurrence_inputs import token_hash


@torch.inference_mode()
def run(assets):
    torch.set_num_threads(4)
    packet = private_rows(ROOT / "probe.json.gz")
    case = packet["cases"][0]
    stop = read(OUT / (STAGE + "-stopped-results.json"))
    assert stop["design"] == packet["design"] == digest(SEAL) and stop["timed"] == 0
    r = read(SEAL)["rows"][0]
    assert case["id"] == r["id"] and token_hash(case["target"]["tokens"]) == r["target"]
    p = case["workers"][0]["prefix"]
    model = Probe(assets).model
    model.config._attn_implementation = "sdpa"
    # Only the embeddings at these input IDs are needed. Preserve the BF16 source weights.
    slices = [(48, 80), (96, 160)]
    inputs = [
        model.embed_tokens(torch.tensor([case["target"]["tokens"][p - a : p + b]]))
        for a, b in slices
    ]
    model.embed_tokens = torch.nn.Identity()

    def native(x, cache=None, bad_positions=False):
        pos = torch.arange(x.shape[1])[None] if bad_positions else None
        if cache is None:
            cache = DynamicCache(config=model.config)
        out = model(
            inputs_embeds=x,
            past_key_values=cache,
            position_ids=pos,
            use_cache=True,
            output_hidden_states=True,
        )
        return [
            h[0, -1].clone().float() for h in out.hidden_states[1:]
        ], out.past_key_values

    original_inv_freq = model.rotary_emb.inv_freq.detach().clone()
    outcomes = []
    for dtype in (torch.bfloat16, torch.float32):
        # Probe loads original stored BF16 values. Promoting them changes arithmetic only.
        model.to(dtype)
        model.rotary_emb.inv_freq = original_inv_freq.clone()
        for (a, b), emb in zip(slices, inputs, strict=True):
            x = emb.to(dtype)
            full, _ = native(x)
            again, _ = native(x)
            assert all(torch.equal(s, t) for s, t in zip(full, again, strict=True))
            comps = {}
            for name, reset in (("split", False), ("reset_rotary_positions", True)):
                _, past = native(x[:, :a])
                y, updated = native(x[:, a:], past, reset)
                assert updated.get_seq_length() == a + b
                comps[name] = [
                    dict(
                        max_abs=float((s - t).abs().max()),
                        rms=float((s - t).square().mean().sqrt()),
                    )
                    for s, t in zip(full, y, strict=True)
                ]
            outcomes.append(
                dict(
                    dtype=str(dtype),
                    prefix=a,
                    length=a + b,
                    dense_repeat_bit_exact=True,
                    by_layer=comps,
                )
            )
            print(dtype, a + b, {k: v[-1] for k, v in comps.items()}, flush=True)
    keep(
        OUT / (STAGE + "-cpu-native-precision.json"),
        dict(
            stopped_design=stop["design"],
            source_target=r["target"],
            source_prefix=p,
            shard_sha256=SHARD_SHA,
            torch=str(torch.__version__),
            transformers=transformers.__version__,
            threads=torch.get_num_threads(),
            layers=5,
            rows=outcomes,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets", type=Path, default=Path("../kv-e1-inputs"))
    run(p.parse_args().assets)
