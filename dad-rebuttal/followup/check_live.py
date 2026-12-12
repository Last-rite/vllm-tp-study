"""Zero-SU regression for physical page storage and the compiled OpenHands scorer."""

import argparse
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace
import torch
from transformers import DynamicCache, Qwen3Config, Qwen3ForCausalLM
from openhands_worker import Pages, qualify_worker
from openhands_live import read_packet, actions
from analysis.kv_cache_residency import read
from analysis.kv_scale_lock import score_snapshot
from analysis.kv_local_mode_transfer import LOCK
from analysis.kv_trust_inputs import GATE


def storage():
    config = Qwen3Config(
        num_hidden_layers=2,
        hidden_size=16,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=4,
        intermediate_size=32,
    )
    model = SimpleNamespace(config=config, device="cpu")
    pages = Pages(4)
    cache = DynamicCache(config=config)
    for j in range(2):
        x = torch.arange(384).reshape(1, 2, 48, 4) + 1000 * j
        cache.update(x, x + 7, j)
    assert pages.write([3, 4, 5], cache) == (0, [])
    for j, layer in enumerate(pages.prefix(model, [3, 4, 5]).layers):
        assert torch.equal(layer.keys, cache.layers[j].keys) and torch.equal(
            layer.values, cache.layers[j].values
        )
    assert pages.write([7, 8, 9], cache) == (0, [5, 4])
    assert list(pages.lru) == [3, 9, 8, 7]
    restored = pages.prefix(model, [7, 8, 9])
    for j in range(2):
        assert torch.equal(restored.layers[j].values, cache.layers[j].values)


@torch.inference_mode()
def model_smoke():
    # Cheap end-to-end worker qualification using deterministic random CPU weights.
    torch.manual_seed(31415)
    config = Qwen3Config(
        num_hidden_layers=6,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        hidden_size=32,
        intermediate_size=48,
        vocab_size=128,
        max_position_embeddings=4096,
    )
    config._attn_implementation = "eager"
    model = Qwen3ForCausalLM(config).to(torch.bfloat16).eval()
    qualify_worker(model, [i % 128 for i in range(2200)], 1.0)
    print(
        "OK: tiny CPU Qwen3 passed forced-fresh, paged-prefix and 2,048-row verified execution"
    )


def policy(stage):
    old = read(Path("results/kv/four_arm/decisions.json"))
    models = read(LOCK)["models"]
    threshold = read(GATE)["threshold"]
    tests = 0
    for e in read(stage / "groups.json"):
        packet = read_packet(stage, e)
        rs = packet["rows"]
        for key in packet["gains"]:
            o, p, i = map(int, key.split(","))
            origin_row = rs[o]
            origin = dict(
                start=origin_row["start"],
                tokens=origin_row["tokens"][: origin_row["start"] + 2048],
            )
            last_pre = 16 if p >= 0 else 0
            prior = (
                None
                if p < 0
                else dict(start=rs[p]["start"], tokens=rs[p]["tokens"], prefix=last_pre)
            )
            row = rs[i]
            for base in (0, min(row["start"] // 16 * 16, 256)):
                for resident in ((0,), (1,), (0, 1)):
                    for native in (0, 1):
                        pres = [base, 0]
                        sides = [
                            dict(
                                prefix=pres[w],
                                origin=origin if w in resident else None,
                                prior=prior if w in resident else None,
                                history_key=None,
                            )
                            for w in (0, 1)
                        ]
                        snap = dict(row, id=row["id"], native=native, workers=sides)
                        ref = score_snapshot(
                            snap, {}, old, models, old["margin_ms"], threshold
                        )["actions"]
                        banks = [
                            OrderedDict({row["key"]: (o, p, last_pre)})
                            if w in resident
                            else {}
                            for w in (0, 1)
                        ]
                        a, b, _ = actions(packet, i, pres, banks, native)
                        assert (a, b) == (ref["A_plus"], ref["B"]), (
                            e["file"],
                            key,
                            ref,
                            (a, b),
                        )
                        tests += 1
    assert tests
    print(
        f"OK: physical page roundtrip and eviction; {tests} frozen-scorer action comparisons"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", type=Path)
    a = p.parse_args()
    storage()
    model_smoke()
    policy(a.stage)
