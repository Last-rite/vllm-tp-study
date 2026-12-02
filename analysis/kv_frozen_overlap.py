"""Freeze two historical routers, replay their choices, and reveal both worker costs."""
import argparse
import json

import numpy as np

from analysis.kv_context_overlap import token_id, write
from analysis.kv_exact_runs import frozen_choices, matching_runs
from analysis.kv_frozen_overlap_inputs import ASSETS, OUT, PREVIOUS, WORK, targets
from analysis.kv_history_sweep import digest, jsonlines
from analysis.kv_training_size_inputs import OUT as SIZE


def load(name):
    return json.loads((OUT/name).read_text())


def setup():
    split = load("split.json")
    assert split["protocol"] == digest(OUT/"protocol.md")
    assert split["fits"] == digest(PREVIOUS/"fits.json")
    assert split["episodes"] == digest(WORK/"episodes.jsonl")
    fit = json.loads((PREVIOUS/"fits.json").read_text())
    fit["models"] = {arm: fit["models"][name] for arm, name in
                     (("metadata", "new_only_exact_16"), ("l1", "new_only_exact_l1_16"))}
    eps = jsonlines(WORK/"episodes.jsonl")
    assert [ep["family"] for ep in eps] == split["holdout"] and len(eps) == 16
    return eps, fit


def placements(ep, history, fit):
    rows = []
    for condition, prompt in targets(ep):
        runs = [matching_runs(prompt["tokens"][:40], prime["tokens"][:40]) for prime in ep["primes"]]
        rows.append(dict(**condition, family=ep["family"], request=ep["request"], tokens=len(prompt["tokens"]),
                         token_id=token_id(prompt), runs=[list(pair) for pair in runs],
                         chosen=frozen_choices(ep, prompt, history, fit)))
    return rows


def verify_seal():
    seal = load("seal.json")
    for key in ("split.json", "choices.json", "prior_l1.npz"):
        assert digest(OUT/key) == seal[key]
    return seal


def freeze(audit=False):
    eps, fit = setup()
    rows, histories, preps = [], {}, {}
    if audit:
        verify_seal()
        with np.load(OUT/"prior_l1.npz") as data:
            for ep in eps:
                rows.extend(placements(ep, data[ep["request"]], fit))
        assert rows == load("choices.json")
        print(f"Verified {2*len(rows)} pre-dispatch choices.", flush=True)
        return
    assert not (OUT/"observations").exists() and not (OUT/"seal.json").exists()
    manifest = json.loads((WORK/"paired/probe_manifest.json").read_text())
    previous = json.loads((SIZE/"seal.json").read_text())["prepare_manifest"]
    assert manifest["episodes"] == digest(WORK/"episodes.jsonl")
    assert all(manifest[k] == previous[k] for k in ("config", "probe", "shard", "torch", "threads"))
    for ep in eps:
        req = ep["request"]
        path = WORK/"paired"/(req+".prepare.npz")
        preps[req] = digest(path)
        with np.load(path) as data:
            assert set(data.files) == {"donor", "prior"}
            histories[req] = data["prior"][:, :, 2]
        rows.extend(placements(ep, histories[req], fit))
    assert len(rows) == len({r["token_id"] for r in rows}) == 240
    write(OUT/"choices.json", rows)
    np.savez_compressed(OUT/"prior_l1.npz", **histories)
    write(OUT/"seal.json", {**{f: digest(OUT/f) for f in ("choices.json", "prior_l1.npz", "split.json")},
                            "prepares": preps, "probe_manifest": manifest})
    print("Froze 480 choices on 240 distinct prompts.", flush=True)


def read_scores(path, binding, keys, length):
    with np.load(path) as data:
        assert str(data["binding"]) == binding and set(data.files) == keys | {"binding"}
        scores = {k: data[k] for k in keys}
    assert all(s.shape == (2, length) and np.isfinite(s).all() for s in scores.values())
    return scores


def reveal():
    import torch
    from analysis.kv_e1_probe import Probe, measure

    eps, _ = setup()
    seal = verify_seal()
    binding = digest(OUT/"seal.json")
    locked = load("choices.json")
    dest = OUT/"observations"
    dest.mkdir(exist_ok=True)
    torch.set_num_threads(4)
    probe = Probe(ASSETS)
    for ep in eps:
        req = ep["request"]
        length = ep["length"]
        prompts = {token_id(p): p for _, p in targets(ep)}
        assert set(prompts) == {r["token_id"] for r in locked if r["request"] == req}
        path = dest/(req+".npz")
        if path.exists():
            read_scores(path, binding, set(prompts), length)
            continue
        prep = WORK/"paired"/(req+".prepare.npz")
        assert digest(prep) == seal["prepares"][req]
        with np.load(prep) as data:
            donors = torch.from_numpy(data["donor"])
            historical_scores = data["prior"][:, :, 0]
        observed = {}
        for key, prompt in prompts.items():
            fresh, attention = probe.signature(prompt, length)
            observed[key] = np.stack([measure(fresh, d, attention)[:, 0] for d in donors])
        for worker, prime in enumerate(ep["primes"]):
            np.testing.assert_array_equal(observed[token_id(prime)][worker], historical_scores[worker])
        tmp = path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, binding=binding, **observed)
        read_scores(tmp, binding, set(prompts), length)
        tmp.replace(path)
        print("Measured", ep["family"], len(observed), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "audit", "reveal"))
    stage = parser.parse_args().stage
    if stage == "reveal":
        reveal()
    else:
        freeze(audit=stage == "audit")
