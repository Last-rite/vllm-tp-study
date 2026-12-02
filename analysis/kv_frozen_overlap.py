"""Freeze two historical routers, replay their choices, and reveal both worker costs."""
import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Callable
import json

import numpy as np

from analysis.kv_context_overlap import token_id, write
from analysis.kv_exact_runs import frozen_choices, matching_runs
from analysis.kv_frozen_overlap_inputs import ASSETS, OUT, PREVIOUS, WORK, targets
from analysis.kv_history_sweep import digest, jsonlines
from analysis.kv_training_size_inputs import OUT as SIZE


@dataclass(frozen=True)
class OverlapStudy:
    out: Path
    work: Path
    articles: int
    prompts_per_article: int
    targets: Callable


DISCOVERY = OverlapStudy(OUT, WORK, 16, 15, targets)


def load(name, study=DISCOVERY):
    return json.loads((study.out/name).read_text())


def setup(study=DISCOVERY):
    split = load("split.json", study)
    assert split["protocol"] == digest(study.out/"protocol.md")
    assert split["fits"] == digest(PREVIOUS/"fits.json")
    assert split["episodes"] == digest(study.work/"episodes.jsonl")
    fit = json.loads((PREVIOUS/"fits.json").read_text())
    fit["models"] = {arm: fit["models"][name] for arm, name in
                     (("metadata", "new_only_exact_16"), ("l1", "new_only_exact_l1_16"))}
    eps = jsonlines(study.work/"episodes.jsonl")
    assert [ep["family"] for ep in eps] == split["holdout"] and len(eps) == study.articles
    return eps, fit


def placements(ep, history, fit, study=DISCOVERY):
    rows = []
    for condition, prompt in study.targets(ep):
        runs = [matching_runs(prompt["tokens"][:40], prime["tokens"][:40]) for prime in ep["primes"]]
        rows.append(dict(**condition, family=ep["family"], request=ep["request"], tokens=len(prompt["tokens"]),
                         token_id=token_id(prompt), runs=[list(pair) for pair in runs],
                         chosen=frozen_choices(ep, prompt, history, fit)))
    return rows


def verify_seal(study=DISCOVERY):
    seal = load("seal.json", study)
    for key in ("split.json", "choices.json", "prior_l1.npz"):
        assert digest(study.out/key) == seal[key]
    return seal


def freeze(audit=False, study=DISCOVERY):
    eps, fit = setup(study)
    rows, histories, preps = [], {}, {}
    if audit:
        verify_seal(study)
        with np.load(study.out/"prior_l1.npz") as data:
            for ep in eps:
                rows.extend(placements(ep, data[ep["request"]], fit, study))
        assert rows == load("choices.json", study)
        print(f"Verified {2*len(rows)} pre-dispatch choices.", flush=True)
        return
    assert not (study.out/"observations").exists() and not (study.out/"seal.json").exists()
    manifest = json.loads((study.work/"paired/probe_manifest.json").read_text())
    previous = json.loads((SIZE/"seal.json").read_text())["prepare_manifest"]
    assert manifest["episodes"] == digest(study.work/"episodes.jsonl")
    assert all(manifest[k] == previous[k] for k in ("config", "probe", "shard", "torch", "threads"))
    for ep in eps:
        req = ep["request"]
        path = study.work/"paired"/(req+".prepare.npz")
        preps[req] = digest(path)
        with np.load(path) as data:
            assert set(data.files) == {"donor", "prior"}
            histories[req] = data["prior"][:, :, 2]
        rows.extend(placements(ep, histories[req], fit, study))
    assert len(rows) == len({r["token_id"] for r in rows}) == study.articles * study.prompts_per_article
    write(study.out/"choices.json", rows)
    np.savez_compressed(study.out/"prior_l1.npz", **histories)
    write(study.out/"seal.json", {**{f: digest(study.out/f) for f in ("choices.json", "prior_l1.npz", "split.json")},
                            "prepares": preps, "probe_manifest": manifest})
    print(f"Froze {2*len(rows)} choices on {len(rows)} distinct prompts.", flush=True)


def read_scores(path, binding, keys, length):
    with np.load(path) as data:
        assert str(data["binding"]) == binding and set(data.files) == keys | {"binding"}
        scores = {k: data[k] for k in keys}
    assert all(s.shape == (2, length) and np.isfinite(s).all() for s in scores.values())
    return scores


def reveal(study=DISCOVERY):
    import torch
    from analysis.kv_e1_probe import Probe, measure

    eps, _ = setup(study)
    seal = verify_seal(study)
    binding = digest(study.out/"seal.json")
    locked = load("choices.json", study)
    dest = study.out/"observations"
    dest.mkdir(exist_ok=True)
    torch.set_num_threads(4)
    probe = Probe(ASSETS)
    for ep in eps:
        req = ep["request"]
        length = ep["length"]
        prompts = {token_id(p): p for _, p in study.targets(ep)}
        assert set(prompts) == {r["token_id"] for r in locked if r["request"] == req}
        path = dest/(req+".npz")
        if path.exists():
            read_scores(path, binding, set(prompts), length)
            continue
        prep = study.work/"paired"/(req+".prepare.npz")
        assert digest(prep) == seal["prepares"][req]
        with np.load(prep) as data:
            donors = torch.from_numpy(data["donor"])
            historical_scores = data["prior"][:, :, 0]
        observed = {}
        for key, prompt in prompts.items():
            fresh, attention = probe.signature(prompt, length)
            observed[key] = np.stack([measure(fresh, d, attention)[:, 0] for d in donors])
        for worker, prime in enumerate(ep["primes"]):
            if token_id(prime) in observed:
                np.testing.assert_array_equal(observed[token_id(prime)][worker], historical_scores[worker])
        tmp = path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, binding=binding, **observed)
        read_scores(tmp, binding, set(prompts), length)
        tmp.replace(path)
        print("Measured", ep["family"], len(observed), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "audit", "reveal"))
    parser.add_argument("--replication", action="store_true", help="use the new-question replication cohort")
    args = parser.parse_args()
    study = DISCOVERY
    if args.replication:
        from analysis.kv_overlap_replication_inputs import OUT as rep_out, WORK as rep_work, new_targets
        study = OverlapStudy(rep_out, rep_work, 32, 5, new_targets)
    stage = args.stage
    if stage == "reveal":
        reveal(study)
    else:
        freeze(audit=stage == "audit", study=study)
