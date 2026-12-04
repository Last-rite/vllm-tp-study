"""Isolate attention weighting in the historical failed-fraction routing feature."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import subprocess

import numpy as np

from analysis.kv_context_overlap import write
from analysis.kv_history_report import paired
from analysis.kv_nano5_history_gate import (
    DATA, REV, SPLITS, OUT as BASE, context_features, difference, digest, inputs, ridge, staged_rows, verify_raw,
)
from analysis.kv_verifier_margin import OUT as MARGIN

OUT = Path("results/kv/attention_ablation")


def read(path):
    return json.loads(path.read_text())


def matched_threshold(values, wanted):
    """Nearest attainable strict-exceedance count. Ties prefer fewer failures."""
    values = np.asarray(values)
    if not values.size or not np.isfinite(values).all() or not 0 <= wanted <= values.size:
        raise ValueError("invalid calibration data or count")
    levels, freq = np.unique(values, return_counts=True)
    thresholds = np.r_[np.nextafter(float(levels[0]), -np.inf), levels]
    counts = np.r_[values.size, values.size - np.cumsum(freq)]
    best = min(range(len(counts)), key=lambda i: (abs(int(counts[i]) - wanted), int(counts[i])))
    return float(thresholds[best])


def donor_rates(values, request, threshold):
    return [float(np.mean(values[request, w] > threshold)) for w in (0, 1)]


def choice(delta, fractions, coefficients, close, metadata):
    if not close:
        return metadata
    design = np.r_[delta, fractions[0] - fractions[1]]
    return int(design @ coefficients > 0)


def freeze(repo, name):
    paths, episodes = inputs(repo, name)
    parent = MARGIN / f"{name}-lock.json"
    base = read(parent)
    train = [e for e in episodes if e["split"] == "train"]
    weighted = staged_rows(paths[1], episodes, "prime", SPLITS, prime_field="s")
    raw = staged_rows(paths[1], episodes, "prime", SPLITS, prime_field="mean_abs_drift")
    targets = staged_rows(paths[1], episodes, "paired_target", ("train",))
    train_keys = [(e["request"], w) for e in train for w in (0, 1)]
    weighted_count = sum(np.count_nonzero(weighted[key] > base["tau"]) for key in train_keys)
    calibration_rows = np.concatenate([raw[key] for key in train_keys])
    threshold = matched_threshold(calibration_rows, weighted_count)
    calibration = dict(rows=len(calibration_rows), weighted=int(weighted_count),
                       unweighted=int((calibration_rows > threshold).sum()), threshold=threshold)
    family_counts = Counter(e["family"] for e in train)
    weights = np.array([len(train)/(len(family_counts) * family_counts[e["family"]]) for e in train])
    y = [int((targets[e["request"], 0] > base["tau"]).sum())
         - int((targets[e["request"], 1] > base["tau"]).sum()) for e in train]
    features, rates = {}, {}
    for e in episodes:
        key = e["request"]
        features[key] = difference(e, raw, base["scales"]["l1"])[:6]
        rates[key] = dict(weighted=donor_rates(weighted, key, base["tau"]),
                          unweighted=donor_rates(raw, key, threshold))
    fits = {}
    for arm in ("weighted", "unweighted"):
        design = []
        for e in train:
            key = e["request"]
            a, b = rates[key][arm]
            design.append(np.r_[features[key], a - b])
        fits[arm] = ridge(np.stack(design), np.array(y), weights).tolist()
    np.testing.assert_allclose(fits["weighted"], base["fits"]["failed"], rtol=1e-12, atol=1e-12)
    old = {r["request"]: r for r in base["choices"]}
    rows = []
    for e in episodes:
        if e["split"] == "train":
            continue
        key = e["request"]
        x = features[key]
        gap = x @ base["fits"]["metadata"]
        close, metadata = bool(abs(gap) <= base["cut"]), int(gap > 0)
        selected = {k: choice(x, rates[key][k], fits[k], close, metadata) for k in fits}
        ref = old[key]
        assert (selected["weighted"], metadata, close) == (ref["gated"]["failed"], ref["gated"]["metadata"], ref["close"])
        rows.append(dict(request=key, family=e["family"], split=e["split"], close=close, metadata=metadata,
                         l1=ref["gated"]["l1"], **selected, rates=rates[key]))
    return dict(protocol=digest(OUT / "protocol.md"), parent=digest(parent), calibration=calibration,
                fits=fits, choices=rows, inputs={p.name: digest(p) for p in paths})


def summarize(rows, costs):
    families = defaultdict(list)
    changes = []
    for row in rows:
        key = row["request"]
        cc = costs[key]
        weighted, unweighted = cc[row["weighted"]], cc[row["unweighted"]]
        metrics = dict(weighted_vs_unweighted=unweighted - weighted,
                       weighted_vs_metadata=cc[row["metadata"]] - weighted,
                       unweighted_vs_metadata=cc[row["metadata"]] - unweighted)
        if "l1" in row:
            metrics["l1_vs_metadata"] = cc[row["metadata"]] - cc[row["l1"]]
        families[row["family"]].append(metrics)
        if row["weighted"] != row["unweighted"]:
            assert row["close"]
            changes.append(dict(request=key, family=row["family"], weighted=row["weighted"],
                                unweighted=row["unweighted"], costs=cc, saved=unweighted-weighted))
    family_means = {f: {k: float(np.mean([v[k] for v in group])) for k in group[0]}
                    for f, group in families.items()}
    gains = [v["weighted_vs_unweighted"] for v in family_means.values()]
    diff = [r["saved"] for r in changes]
    return dict(requests=len(rows), families=len(families), eligible=sum(r["close"] for r in rows),
                wins=sum(n > 0 for n in diff), losses=sum(n < 0 for n in diff), ties=sum(n == 0 for n in diff),
                differing_families=len({r["family"] for r in changes}), nonzero_families=sum(n != 0 for n in gains),
                changes=changes, effects={k: paired([v[k] for v in family_means.values()]) for k in metrics})


def evaluate(repo, name, lock):
    assert lock["protocol"] == digest(OUT / "protocol.md")
    assert lock["parent"] == digest(MARGIN / f"{name}-lock.json")
    verify_raw(repo, name, read(BASE / f"{name}-lock.json"))
    costs = {r["request"]: r["costs"] for r in read(BASE / f"{name}-results.json")["measured"]}
    assert set(costs) == {r["request"] for r in lock["choices"]}
    return {s: summarize([r for r in lock["choices"] if r["split"] == s], costs)
            for s in ("validation", "test")}


def audit_raw_features(repo, name, lock):
    """Independently reconstruct calibration counts, held-out fractions and choices from H100 arrays."""
    source = "h100" if name == "N42" else "swe_h100"
    relative = f"results/raw/kvroute_{source}_qwen3-8b.npz"
    git = ["git", "-C", str(repo)]
    assert subprocess.check_output(git + ["hash-object", relative]) == subprocess.check_output(
        git + ["rev-parse", REV + ":" + relative])
    _, eps = inputs(repo, name)
    with np.load(repo / relative) as raw:
        ids, pairs = raw["episode"], raw["pair"]
        selected = np.flatnonzero(pairs < 2)
        groups = ids[selected].astype(np.int64) * 2 + pairs[selected]
        order = np.argsort(groups)
        keys, starts = np.unique(groups[order], return_index=True)
        positions = dict(zip(keys, np.split(selected[order], starts[1:]), strict=True))
        weighted, unweighted = raw["s"], raw["l1"]
    reference = read(MARGIN / f"{name}-lock.json")
    decisions = {r["request"]: r for r in lock["choices"]}
    counts = Counter()
    for idx, e in zip(np.unique(ids), eps, strict=True):
        idx = int(e.get("n42_episode", idx))
        rates = defaultdict(list)
        for w in (0, 1):
            pos = positions[2*idx + w]
            assert len(pos) == e["length"]
            for arm, scores, tau in (("weighted", weighted, reference["tau"]),
                                     ("unweighted", unweighted, lock["calibration"]["threshold"])):
                failed = int((scores[pos].astype(float) > tau).sum())
                rates[arm].append(failed / len(pos))
                if e["split"] == "train":
                    counts[arm] += failed
            if e["split"] == "train":
                counts["rows"] += len(pos)
        if e["split"] == "train":
            continue
        decision = decisions[e["request"]]
        assert dict(rates) == decision["rates"]
        features = [context_features(e["target"], e["donors"][w])
                    + context_features(e["target"], e["primes"][w]) for w in (0, 1)]
        delta = np.subtract(*features)
        gap = delta @ reference["fits"]["metadata"]
        for arm, (a, b) in rates.items():
            augmented = np.r_[delta, a-b] @ lock["fits"][arm]
            selected_gap = augmented if abs(gap) <= reference["cut"] else gap
            assert int(selected_gap > 0) == decision[arm]
    assert dict(counts) == {k: lock["calibration"][k] for k in ("rows", "weighted", "unweighted")}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "evaluate", "audit"))
    parser.add_argument("repo", type=Path)
    args = parser.parse_args()
    for name in DATA:
        path = OUT / f"{name}-lock.json"
        if args.stage == "freeze":
            assert not path.exists()
            write(path, freeze(args.repo, name))
        elif args.stage == "audit":
            assert freeze(args.repo, name) == read(path)
            audit_raw_features(args.repo, name, read(path))
            assert evaluate(args.repo, name, read(path)) == read(OUT / f"{name}-results.json")
        else:
            write(OUT / f"{name}-results.json", evaluate(args.repo, name, read(path)))
        print(args.stage, name, flush=True)
