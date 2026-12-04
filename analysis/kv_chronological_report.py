"""Replay saved Nano5 decisions and summarize paired active-row savings on CPU."""
import argparse
import gzip
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

from analysis.kv_chronological_history import OUT, WORK, digest
from analysis.kv_context_overlap import write
from analysis.kv_history_report import paired
from analysis.kv_nano5_history_gate import context_features

FIT = Path("results/kv/verifier_margin/N44-lock.json")
POLICIES = ("metadata", "latest", "averaged", "reliable")


def read(path):
    return json.loads(path.read_text())


def dispatch_metadata():
    """Rebuild public dispatch inputs using the prior study's context extractor."""
    manifest = read(OUT / "pilot-manifest.json")
    raw = WORK / "pilot-inputs.json.gz"
    assert digest(raw) == manifest["inputs"]
    with gzip.open(raw, "rt") as stream:
        episodes = json.load(stream)["episodes"]
    rows = []
    for episode in episodes:
        views = episode["views"]
        features = [context_features(views["Z"], views[w]) + context_features(views["Z"], views[w + "2"])
                    for w in ("A", "B")]
        delta = (np.array(features[0]) - features[1]).tolist()
        rows.append(dict(task=episode["task"], length=episode["length"], delta=delta))
    return rows


def verify_rows(folder, dispatch, choices, outcomes):
    manifest = read(OUT / "pilot-manifest.json")
    assert digest(FIT) == manifest["source_fit"]
    lock = read(FIT)
    tau, cut = lock["tau"], lock["cut"]
    fits = lock["fits"]
    with np.load(folder / "historical-scores.npz") as priors, np.load(folder / "target-scores.npz") as targets:
        assert len(priors.files) == len(dispatch) * 4 and len(targets.files) == len(dispatch) * 2
        for i, (meta, row, outcome) in enumerate(zip(dispatch, choices, outcomes, strict=True)):
            assert meta["task"] == row["task"] == outcome["task"]
            x = np.array(meta["delta"])
            gap = x @ fits["metadata"]
            pick = int(gap > 0)
            close = abs(gap) <= cut
            diffs = []
            for t in (1, 2):
                rates = []
                for w in ("A", "B"):
                    key = f"{w}{t}"
                    scores = priors[f"{i}_{key}"]
                    assert scores.shape == (meta["length"],) and np.isfinite(scores).all()
                    rates.append((scores > tau).mean())
                    assert rates[-1] == row["fractions"][key]
                diffs.append(rates[0] - rates[1])
            agree = diffs[0] * diffs[1] > 0
            latest = int(np.r_[x, diffs[1]] @ fits["failed"] > 0) if close else pick
            averaged = int(np.r_[x, np.mean(diffs)] @ fits["failed"] > 0) if close else pick
            assert (row["close"], row["agreement"]) == (close, agree)
            assert tuple(row[k] for k in POLICIES) == (pick, latest, averaged, averaged if agree else pick)
            for j, w in enumerate(("A", "B")):
                scores = targets[f"{i}_{w}"]
                assert scores.shape == (meta["length"],) and np.isfinite(scores).all()
                assert outcome["cost"][j] == (scores > tau).sum()


def summarize(folder, audit_inputs=False):
    controls = read(folder / "controls.json")
    pairs = controls["pairs"]
    agreement = 1 - sum(p["changed"] for p in pairs) / sum(p["length"] for p in pairs)
    assert controls["passed"] and agreement == controls["agreement"] and agreement >= .99
    assert len(pairs) == 16 and all(p["count_error"] <= max(1, math.ceil(.01 * p["length"])) for p in pairs)
    choices = read(folder / "choices.json")
    outcomes = read(folder / "outcomes.json")
    dispatch = read(folder / "dispatch-metadata.json")
    if audit_inputs:
        assert dispatch == dispatch_metadata()
    tasks = read(OUT / "pilot-manifest.json")["tasks"]
    assert len(set(tasks)) == len(tasks) == 40
    for records in (dispatch, choices, outcomes):
        assert [r["task"] for r in records] == tasks
    verify_rows(folder, dispatch, choices, outcomes)
    measures = []
    totals = Counter()
    headroom = Counter()
    counts = Counter(tasks=len(tasks))
    for row, outcome in zip(choices, outcomes, strict=True):
        costs = outcome["cost"]
        cost = {arm: costs[row[arm]] for arm in POLICIES}
        totals.update(cost)
        oracle = min(costs)
        expected_random = sum(costs) / 2
        totals.update(oracle=oracle, random=expected_random)
        available = cost["metadata"] - oracle
        headroom["close" if row["close"] else "outside"] += available
        counts["close"] += row["close"]
        counts["agree"] += row["agreement"]
        counts["close_and_agree"] += row["close"] and row["agreement"]
        for arm in ("latest", "averaged", "reliable"):
            counts[arm + "_switches"] += row[arm] != row["metadata"]
        counts["reliable_vs_latest_changes"] += row["reliable"] != row["latest"]
        counts["reliable_vs_averaged_changes"] += row["reliable"] != row["averaged"]
        measures.append(dict(reliable_vs_latest=cost["latest"] - cost["reliable"],
                             reliable_vs_meta=cost["metadata"] - cost["reliable"],
                             averaged_vs_meta=cost["metadata"] - cost["averaged"],
                             latest_vs_meta=cost["metadata"] - cost["latest"],
                             reliable_vs_random=expected_random - cost["reliable"],
                             available=available, worker_gap=abs(costs[0] - costs[1])))
    estimates, signs = {}, {}
    for comparison in measures[0]:
        values = np.array([m[comparison] for m in measures])
        estimates[comparison] = paired(values)
        signs[comparison] = dict(better=int((values > 0).sum()), tie=int((values == 0).sum()),
                                 worse=int((values < 0).sum()))
    return dict(counts=dict(counts), estimates=estimates, signs=signs, total_rows=dict(totals),
                metadata_excess_rows_by_gate=dict(headroom))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-inputs", action="store_true", help="also verify features against frozen token inputs")
    args = parser.parse_args()
    result = summarize(OUT / "measured", args.audit_inputs)
    write(OUT / "pilot-results.json", result)
    print(result["counts"]["tasks"], "tasks verified.", "Total active rows:", result["total_rows"])
