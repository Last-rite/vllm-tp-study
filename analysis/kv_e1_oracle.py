"""Train on article-isolated pairs, freeze decisions, then join with separately revealed outcomes."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from analysis.kv_router_eval import aligned_replica
from harness.kv_router import Request, overlap, route

ARMS = ("metadata", "pass_bit", "margin", "margin_l1", "margin_mse")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def public_view(ep):
    p = ep["target"]
    question = frozenset(p["tokens"][i] for i in p["question"])
    request = Request(ep["request"], ep["split"], 4, tuple(p["tokens"]),
                      frozenset(p["question"][-32:]), question)
    workers = []
    for name, donor in zip("AB", ep["donors"], strict=True):
        view = {"generation": f'{ep["request"]}-{name}', "source_token_ids": donor["tokens"],
                "spans": [{"target_start": p["start"], "source_start": donor["start"],
                           "length": ep["length"]}], "exact_prefix_len": 0, "wait_ms": 0}
        workers.append(aligned_replica(name, view, request))
    return request, tuple(workers)


def features(ep, prior, arm, tau, scales):
    request, workers = public_view(ep)
    matrices = []
    for w, replica in enumerate(workers):
        prime = ep["primes"][w]
        prev_q = frozenset(prime["tokens"][i] for i in prime["question"])
        u = 1 - overlap(prev_q, request.question)
        rows = []
        for i, match in enumerate(replica.matches):
            s, mse, l1 = prior[w, i]
            x = [match.run_length, i / max(1, match.run_length-1),
                 abs(match.target-match.source), match.preceding_jaccard]
            if arm != "metadata":
                x += [u, float(s <= tau) if arm == "pass_bit" else s/tau - 1]
            if arm in ("margin_l1", "margin_mse"):
                value = l1 if arm == "margin_l1" else mse
                r = np.log1p(value / scales[arm])
                x += [r, u*r]
            rows.append(x)
        matrices.append(np.array(rows, dtype=np.float64))
    return matrices


def positive_median(v):
    values = v[v > 0]
    if not len(values):
        raise ValueError("no positive training values for calibration")
    return max(float(np.median(values)), 1e-12)


def fit(train, prior, outcome):
    tau = positive_median(np.concatenate([o[:,:,0].ravel() for o in outcome]))
    scales = {arm: positive_median(np.concatenate([p[:,:,col].ravel() for p in prior]))
              for arm, col in (("margin_mse", 1), ("margin_l1", 2))}
    targets = np.concatenate([(o[:,:,0] <= tau).ravel() for o in outcome])
    weights = np.concatenate([np.full(o.shape[:2], 1/o.shape[1]).ravel() for o in outcome])
    models = {}
    for arm in ARMS:
        x = np.concatenate([m for ep, p in zip(train, prior, strict=True)
                            for m in features(ep, p, arm, tau, scales)])
        scaler = StandardScaler().fit(x, sample_weight=weights)
        model = LogisticRegression(C=1, max_iter=1000, tol=1e-8)
        model.fit(scaler.transform(x), targets, sample_weight=weights)
        w = model.coef_[0] / scaler.scale_
        models[arm] = {"weights": w.tolist(), "offset": float(model.intercept_[0] - w @ scaler.mean_)}
    return {"tau": tau, "scales": scales, "arms": models}


def predict(ep, prior, fitted):
    req, workers = public_view(ep)
    result = {"family": ep["family"], "request": ep["request"], "split": ep["split"],
              "length": len(req.tokens), "matched_per_worker": ep["length"], "arms": {}}
    for arm, model in fitted["arms"].items():
        arrays = features(ep, prior, arm, fitted["tau"], fitted["scales"])
        probs = [1/(1+np.exp(-np.clip(x @ model["weights"] + model["offset"], -700, 700))) for x in arrays]
        by_worker = dict(zip("AB", probs, strict=True))
        decision = route(req, workers, probability=lambda req, w, row: by_worker[w][row.offset_in_run],
                         service_ms=lambda rep, n, prefix, count, active: active)
        result["arms"][arm] = {"selected": decision.chosen.replica.worker,
                               "expected_rows": [e.active_rows for e in decision.estimates],
                               "p": [p.tolist() for p in probs]}
    return result


def freeze(path, episodes, out):
    train = [ep for ep in episodes if ep["split"] == "train"]
    if len({e["family"] for e in episodes}) != len(episodes):
        raise ValueError("one independent target per article required")
    prior, outcomes = [], []
    for ep in train:
        with np.load(out / (ep["request"] + ".prepare.npz")) as shard:
            prior.append(shard["prior"])
            outcomes.append(shard["outcome"])
    fitted = fit(train, prior, outcomes)
    predictions = []
    for ep in episodes:
        if ep["split"] == "train":
            continue
        if (out / (ep["request"] + ".reveal.npz")).exists():
            raise ValueError("held-out outcomes already revealed in this run")
        with np.load(out / (ep["request"] + ".prepare.npz")) as shard:
            predictions.append(predict(ep, shard["prior"], fitted))
    pred = out / "predictions.jsonl"
    pred.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in predictions))
    seal = {"episodes": digest(path), "predictions": digest(pred), "training_families": len(train),
            "fit": fitted, "policy_source": digest(Path(__file__))}
    (out / "freeze.json").write_text(json.dumps(seal, indent=2) + "\n")


def summarize(records, tau):
    details = []
    metrics = {arm: [] for arm in ARMS}
    for row, raw in records:
        passed = raw[:,:,0] <= tau
        actual = row["length"] - passed.sum(1)
        gap = abs(int(actual[0]-actual[1]))
        detail = {"family": row["family"], "request": row["request"], "active_A_B": actual.tolist(), "choice": {}}
        for arm, pred in row["arms"].items():
            selected = "AB".index(pred["selected"])
            detail["choice"][arm] = pred["selected"]
            metrics[arm].append([actual[selected] - min(actual),
                                 np.abs(pred["expected_rows"] - actual).mean(),
                                 np.square(np.array(pred["p"]) - passed).mean(),
                                 float(actual[selected] == min(actual)) if gap else float("nan")])
        details.append(detail)
    report = {"families": len(details), "paired": details, "policies": {}}
    gaps = [abs(d["active_A_B"][0]-d["active_A_B"][1]) for d in details]
    report.update(ties=gaps.count(0), mean_absolute_donor_gap=float(np.mean(gaps)))
    for arm in ARMS:
        vals = np.array(metrics[arm])
        gain = np.array(metrics["metadata"])[:,0] - vals[:,0]
        draws = np.random.default_rng(20261201).choice(gain, (10000,len(gain)), replace=True).mean(1)
        report["policies"][arm] = {"excess_rows": vals[:,0].mean(), "active_mae": vals[:,1].mean(),
                                   "row_brier_request_weighted": vals[:,2].mean(),
                                   "lower_repair_accuracy_excluding_ties": np.nanmean(vals[:,3]) if any(gaps) else None,
                                   "rows_saved_vs_metadata": gain.mean(),
                                   "paired_family_bootstrap_95": np.percentile(draws, [2.5,97.5]).tolist()}
    return report


def evaluate(path, episodes, out):
    seal = json.loads((out / "freeze.json").read_text())
    pred = out / "predictions.jsonl"
    if seal["episodes"] != digest(path) or seal["predictions"] != digest(pred):
        raise ValueError("changed inputs or predictions")
    records = {"validation": [], "test": []}
    rows = [json.loads(line) for line in pred.read_text().splitlines()]
    held = [ep for ep in episodes if ep["split"] != "train"]
    for ep,row in zip(held, rows, strict=True):
        if any(row[k] != ep[k] for k in ("request", "family", "split")):
            raise ValueError("prediction identity mismatch")
        with np.load(out / (ep["request"] + ".reveal.npz")) as shard:
            outcome = shard["outcome"]
        if outcome.shape != (2, ep["length"], 3) or not np.isfinite(outcome).all():
            raise ValueError("invalid paired score table")
        records[ep["split"]].append((row, outcome))
    return {s: summarize(r, seal["fit"]["tau"]) for s,r in records.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["freeze", "evaluate"])
    p.add_argument("episodes", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    episodes = [json.loads(line) for line in a.episodes.read_text().splitlines()]
    if a.stage == "freeze":
        freeze(a.episodes, episodes, a.out)
    else:
        print(json.dumps(evaluate(a.episodes, episodes, a.out), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
