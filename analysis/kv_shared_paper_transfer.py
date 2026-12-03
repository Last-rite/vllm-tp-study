"""Paper-blocked retrospective check of in-domain metadata versus carrying the last count."""

from collections import defaultdict
import numpy as np
from analysis.kv_cache_residency import digest, read
from analysis.kv_joint_finish import FIT_MS, choose
from analysis.kv_joint_finish_breakpoints import cost_difference
from analysis.kv_overnight_screen import atomic_json, fingerprint, private_rows
from analysis.kv_shared_paper_hardware import bootstrap
from analysis.kv_shared_paper_sample import OUT, STAGES, LOCK, VIEWS
from analysis.kv_trust_inputs import similarity
from analysis.kv_trust_screen import read_measurements


def main():
    stage, seal, _ = STAGES["current"]
    counts = read_measurements(seal, stage)
    rows = read(LOCK)["rows"]
    data = []
    for r in rows:
        v = private_rows(VIEWS / (r["tag"] + ".json.gz"))["views"]
        for w, d in enumerate(r["ds"]):
            if d is None:
                continue
            o, h, z = (v[k] for k in (d["origin"], d["last"], r["target"]))
            n = counts[fingerprint(d["origin"], r["target"])]
            data.append(
                dict(
                    tag=r["tag"],
                    worker=w,
                    count=n,
                    carry=r["estimates"][w]["past"],
                    x=[
                        o["start"],
                        h["start"],
                        z["start"],
                        abs(o["start"] - z["start"]),
                        abs(h["start"] - z["start"]),
                        similarity(o, z),
                        similarity(h, z),
                        similarity(o, h),
                    ],
                )
            )
    docs = sorted(
        (r["tag"] for r in rows),
        key=lambda t: fingerprint("shared-paper-sixfold-v1", t),
    )
    fold = {p: i % 6 for i, p in enumerate(docs)}
    assert len(fold) == 96
    for i in range(6):
        train = [r for r in data if fold[r["tag"]] != i]
        test = [r for r in data if fold[r["tag"]] == i]
        assert not {r["tag"] for r in train} & {r["tag"] for r in test}
        # Weight each paper equally during estimation even if both donors qualify.
        freq = defaultdict(int)
        for r in train:
            freq[r["tag"]] += 1
        wt = np.array([1 / freq[r["tag"]] for r in train])
        x = np.array([r["x"] for r in train])
        y = np.array([r["count"] for r in train])
        mu = np.average(x, axis=0, weights=wt)
        sd = np.sqrt(np.average((x - mu) ** 2, axis=0, weights=wt))
        sd[sd < 1e-9] = 1
        z = (x - mu) / sd
        intercept = np.average(y, weights=wt)
        co = np.linalg.solve(
            z.T @ (wt[:, None] * z) + 4 * np.eye(z.shape[1]),
            z.T @ (wt * (y - intercept)),
        )
        for r in test:
            r["constant"] = float(intercept)
            r["metadata_ridge"] = float(
                np.clip(intercept + ((r["x"] - mu) / sd) @ co, 0, 3840)
            )
    names = ("metadata_ridge", "constant", "carry")
    errors = {
        k: [
            np.mean([abs(d[k] - d["count"]) for d in data if d["tag"] == p])
            for p in docs
        ]
        for k in names
    }
    fit = read(FIT_MS)
    rawstage, _, _ = STAGES["timing"]
    bank = {r["id"]: r for r in read(OUT / (rawstage + "-raw.json"))["rows"]}
    rows_timed = {r["paper"] for r in read(OUT / "replay-results.json")["physical"]}
    action_counts = defaultdict(int)
    priced = []
    verifier_drift = []
    receiver_error = {k: [] for k in names}
    windows = []
    for r in rows:
        obs = [
            next((v for v in data if v["tag"] == r["tag"] and v["worker"] == w), None)
            for w in range(2)
        ]
        forecasts = {
            k: [
                None if v is None else fit["offset"] + fit["slope"] * v[k] / 4096
                for v in obs
            ]
            for k in names
        }
        acts = {k: choose(r["gap"], g, r["ordinal"] % 2) for k, g in forecasts.items()}

        def boundary(g):
            return max(0.0, g[1] or 0.0) - max(0.0, g[0] or 0.0)

        bounds = {k: boundary(g) for k, g in forecasts.items()}
        same_modes = all(
            all((g is None or g > 0) for g in vals) for vals in forecasts.values()
        )
        assert same_modes
        a, b = sorted([bounds["carry"], bounds["metadata_ridge"]])
        windows.append(
            dict(
                paper=r["tag"],
                dual=all(r["ds"]),
                bounds=bounds,
                width=b - a,
                gap=r["gap"],
                inside=a < r["gap"] < b,
            )
        )
        assert acts["carry"] == r["choices"]["carry"]
        action_counts["carry_vs_ridge"] += acts["carry"] != acts["metadata_ridge"]
        if r["tag"] in rows_timed:
            gs = []
            paper_errors = {k: [] for k in names}
            for w, d in enumerate(r["ds"]):
                if d is None:
                    gs.append(None)
                    continue
                device = bank[fingerprint(d["origin"], r["target"])]
                receiver_count = device["n"] - device["failed"]["anchor"]
                verifier_drift.append(receiver_count - obs[w]["count"])
                for name in names:
                    paper_errors[name].append(abs(obs[w][name] - receiver_count))
                v = device["timing"]
                gs.append(np.subtract(v["dense"], v["anchor"]))
            for name in names:
                receiver_error[name].append(np.mean(paper_errors[name]))
            d = float(
                np.median(
                    cost_difference(acts["metadata_ridge"], acts["carry"], r["gap"], gs)
                )
            )
            priced.append(
                dict(
                    paper=r["tag"],
                    ridge=acts["metadata_ridge"],
                    carry=acts["carry"],
                    saving_ms=d,
                    measured_boundary=boundary(
                        [None if g is None else float(np.median(g)) for g in gs]
                    ),
                )
            )
    atomic_json(
        OUT / "development-domain-check.json",
        dict(
            choices=digest(LOCK),
            current_counts=digest(OUT / (stage + "-raw.json")),
            observations=len(data),
            papers=len(docs),
            folds=fold,
            count_mae={k: bootstrap(v) for k, v in errors.items()},
            carry_minus_ridge_mae=bootstrap(
                np.subtract(errors["carry"], errors["metadata_ridge"])
            ),
            changes=action_counts,
            physical=priced,
            receiver_count_minus_probe=verifier_drift,
            receiver_count_mae_on_timed_papers={
                k: bootstrap(v) for k, v in receiver_error.items()
            },
            disagreement_windows=windows,
            carry_over_ridge_ms=bootstrap([r["saving_ms"] for r in priced]),
        ),
    )


if __name__ == "__main__":
    main()
