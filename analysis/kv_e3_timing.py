#!/usr/bin/env python3
"""Analysis of the executor's paired H100 timing (E3/K4, kv/executor) joined with the routers' frozen choices.

Inputs
  E3 runs CSV (Last-rite, job 513187): 240 N42 test episodes, packed sparse executor, Qwen3-8B BF16, one H100,
      4 repeats in 2 groups, alternating A/B order, dense_packed baseline, same-donor reruns (A_null, B_null).
  Ian's frozen N42 choices: nano5_history_gate N42 results (metadata / history / selective) and
      verifier_margin N42 lock (gated/always x metadata, l1, margin, failed, margin_l1, margin_mse).
Questions
  1. Does time follow active rows? fixed overhead of the sparse path and ms per skipped row
  2. Is the A-vs-B time difference larger than timing noise (same-donor reruns)?
  3. Split-repeat oracle: choose the faster donor on one repeat group, evaluate on the other
  4. Measured ms saved by each frozen router (vs random, vs metadata), family-paired bootstrap
  5. Is any donor faster than plain dense execution?
Writes results/analysis/kv_e3_timing/{summary.json, per_episode.csv}.
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

RNG = np.random.default_rng(20261202)


def boot(fam, v, n=10000):
    df = pd.DataFrame({"f": fam, "v": v}).groupby("f")["v"].mean().to_numpy()
    draws = RNG.choice(df, (n, len(df)), replace=True).mean(1)
    return [float(df.mean()), float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--e3", required=True)
    ap.add_argument("--gate", required=True, help="nano5_history_gate N42-results.json")
    ap.add_argument("--margin", required=True, help="verifier_margin N42-lock.json")
    ap.add_argument("--out", default="results/analysis/kv_e3_timing")
    ap.add_argument("--first-repeat", type=int, default=1, help="drop repeats below this (warm-up)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    d0 = pd.read_csv(a.e3)
    # repeat 0 is a per-episode warm-up: >1.5x slower than the warm median in 64-99% of episodes
    # (new sequence lengths -> first-call kernel setup); exclude it from every timing statistic
    d = d0[d0["repeat"] >= a.first_repeat]
    piv = d.pivot_table(index=["request", "family"], columns="worker", values="sparse_ms", aggfunc="median")
    rows = d.groupby(["request", "worker"])["active_rows"].first().unstack()
    ftm = d.groupby(["request", "worker"])["first_token_matches_dense"].mean().unstack()
    E = piv.reset_index().merge(rows.add_prefix("rows_").reset_index(), on="request")
    S = {}
    # 1 time vs rows
    y = np.r_[E["A"] - E["dense_packed"], E["B"] - E["dense_packed"]]
    x = np.r_[E["rows_A"] - E["rows_dense_packed"], E["rows_B"] - E["rows_dense_packed"]]
    X = np.column_stack([np.ones_like(x), x])
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    S["sparse_vs_dense"] = {"fixed_overhead_ms": float(b[0]), "ms_per_active_row": float(b[1]),
                            "us_per_active_row": float(b[1] * 1e3),
                            "median_rows_skipped": float(np.median(-x)),
                            "median_extra_ms": float(np.median(y)),
                            "share_episodes_best_donor_faster_than_dense": float((np.minimum(E["A"], E["B"]) < E["dense_packed"]).mean()),
                            "median_dense_ms": float(E["dense_packed"].median())}
    dt, dr = (E["A"] - E["B"]).to_numpy(), (E["rows_A"] - E["rows_B"]).to_numpy()
    slope = float((dt * dr).sum() / (dr * dr).sum())
    S["A_vs_B"] = {"mean_abs_row_gap": float(np.abs(dr).mean()), "mean_abs_ms_gap": float(np.abs(dt).mean()),
                   "corr_dt_drows": float(np.corrcoef(dt, dr)[0, 1]), "slope_us_per_row_through_origin": slope * 1e3,
                   "null_mean_abs_ms_A": float(np.abs(E["A"] - E["A_null"]).mean()),
                   "null_mean_abs_ms_B": float(np.abs(E["B"] - E["B_null"]).mean())}
    # 3 split-repeat oracle: select the faster donor on one warm repeat, evaluate on the mean of the others
    rep = d.pivot_table(index=["request", "repeat"], columns="worker", values="sparse_ms", aggfunc="mean").reset_index()
    fam_of = dict(zip(E["request"], E["family"]))
    rowsA, rowsB = dict(zip(E["request"], E["rows_A"])), dict(zip(E["request"], E["rows_B"]))
    sav_or, sav_rows, reqs = [], [], []
    for req, sub in rep.groupby("request"):
        reps = sorted(sub["repeat"])
        vals, valr = [], []
        for sel in reps:
            s_ = sub[sub["repeat"] == sel].iloc[0]
            ev = sub[sub["repeat"] != sel][["A", "B"]].mean()
            pick = "A" if s_["A"] <= s_["B"] else "B"
            vals.append((ev["A"] + ev["B"]) / 2 - ev[pick])
            pickr = "A" if rowsA[req] <= rowsB[req] else "B"
            valr.append((ev["A"] + ev["B"]) / 2 - ev[pickr])
        sav_or.append(np.mean(vals))
        sav_rows.append(np.mean(valr))
        reqs.append(req)
    fams = [fam_of[r] for r in reqs]
    S["split_repeat_oracle_ms_saved_vs_random"] = boot(fams, np.array(sav_or))
    S["fewer_rows_rule_ms_saved_vs_random"] = boot(fams, np.array(sav_rows))
    r0 = d0[d0["repeat"] == 0].pivot_table(index="request", columns="worker", values="sparse_ms", aggfunc="mean")
    warm = piv.reset_index(level="family", drop=True)
    S["warmup_share_repeat0_over_1p5x_warm"] = {w: float((r0[w] > 1.5 * warm[w].reindex(r0.index)).mean())
                                                for w in ("dense_packed", "A", "B")}
    S["warm_within_episode_sd_ms"] = d.groupby(["request", "worker"])["sparse_ms"].std().groupby("worker").median().dropna().to_dict()
    # 4 frozen routers
    gate = pd.DataFrame(json.load(open(a.gate))["measured"])
    gate = gate[gate.split == "test"].set_index("request")
    vm = {c["request"]: c for c in json.load(open(a.margin))["choices"] if c["split"] == "test"}
    E2 = E.set_index("request")
    pol = {"metadata (gate study)": gate["metadata"], "history L1 always": gate["history"],
           "selective L1": gate["selective"]}
    for k in ("metadata", "l1", "margin", "failed"):
        pol[f"margin study, gated {k}"] = pd.Series({r: vm[r]["gated"][k] for r in vm})
    rnd = (E2["A"] + E2["B"]) / 2
    best = np.minimum(E2["A"], E2["B"])
    out = {}
    base = None
    for name, ch in pol.items():
        ch = ch.reindex(E2.index)
        t = np.where(ch == 0, E2["A"], E2["B"])
        if base is None:
            base = t
        out[name] = {"ms_saved_vs_random": boot(E2["family"], np.asarray(rnd - t)),
                     "ms_above_best": float((t - best).mean()),
                     "ms_saved_vs_metadata": boot(E2["family"], np.asarray(base - t)),
                     "rows_saved_vs_random_e3_tau": float(((E2["rows_A"] + E2["rows_B"]) / 2 - np.where(ch == 0, E2["rows_A"], E2["rows_B"])).mean())}
    S["routers_measured_ms"] = out
    S["first_token_matches_dense"] = {w: float(ftm[w].mean()) for w in ftm.columns}
    S["notes"] = ["routers chose at Ian's N42 tau 5.35e-4; E3 executed masks at tau 1.09e-3 (Ian's E1 freeze)",
                  "times are per-episode medians over warm repeats 1-3 of sparse_ms = probe + upper + head; repeat 0 dropped as warm-up"]
    E.to_csv(os.path.join(a.out, "per_episode.csv"), index=False)
    json.dump(S, open(os.path.join(a.out, "summary.json"), "w"), indent=2)
    print(json.dumps(S, indent=1))


if __name__ == "__main__":
    main()
