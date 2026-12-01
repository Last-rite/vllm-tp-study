#!/usr/bin/env python3
"""Audit of the scheduler fit: is "history does not help" a property of the data or of the fitting?

Datasets (both in Ian's E1 format, metadata features from Ian's own code `analysis.kv_e1_oracle.features`):
  E1   Ian's CPU pilot: 40 SQuAD-dev families (24 train / 16 held out), results/kv/e1_cpu/observations.parquet,
       episodes rebuilt with analysis/kv_e1_episodes.py from the pinned SQuAD release
  H100 second account N42: 1,120 episodes from 112 families (64 train / 48 held out, 10 episodes each),
       results/kv/h100_n42/full/{episodes.jsonl.gz, observations.parquet}

Checks
  A headroom          |cost_A - cost_B| (recomputed passage rows), ties
  B signal ceiling    correlation of the true cost difference with metadata / history differences, and the
                      partial correlation of history after removing what metadata explains (fitted on train)
  C Ian's fit         row-level L2 logistic, his five arms, refitted with his fit()/predict()
  D pairwise target   ridge / logistic directly on the A-vs-B cost difference (request-level features)
  E flexible model    gradient-boosted trees on request-level features
  F label noise       rows near the threshold, cost differences that flip when tau moves +-5%
  G threshold         C/D at pass levels 50 / 70 / 85 % (training rows)
  H mismatch/size     (H100) gain by target-prefix condition and by number of training families
Excess = recomputed rows above the better donor, mean over held-out requests; family-paired bootstrap 95% CI
of (metadata + history) - metadata.
"""
import argparse
import gzip
import json
import os
import sys
from collections import defaultdict

import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from analysis.kv_e1_oracle import features, fit, predict  # noqa: E402

RNG = np.random.default_rng(20261201)


def load(obs_path, eps_path):
    opener = gzip.open if eps_path.endswith(".gz") else open
    with opener(eps_path, "rt") as f:
        eps = [json.loads(line) for line in f]
    d = pq.read_table(obs_path, columns=["episode", "worker", "stage", "target", "s", "e", "mean_abs_drift"]).to_pandas()
    d = d.sort_values(["episode", "stage", "worker", "target"])
    arr = {}
    for (ep, st, w), g in d.groupby(["episode", "stage", "worker"], sort=False):
        arr[(ep, st, w)] = g[["s", "e", "mean_abs_drift"]].to_numpy(np.float64)
    out = []
    for ep in eps:
        rid = ep["request"]
        prior = np.stack([arr[(rid, "prime", "A")], arr[(rid, "prime", "B")]])
        outcome = np.stack([arr[(rid, "paired_target", "A")], arr[(rid, "paired_target", "B")]])
        assert prior.shape == outcome.shape == (2, ep["length"], 3)
        out.append(dict(ep=ep, prior=prior, outcome=outcome, train=ep["split"] == "train", family=ep["family"]))
    return out


def tau_for(data, level):
    s = np.concatenate([x["outcome"][:, :, 0].ravel() for x in data if x["train"]])
    if level == "median+":
        return float(np.median(s[s > 0]))
    return float(np.quantile(s, level))


def request_features(x, tau, scales):
    """Per donor: means of Ian's row features (metadata) and of the history signals."""
    F = features(x["ep"], x["prior"], "margin_mse", tau, scales)
    G = features(x["ep"], x["prior"], "margin_l1", tau, scales)
    out = []
    for w in range(2):
        f, g = F[w], G[w]
        prior = x["prior"][w]
        meta = [np.log(f[0, 0] + 1), f[:, 2].mean() / 100, f[:, 3].mean(), f[0, 4]]   # run, |shift|, prec. Jaccard, u
        hist = [float((prior[:, 0] <= tau).mean()), float(np.clip(prior[:, 0] / tau - 1, -1, 20).mean()),
                g[:, 6].mean(), f[:, 6].mean()]                                         # pass frac, margin, log L1, log MSE
        out.append((np.array(meta), np.array(hist)))
    return out


def costs(x, tau):
    return (x["outcome"][:, :, 0] > tau).sum(1).astype(float)          # recomputed passage rows per donor


def excess(choose_a, ca, cb):
    return np.where(choose_a, ca, cb) - np.minimum(ca, cb)


def boot_diff(fam, a, b, n=4000):
    fams = sorted(set(fam))
    idx = {f: np.flatnonzero(np.array(fam) == f) for f in fams}
    per = np.array([(a[idx[f]] - b[idx[f]]).mean() for f in fams])
    draws = RNG.choice(per, (n, len(per)), replace=True).mean(1)
    return float(per.mean()), [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))]


def corr(a, b):
    return float(np.corrcoef(a, b)[0, 1])


def audit(name, data, level, extra=True):
    tau = tau_for(data, level)
    pri = np.concatenate([x["prior"].reshape(-1, 3) for x in data if x["train"]])
    scales = {"margin_mse": float(np.median(pri[pri[:, 1] > 0, 1])), "margin_l1": float(np.median(pri[pri[:, 2] > 0, 2]))}
    tr = [x for x in data if x["train"]]
    te = [x for x in data if not x["train"]]
    R = {"dataset": name, "level": str(level), "tau": tau, "train": len(tr), "heldout": len(te),
         "heldout_families": len({x["family"] for x in te})}
    # request-level matrices
    def mats(rows):
        M, H, C, fam = [], [], [], []
        for x in rows:
            rf = request_features(x, tau, scales)
            M.append(np.stack([rf[0][0], rf[1][0]]))
            H.append(np.stack([rf[0][1], rf[1][1]]))
            C.append(costs(x, tau))
            fam.append(x["family"])
        return np.array(M), np.array(H), np.array(C), fam
    Mtr, Htr, Ctr, _ = mats(tr)
    Mte, Hte, Cte, fam = mats(te)
    dC = Cte[:, 0] - Cte[:, 1]
    # A headroom
    R["A_mean_abs_gap_rows"] = float(np.abs(dC).mean())
    R["A_ties"] = float((dC == 0).mean())
    R["A_mean_rows_per_passage"] = float(np.mean([x["ep"]["length"] for x in te]))
    # B signal ceiling
    dM, dH = Mte[:, 0] - Mte[:, 1], Hte[:, 0] - Hte[:, 1]
    R["B_corr_cost_diff"] = {"prec_jaccard": corr(dM[:, 2], dC), "shift": corr(dM[:, 1], dC),
                             "hist_pass_frac": corr(dH[:, 0], dC), "hist_margin": corr(dH[:, 1], dC),
                             "hist_logL1": corr(dH[:, 2], dC), "hist_logMSE": corr(dH[:, 3], dC)}
    dMtr, dHtr, dCtr = Mtr[:, 0] - Mtr[:, 1], Htr[:, 0] - Htr[:, 1], Ctr[:, 0] - Ctr[:, 1]
    X = np.column_stack([np.ones(len(dMtr)), dMtr])
    w = np.linalg.lstsq(X, dCtr, rcond=None)[0]
    res_te = dC - np.column_stack([np.ones(len(dM)), dM]) @ w
    R["B_partial_corr_history_after_metadata"] = {k: corr(dH[:, i], res_te) for i, k in
                                                  enumerate(["pass_frac", "margin", "logL1", "logMSE"])}
    R["B_metadata_R2_on_heldout"] = float(1 - res_te.var() / dC.var()) if dC.var() > 0 else None
    # C Ian's row-level fit (his rule fixes tau at the median positive training score, so only at that level)
    if level == "median+":
        fitted = fit([x["ep"] for x in tr], [x["prior"] for x in tr], [x["outcome"] for x in tr])
        assert abs(fitted["tau"] - tau) < 1e-12
        exC = defaultdict(list)
        for x, c in zip(te, Cte):
            pr = predict(x["ep"], x["prior"], fitted)
            for arm, v in pr["arms"].items():
                exC[arm].append(excess(v["selected"] == "A", c[0], c[1]))
        R["C_ian_rowlevel_excess"] = {a: float(np.mean(v)) for a, v in exC.items()}
        R["C_margin_mse_minus_metadata"] = boot_diff(fam, np.array(exC["metadata"]), np.array(exC["margin_mse"]))
    # D pairwise objective
    def ridge(Xa, y, lam=1.0):
        mu, sd = Xa.mean(0), Xa.std(0) + 1e-9
        Z = np.column_stack([np.ones(len(Xa)), (Xa - mu) / sd])
        b = np.linalg.solve(Z.T @ Z + lam * np.eye(Z.shape[1]), Z.T @ y)
        return lambda Q: np.column_stack([np.ones(len(Q)), (Q - mu) / sd]) @ b
    exD = {}
    for nm, (A, B) in {"metadata": (dMtr, dM), "metadata+history": (np.column_stack([dMtr, dHtr]),
                                                                    np.column_stack([dM, dH]))}.items():
        pred = ridge(A, dCtr)(B)
        exD[nm] = excess(pred < 0, Cte[:, 0], Cte[:, 1])
    R["D_pairwise_excess"] = {k: float(v.mean()) for k, v in exD.items()}
    R["D_history_gain"] = boot_diff(fam, exD["metadata"], exD["metadata+history"])
    # E flexible model (per-donor cost)
    if extra:
        from sklearn.ensemble import HistGradientBoostingRegressor
        exE = {}
        for nm, use_h in (("metadata", False), ("metadata+history", True)):
            def stackX(M, H):
                return np.concatenate([np.column_stack([M[:, w], H[:, w]]) if use_h else M[:, w] for w in range(2)])
            Xtr = stackX(Mtr, Htr)
            ytr = np.concatenate([Ctr[:, 0], Ctr[:, 1]])
            mdl = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, max_leaf_nodes=15,
                                                min_samples_leaf=max(5, len(ytr) // 40), random_state=0)
            mdl.fit(Xtr, ytr)
            n = len(Mte)
            p = mdl.predict(stackX(Mte, Hte))
            exE[nm] = excess(p[:n] <= p[n:], Cte[:, 0], Cte[:, 1])
        R["E_boosted_excess"] = {k: float(v.mean()) for k, v in exE.items()}
        R["E_history_gain"] = boot_diff(fam, exE["metadata"], exE["metadata+history"])
    # F label noise
    s_te = np.concatenate([x["outcome"][:, :, 0].ravel() for x in te])
    R["F_rows_within_5pct_of_tau"] = float((np.abs(s_te / tau - 1) < 0.05).mean())
    lo = np.array([costs(x, tau * 0.95) for x in te])
    hi = np.array([costs(x, tau * 1.05) for x in te])
    sgn = lambda a: np.sign(a[:, 0] - a[:, 1])  # noqa: E731
    R["F_better_donor_flips_with_tau_pm5pct"] = float((sgn(lo) != sgn(hi)).mean())
    R["random_excess"] = float((np.abs(dC) / 2).mean())
    return R, (te, Mte, Hte, Cte, fam, dMtr, dHtr, dCtr, dM, dH, tr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/analysis/kv_fit_audit")
    ap.add_argument("--sets", default="e1,n42", help="comma list of: e1, n42, swe")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    known = {"e1": ("E1 (Ian, CPU)", "results/kv/e1_cpu/observations.parquet", "data_ext/e1_assets/episodes.jsonl"),
             "n42": ("H100 (N42)", "results/kv/h100_n42/full/observations.parquet", "results/kv/h100_n42/full/episodes.jsonl.gz"),
             "swe": ("SWE-agent (H100, N44)", "results/kv/swe_h100/observations.parquet", "results/kv/swe_h100/episodes.jsonl.gz")}
    sets = {known[k][0]: known[k][1:] for k in a.sets.split(",")}
    allR = []
    for name, (o, e) in sets.items():
        data = load(o, e)
        for level in ("median+", 0.7, 0.85):
            R, aux = audit(name, data, level, extra=True)
            allR.append(R)
            if name.startswith("H100") and level == "median+":
                te, Mte, Hte, Cte, fam, dMtr, dHtr, dCtr, dM, dH, tr = aux
                # H1 mismatch: history gain by target-prefix condition (pairwise ridge)
                cond = np.array([x["ep"]["target_shares_last_paragraphs"] if not x["ep"]["identical_donors"] else -1
                                 for x in te])
                def ridge_pred(A, y, B):
                    mu, sd = A.mean(0), A.std(0) + 1e-9
                    Z = np.column_stack([np.ones(len(A)), (A - mu) / sd])
                    b = np.linalg.solve(Z.T @ Z + np.eye(Z.shape[1]), Z.T @ y)
                    return np.column_stack([np.ones(len(B)), (B - mu) / sd]) @ b
                pm = ridge_pred(dMtr, dCtr, dM)
                ph = ridge_pred(np.column_stack([dMtr, dHtr]), dCtr, np.column_stack([dM, dH]))
                em, eh = excess(pm < 0, Cte[:, 0], Cte[:, 1]), excess(ph < 0, Cte[:, 0], Cte[:, 1])
                R["H_by_condition"] = {str(c): {"n": int((cond == c).sum()), "gap": float(np.abs(Cte[cond == c, 0] - Cte[cond == c, 1]).mean()),
                                                "metadata": float(em[cond == c].mean()), "metadata+history": float(eh[cond == c].mean())}
                                       for c in (-1, 0, 1, 2)}
                # H2 learning curve (pairwise ridge), families sampled from training
                trfam = np.array([x["family"] for x in tr])
                fams = sorted(set(trfam))
                curve = {}
                for nf in (4, 8, 16, 32, 64):
                    gm, gh = [], []
                    for rep in range(10 if nf < len(fams) else 1):
                        chosen = set(RNG.choice(fams, nf, replace=False))
                        m = np.array([f in chosen for f in trfam])
                        pm = ridge_pred(dMtr[m], dCtr[m], dM)
                        ph = ridge_pred(np.column_stack([dMtr, dHtr])[m], dCtr[m], np.column_stack([dM, dH]))
                        gm.append(excess(pm < 0, Cte[:, 0], Cte[:, 1]).mean())
                        gh.append(excess(ph < 0, Cte[:, 0], Cte[:, 1]).mean())
                    curve[nf] = {"metadata": float(np.mean(gm)), "metadata+history": float(np.mean(gh))}
                R["H_learning_curve"] = curve
    json.dump(allR, open(os.path.join(a.out, "audit.json" if a.sets == "e1,n42" else f"audit_{a.sets.replace(',', '_')}.json"), "w"), indent=2)
    for R in allR:
        print(f"\n=== {R['dataset']}  level {R['level']}  tau {R['tau']:.3g}  train {R['train']} heldout {R['heldout']} ({R['heldout_families']} fam)")
        print(f" A gap {R['A_mean_abs_gap_rows']:.2f} rows of {R['A_mean_rows_per_passage']:.0f}, ties {R['A_ties']:.2f}, random excess {R['random_excess']:.2f}")
        print(" B corr with true diff:", {k: round(v, 2) for k, v in R["B_corr_cost_diff"].items()})
        print("   partial corr history|metadata:", {k: round(v, 2) for k, v in R["B_partial_corr_history_after_metadata"].items()},
              " metadata R2", round(R["B_metadata_R2_on_heldout"], 2))
        if "C_ian_rowlevel_excess" in R:
            print(" C Ian row-level:", {k: round(v, 2) for k, v in R["C_ian_rowlevel_excess"].items()}, " mse-meta", R["C_margin_mse_minus_metadata"])
        print(" D pairwise:", {k: round(v, 2) for k, v in R["D_pairwise_excess"].items()}, " gain", R["D_history_gain"])
        print(" E boosted:", {k: round(v, 2) for k, v in R["E_boosted_excess"].items()}, " gain", R["E_history_gain"])
        print(f" F rows within 5% of tau {R['F_rows_within_5pct_of_tau']:.3f}; better donor flips with tau+-5% {R['F_better_donor_flips_with_tau_pm5pct']:.2f}")
        if "H_by_condition" in R:
            print(" H by condition:", R["H_by_condition"])
            print(" H learning curve:", R["H_learning_curve"])


if __name__ == "__main__":
    main()
