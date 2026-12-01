#!/usr/bin/env python3
"""Teammate's routing plan, router side: learn which cached copy (donor A or B) will need less repair.

Inputs: SQuAD donor episodes (harness/kvroute_episodes.py build) and the row-level layer-5 labels
(harness/kvroute_episodes.py probe). Pairs: 0 = X vs A, 1 = Y vs B (history), 2 = Z vs A, 3 = Z vs B (target).

Threshold tau: global quantile of the gate score on TRAINING rows (pass levels 0.95/0.85/0.70/0.50);
main level 0.85. A row passes (is reused) if s <= tau. Writes the taus for the quality job.

Per target row i of Z with donor g, features available at dispatch (as in the plan):
  metadata : log run length, offset i/L, |position shift|, overlap of the 32 tokens before P (Z vs donor),
             question change u = 1 - Jaccard(words(q_Z), words(q_history))
  +margin  : previous margin m = log(s_hist_i / tau), u*m
  +L1      : + r1 = log(1 + l1_hist_i / l1_0), u*r1
  +MSE     : + r2 = log(1 + mse_hist_i / mse_0), u*r2      (l1_0, mse_0: training medians)
One pooled L2-regularized logistic regression per variant; each (episode, donor) weighted equally.
Evaluation on held-out articles (SQuAD dev): row log loss / Brier, repair-count MAE per (episode, donor),
routing: choice of the donor with more predicted reused rows -> accuracy, excess rows and modeled ms
(22.9 us x 31/36 per row, H100 TP=1 prefill fit) against the oracle; baselines random and
"more similar prefix"; probe-first (exact) has zero regret by construction. Learning curve over the
number of training articles.
"""
import argparse
import json
import os
import re

import numpy as np

LEVELS = [0.95, 0.85, 0.70, 0.50]
MS_PER_ROW = 0.0229 * 31 / 36


def words(s):
    return set(re.findall(r"[a-z0-9]+", s.lower()))


def jac(a, b):
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if (a or b) else 0.0


def fit_logreg(X, y, w, lam=1e-3, iters=60):
    """Weighted L2 logistic regression by Newton's method. X includes a bias column."""
    beta = np.zeros(X.shape[1])
    for _ in range(iters):
        z = X @ beta
        p = 1 / (1 + np.exp(-np.clip(z, -30, 30)))
        g = X.T @ (w * (p - y)) + lam * np.r_[0, beta[1:]]
        Hd = w * p * (1 - p)
        H = (X * Hd[:, None]).T @ X + lam * np.diag(np.r_[0, np.ones(len(beta) - 1)])
        step = np.linalg.solve(H, g)
        beta -= step
        if np.max(np.abs(step)) < 1e-8:
            break
    return beta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", default="data_ext/kvroute_squad_episodes.json")
    ap.add_argument("--labels", default="results/raw/kvroute_h100_qwen3-8b.npz")
    ap.add_argument("--outdir", default="results/analysis/kvroute")
    ap.add_argument("--tau-out", default="data_ext/kvroute_tau.json")
    ap.add_argument("--level", type=float, default=0.85)
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    E = json.load(open(a.episodes))["episodes"]
    Z = np.load(a.labels)
    ep, pair, row = Z["episode"], Z["pair"], Z["row"].astype(int)
    s, l1, mse = Z["s"].astype(float), Z["l1"].astype(float), Z["mse"].astype(float)
    n_ep = int(ep.max()) + 1
    split = np.array([E[i]["split"] for i in range(n_ep)])
    tr_rows = split[ep] == "train"
    taus = [float(np.quantile(s[tr_rows], q)) for q in LEVELS]
    tau = taus[LEVELS.index(a.level)]
    json.dump(dict(pass_levels=LEVELS, taus=taus, source=a.labels, note="quantiles of the gate score on "
                   "SQuAD train-article rows; used as the router's thresholds"), open(a.tau_out, "w"), indent=2)
    l1_0, mse_0 = float(np.median(l1[tr_rows])), float(np.median(mse[tr_rows]))
    # index rows: dict (episode, pair) -> slice
    order = np.lexsort((row, pair, ep))
    ep, pair, row, s, l1, mse = ep[order], pair[order], row[order], s[order], l1[order], mse[order]
    key = ep.astype(np.int64) * 4 + pair
    starts = np.r_[0, np.flatnonzero(np.diff(key)) + 1]
    ends = np.r_[starts[1:], len(key)]
    sl = {int(key[st]): (st, en) for st, en in zip(starts, ends)}

    feats, ys, ws, grp = [], [], [], []      # one block per (episode, donor)
    meta = []
    for e in range(n_ep):
        ex = E[e]
        L = ex["plen"]
        for d, (hp, tp, hq) in {"A": (0, 2, "X"), "B": (1, 3, "Y")}.items():
            kh, kt = e * 4 + hp, e * 4 + tp
            if kh not in sl or kt not in sl:
                continue
            h0, h1 = sl[kh]
            t0, t1 = sl[kt]
            assert h1 - h0 == L and t1 - t0 == L
            i = np.arange(L)
            pz, pdn = ex["Z"]["pstart"], ex[d]["pstart"]
            ovl = jac(ex["Z"]["ids"][max(0, pz - 32):pz], ex[d]["ids"][max(0, pdn - 32):pdn])
            u = 1 - jac(words(ex["questions"]["Z"]), words(ex["questions"][hq]))
            m_prev = np.log(np.clip(s[h0:h1], 1e-12, None) / tau)
            r1 = np.log1p(l1[h0:h1] / l1_0)
            r2 = np.log1p(mse[h0:h1] / mse_0)
            F = np.column_stack([np.full(L, np.log(L)), i / L, np.full(L, abs(pz - pdn) / 1000), np.full(L, ovl),
                                 np.full(L, u), m_prev, u * m_prev, r1, u * r1, r2, u * r2])
            y = (s[t0:t1] <= tau).astype(float)
            feats.append(F)
            ys.append(y)
            ws.append(np.full(L, 1.0 / L))
            grp.append((e, d))
            meta.append(dict(episode=e, donor=d, split=ex["split"], family=ex["family"], L=L, ident=ex["ident"],
                             zshare=ex["zshare"], zside=ex["zside"], overlap=ovl, reused=float(y.sum())))
    VARIANTS = {"metadata": [0, 1, 2, 3, 4], "margin": [0, 1, 2, 3, 4, 5, 6],
                "margin+L1": [0, 1, 2, 3, 4, 5, 6, 7, 8], "margin+MSE": [0, 1, 2, 3, 4, 5, 6, 9, 10]}
    blocks = list(range(len(grp)))
    is_tr = np.array([meta[b]["split"] == "train" for b in blocks])
    fam = np.array([meta[b]["family"] for b in blocks])

    def stack(bs, cols):
        X = np.concatenate([feats[b][:, cols] for b in bs])
        return X, np.concatenate([ys[b] for b in bs]), np.concatenate([ws[b] for b in bs])

    def train_predict(train_bs, cols):
        X, y, w = stack(train_bs, cols)
        mu, sd = X.mean(0), X.std(0) + 1e-9
        beta = fit_logreg(np.column_stack([np.ones(len(X)), (X - mu) / sd]), y, w)
        def pred(b):
            Xb = (feats[b][:, cols] - mu) / sd
            return 1 / (1 + np.exp(-np.clip(np.column_stack([np.ones(len(Xb)), Xb]) @ beta, -30, 30)))
        return pred, beta

    test_eps = sorted({meta[b]["episode"] for b in blocks if not is_tr[b]})
    bidx = {(meta[b]["episode"], meta[b]["donor"]): b for b in blocks}
    pairs_test = [(bidx[(e, "A")], bidx[(e, "B")]) for e in test_eps if (e, "A") in bidx and (e, "B") in bidx]

    def evaluate(pred):
        ll, br, n, mae = 0.0, 0.0, 0, []
        P = {}
        for b in {x for pr in pairs_test for x in pr}:
            p = pred(b)
            y = ys[b]
            ll += -np.sum(y * np.log(p + 1e-12) + (1 - y) * np.log(1 - p + 1e-12))
            br += np.sum((p - y) ** 2)
            n += len(y)
            P[b] = p.sum()
            mae.append(abs(p.sum() - y.sum()))
        acc, exc, decisive = [], [], []
        for ba, bb in pairs_test:
            ra, rb = ys[ba].sum(), ys[bb].sum()
            pick_a = P[ba] >= P[bb]
            got = ra if pick_a else rb
            exc.append(max(ra, rb) - got)
            if ra != rb:
                acc.append((ra > rb) == pick_a)
        return dict(logloss=ll / n, brier=br / n, count_mae=float(np.mean(mae)),
                    choice_acc=float(np.mean(acc)), excess_rows=float(np.mean(exc)),
                    excess_ms=float(np.mean(exc)) * MS_PER_ROW)

    results = []
    train_bs = [b for b in blocks if is_tr[b]]
    for name, cols in VARIANTS.items():
        pred, beta = train_predict(train_bs, cols)
        r = evaluate(pred)
        r.update(variant=name, n_train_families=len(set(fam[is_tr])), coef=[round(float(c), 4) for c in beta])
        results.append(r)
    # baselines
    diffs, sim_exc, rnd_exc, sim_acc = [], [], [], []
    for ba, bb in pairs_test:
        ra, rb = ys[ba].sum(), ys[bb].sum()
        diffs.append(abs(ra - rb))
        rnd_exc.append(abs(ra - rb) / 2)
        pick_a = meta[ba]["overlap"] >= meta[bb]["overlap"]
        sim_exc.append(max(ra, rb) - (ra if pick_a else rb))
        if ra != rb:
            sim_acc.append((ra > rb) == pick_a)
    results.append(dict(variant="random (expected)", excess_rows=float(np.mean(rnd_exc)),
                        excess_ms=float(np.mean(rnd_exc)) * MS_PER_ROW, choice_acc=0.5))
    results.append(dict(variant="more similar prefix", excess_rows=float(np.mean(sim_exc)),
                        excess_ms=float(np.mean(sim_exc)) * MS_PER_ROW, choice_acc=float(np.mean(sim_acc))))
    results.append(dict(variant="probe first (exact)", excess_rows=0.0, excess_ms=0.0, choice_acc=1.0))
    # learning curve
    rng = np.random.default_rng(0)
    tr_fams = sorted(set(fam[is_tr]))
    curve = []
    for nf in (4, 8, 16, 32, len(tr_fams)):
        for rep in range(5 if nf < len(tr_fams) else 1):
            chosen = set(rng.choice(tr_fams, nf, replace=False))
            bs = [b for b in train_bs if fam[b] in chosen]
            for name in ("metadata", "margin+MSE"):
                pred, _ = train_predict(bs, VARIANTS[name])
                r = evaluate(pred)
                curve.append(dict(n_families=nf, rep=rep, variant=name, **{k: r[k] for k in
                                                                         ("logloss", "count_mae", "choice_acc", "excess_rows", "excess_ms")}))
    # opportunity / descriptive
    test_meta = [meta[b] for b in blocks if not is_tr[b]]
    d = np.array(diffs)
    ident = [abs(ys[ba].sum() - ys[bb].sum()) for ba, bb in pairs_test if meta[ba]["ident"]]
    nonid = [abs(ys[ba].sum() - ys[bb].sum()) for ba, bb in pairs_test if not meta[ba]["ident"]]
    share_effect = {}
    for j in (0, 1, 2):
        vals = [(m["reused"] / m["L"]) for m in test_meta if m["zshare"] == j and m["donor"] == m["zside"] and not m["ident"]]
        other = [(m["reused"] / m["L"]) for m in test_meta if m["zshare"] == j and m["donor"] != m["zside"] and not m["ident"]]
        share_effect[f"shared_last_{j}"] = dict(sharing_donor=float(np.mean(vals)) if vals else None,
                                                other_donor=float(np.mean(other)) if other else None)
    summary = dict(tau_level=a.level, taus=dict(zip(LEVELS, taus)), n_episodes=n_ep,
                   n_test_pairs=len(pairs_test), mean_pass_frac_test=float(np.mean([m["reused"] / m["L"] for m in test_meta])),
                   abs_diff_rows=dict(mean=float(d.mean()), p50=float(np.median(d)), p90=float(np.quantile(d, .9)),
                                      mean_ms=float(d.mean() * MS_PER_ROW), frac_gt_5pct=float(np.mean(
                                          [x > 0.05 * meta[ba]["L"] for x, (ba, _) in zip(d, pairs_test)]))),
                   identical_donor_abs_diff=float(np.mean(ident)) if ident else None,
                   nonidentical_abs_diff=float(np.mean(nonid)),
                   prefix_share_effect=share_effect, results=results)
    json.dump(summary, open(os.path.join(a.outdir, "kvroute_summary.json"), "w"), indent=2)
    import csv
    with open(os.path.join(a.outdir, "kvroute_variants.csv"), "w", newline="") as f:
        cols = ["variant", "logloss", "brier", "count_mae", "choice_acc", "excess_rows", "excess_ms"]
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(results)
    with open(os.path.join(a.outdir, "kvroute_learning_curve.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(curve[0]))
        w.writeheader()
        w.writerows(curve)
    print(json.dumps({k: v for k, v in summary.items() if k != "results"}, indent=1))
    for r in results:
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if k != "coef"})
    for nf in sorted({c["n_families"] for c in curve}):
        for name in ("metadata", "margin+MSE"):
            cs = [c for c in curve if c["n_families"] == nf and c["variant"] == name]
            print(f"families={nf:3d} {name:11s} acc={np.mean([c['choice_acc'] for c in cs]):.3f} "
                  f"excess_rows={np.mean([c['excess_rows'] for c in cs]):.2f} mae={np.mean([c['count_mae'] for c in cs]):.1f}")


if __name__ == "__main__":
    main()
