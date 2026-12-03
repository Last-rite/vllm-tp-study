#!/usr/bin/env python3
"""Analysis of step N47 (harness/kv_quality_len.py): long-passage answer quality vs time per reuse rule, and
shape-aware padding.

Quality: SQuAD-normalized token F1 / exact match against the gold answers (max over references), and agreement
with the dense answer (exact string after normalization, token F1). Paired differences vs dense with a bootstrap
over articles (10,000 draws). Time: per-episode median sparse_ms (repeats after an untimed warm-up), saving vs dense.
Padding: measured ms saved by pad-up on (a) the gate's own count and (b) the count with the largest predicted gain
within +-48 rows, vs the GEMM-table prediction (x31 upper blocks). Also locates the table's spikes.
Writes results/analysis/kv_quality_len/{summary.json,by_config.csv} and figures/kv_quality_len.pdf.
"""
import argparse
import collections
import json
import os
import re
import string

import numpy as np
import pandas as pd

RNG = np.random.default_rng(20261203)


def norm(s):
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def f1(pred, gold):
    p, g = norm(pred).split(), norm(gold).split()
    common = collections.Counter(p) & collections.Counter(g)
    k = sum(common.values())
    if k == 0:
        return float(p == g)
    pr, rc = k / len(p), k / len(g)
    return 2 * pr * rc / (pr + rc)


def boot(fam, v, n=10000):
    df = pd.DataFrame({"f": fam, "v": v}).groupby("f")["v"].mean().to_numpy()
    draws = RNG.choice(df, (n, len(df)), replace=True).mean(1)
    return [float(df.mean()), float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", default="results/raw/kvqualitylen_h100_qwen3-8b", help="quality run (N47)")
    ap.add_argument("--timing", default="results/raw/kvqualitylen_timing_h100_qwen3-8b", help="timing/padding run (N48)")
    ap.add_argument("--out", default="results/analysis/kv_quality_len")
    ap.add_argument("--fig", default="figures/kv_quality_len.pdf")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    q = pd.read_csv(a.prefix + "_quality.csv", keep_default_na=False)
    has_t = os.path.exists(a.timing + "_timing.csv")
    t = pd.read_csv(a.timing + "_timing.csv") if has_t else pd.DataFrame(columns=["request", "config", "sparse_ms"])
    meta = json.load(open(a.timing + ".json")) if os.path.exists(a.timing + ".json") else {}
    q["f1"] = [max(f1(p, g) for g in json.loads(gs)) for p, gs in zip(q.answer, q.answers)]
    q["em"] = [float(max(norm(p) == norm(g) for g in json.loads(gs))) for p, gs in zip(q.answer, q.answers)]
    dense = q[q.config == "dense"].set_index("request")
    q["same_as_dense"] = [float(norm(p) == norm(dense.loc[r, "answer"])) for p, r in zip(q.answer, q.request)]
    q["f1_vs_dense"] = [f1(p, dense.loc[r, "answer"]) for p, r in zip(q.answer, q.request)]
    q["d_f1"] = [v - dense.loc[r, "f1"] for v, r in zip(q.f1, q.request)]
    if has_t:
        tm = t[~t.config.str.startswith("pad_")].groupby(["request", "config"])["sparse_ms"].median().unstack()
        q = q.merge(tm.stack().rename("ms").reset_index(), on=["request", "config"], how="left")
        q["saving_pct"] = [100 * (tm.loc[r, "dense"] - m) / tm.loc[r, "dense"] if r in tm.index and np.isfinite(m) else np.nan
                           for r, m in zip(q.request, q.ms)]
    else:
        q["ms"], q["saving_pct"] = np.nan, np.nan
    rows = []
    for (L, c), g in q.groupby(["passage_len", "config"]):
        rec = dict(passage_len=int(L), config=c, episodes=len(g), reused_share=float((g.reused_rows / L).mean()),
                   f1=float(g.f1.mean()), em=float(g.em.mean()), same_as_dense=float(g.same_as_dense.mean()),
                   f1_vs_dense=float(g.f1_vs_dense.mean()),
                   saving_pct=float(g.saving_pct.median()) if g.saving_pct.notna().any() else None)
        d = boot(g.family, g.d_f1.to_numpy())
        rec.update(d_f1=d[0], d_f1_lo=d[1], d_f1_hi=d[2])
        rows.append(rec)
    B = pd.DataFrame(rows)
    allL = []
    for c, g in q.groupby("config"):
        d = boot(g.family, g.d_f1.to_numpy())
        allL.append(dict(config=c, episodes=len(g), f1=float(g.f1.mean()), d_f1=d[0], d_f1_lo=d[1], d_f1_hi=d[2],
                         same_as_dense=float(g.same_as_dense.mean()), saving_pct=float(g.saving_pct.median())
                         if g.saving_pct.notna().any() else None))
    S = dict(source=[a.prefix, a.timing if has_t else None], episodes=int(q.request.nunique()), by_length=B.round(4).to_dict(orient="records"),
             pooled=pd.DataFrame(allL).round(4).to_dict(orient="records"))
    # padding ------------------------------------------------------------------------------------------
    tab = {int(k): v for k, v in meta.get("calib_table", {}).items()}
    if tab:
        ns = np.array(sorted(tab))
        tv = np.array([tab[n] for n in ns])
        b, a0 = np.polyfit(ns, tv, 1)
        res = pd.Series(tv - (a0 + b * ns), index=ns)
        S["gemm_table"] = {"range": [int(ns.min()), int(ns.max())], "us_per_row_one_block": float(b * 1e3),
                           "largest_residuals_us": {int(k): round(float(v) * 1e3, 1) for k, v in res.sort_values(ascending=False).head(12).items()},
                           "residual_at_832_896_us": {n: round(float(res.get(n, np.nan)) * 1e3, 1) for n in (704, 832, 896)},
                           "share_counts_spike_over_20us": float((res > 0.02).mean())}
        P = t[t.config.str.startswith("pad_")].groupby(["request", "config"]).agg(ms=("sparse_ms", "median"),
                                                                                 n=("active_rows", "first"),
                                                                                 pred=("pred_ms", "first")).unstack()
        pad = {}
        for kind in ("gate", "worst"):
            n0, n1 = P[("n", f"pad_{kind}_n")], P[("n", f"pad_{kind}_padded")]
            meas = P[("ms", f"pad_{kind}_n")] - P[("ms", f"pad_{kind}_padded")]
            pred = 31 * (P[("pred", f"pad_{kind}_n")] - P[("pred", f"pad_{kind}_padded")])
            ch = n1 != n0
            fam = t.drop_duplicates("request").set_index("request").loc[P.index, "family"]
            pad[kind] = dict(episodes=int(len(P)), padded=int(ch.sum()), rows_added_median=float((n1 - n0)[ch].median()) if ch.any() else 0,
                             measured_saving_ms_all=boot(fam, meas.to_numpy()),
                             measured_saving_ms_padded_only=float(meas[ch].mean()) if ch.any() else 0.0,
                             predicted_saving_ms_padded_only=float(pred[ch].mean()) if ch.any() else 0.0,
                             corr_pred_meas=float(np.corrcoef(pred[ch], meas[ch])[0, 1]) if ch.sum() > 2 else None,
                             share_padded_faster=float((meas[ch] > 0).mean()) if ch.any() else None)
        S["padding"] = pad
    json.dump(S, open(os.path.join(a.out, "summary.json"), "w"), indent=2)
    B.to_csv(os.path.join(a.out, "by_config.csv"), index=False)
    q.to_csv(os.path.join(a.out, "per_answer.csv"), index=False)
    pd.set_option("display.width", 200)
    print(B[["passage_len", "config", "episodes", "reused_share", "saving_pct", "f1", "d_f1", "d_f1_lo", "d_f1_hi",
             "same_as_dense"]].round(3).to_string(index=False))
    print(json.dumps({k: v for k, v in S.items() if k in ("pooled", "gemm_table", "padding")}, indent=1))
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams.update({"font.size": 8, "axes.grid": True, "grid.alpha": 0.3, "pdf.fonttype": 42,
                             "savefig.bbox": "tight", "lines.markersize": 5})
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(3.33 * 2, 2.4))
        mk = {"gate": "o-", "gate_norm": "s--", "top15": "^-", "reuse_all": "D:"}
        Ls = sorted(B.passage_len.unique())
        for c, m in mk.items():
            g = B[B.config == c].set_index("passage_len").loc[Ls]
            same = q[q.config == c].same_as_dense
            a1.plot(Ls, g.saving_pct, m, label=f"{c} (answer = dense {int(same.sum())}/{len(same)})")
        a1.set_xscale("log", base=2)
        a1.set_xticks(Ls)
        a1.set_xticklabels([str(x) for x in Ls])
        a1.set_xlabel("reusable passage length (tokens)")
        a1.set_ylabel("time saved vs. dense (%)")
        a1.legend(fontsize=6)
        if tab:
            for kind, m, c in (("worst", "o", "#d62728"), ("gate", "s", "#1f77b4")):
                n0, n1 = P[("n", f"pad_{kind}_n")], P[("n", f"pad_{kind}_padded")]
                ch = n1 != n0
                meas = (P[("ms", f"pad_{kind}_n")] - P[("ms", f"pad_{kind}_padded")])[ch]
                pred = (31 * (P[("pred", f"pad_{kind}_n")] - P[("pred", f"pad_{kind}_padded")]))[ch]
                a2.scatter(pred, meas, marker=m, s=12, color=c, label=f"{kind} count ({int(ch.sum())} padded)")
            lim = [0, max(1.2, float(a2.get_xlim()[1]))]
            a2.plot(lim, lim, "k:", lw=0.8, label="prediction = measurement")
            a2.axhline(0, color="k", lw=0.6)
            a2.set_xlabel("predicted saving from GEMM table (ms)")
            a2.set_ylabel("measured saving (ms)")
            a2.legend(fontsize=6)
        fig.tight_layout()
        os.makedirs(os.path.dirname(a.fig), exist_ok=True)
        fig.savefig(a.fig)
        print("wrote", a.fig)
    except ImportError:
        print("matplotlib not available; no figure")


if __name__ == "__main__":
    main()
