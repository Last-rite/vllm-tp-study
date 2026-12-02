#!/usr/bin/env python3
"""Analysis of the selective-reuse break-even run (harness/kv_breakeven.py, step N45).

Per reusable passage length L: median dense time, median time at each forced reuse fraction, a linear fit
time = a + b * active_rows over the reuse settings (same episode), the reuse path's fixed overhead
(fit at active = N minus dense), break-even skipped rows (overhead / b), and the saving at the gate's real
pass rates (tau from E1 and from Ian's N42 routers). Writes results/analysis/kv_breakeven/{summary.json,
by_length.csv} and figures/kv_breakeven.pdf.
"""
import argparse
import json
import os

import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="results/raw/kvbreakeven_h100_qwen3-8b.csv")
    ap.add_argument("--out", default="results/analysis/kv_breakeven")
    ap.add_argument("--fig", default="figures/kv_breakeven.pdf")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    d = pd.read_csv(a.csv)
    med = d.groupby(["request", "passage_len", "n_tokens", "config", "reuse_frac", "active_rows"],
                    as_index=False)["sparse_ms"].median()
    out, per_ep = [], []
    for (req, L, N), g in med.groupby(["request", "passage_len", "n_tokens"]):
        dense = float(g[g.config == "dense"]["sparse_ms"].iloc[0])
        r = g[g.config != "dense"]
        b, a0 = np.polyfit(r["active_rows"], r["sparse_ms"], 1)
        ep = d[d.request == req].iloc[0]
        row = dict(request=req, passage_len=L, n_tokens=N, dense_ms=dense, slope_us_per_row=b * 1e3,
                   overhead_ms=a0 + b * N - dense, full_reuse_ms=float(r[r.reuse_frac == 1.0]["sparse_ms"].iloc[0]),
                   pass_e1=int(ep["pass_rows_tau_e1"]), pass_n42=int(ep["pass_rows_tau_n42"]))
        for tag in ("e1", "n42"):
            row[f"pred_ms_{tag}"] = a0 + b * (N - row[f"pass_{tag}"])
        per_ep.append(row)
    P = pd.DataFrame(per_ep)
    for L, g in P.groupby("passage_len"):
        sav_full = (g.dense_ms - g.full_reuse_ms)
        res = dict(passage_len=int(L), episodes=len(g), mean_tokens=float(g.n_tokens.mean()),
                   dense_ms=float(g.dense_ms.median()),
                   full_reuse_ms=float(g.full_reuse_ms.median()),
                   full_reuse_saving_pct=float((sav_full / g.dense_ms).median() * 100),
                   overhead_ms=float(g.overhead_ms.median()), slope_us_per_row=float(g.slope_us_per_row.median()),
                   breakeven_rows=float((g.overhead_ms / (g.slope_us_per_row / 1e3)).median()),
                   pass_frac_e1=float((g.pass_e1 / L).median()), pass_frac_n42=float((g.pass_n42 / L).median()))
        res["breakeven_frac_of_passage"] = res["breakeven_rows"] / L
        for tag in ("e1", "n42"):
            res[f"gate_{tag}_saving_pct"] = float(((g.dense_ms - g[f"pred_ms_{tag}"]) / g.dense_ms).median() * 100)
        per_frac = med[(med.passage_len == L)].groupby("config")["sparse_ms"].median()
        res["median_ms_by_config"] = {k: float(v) for k, v in per_frac.items()}
        out.append(res)
    first = d.groupby(["passage_len", "config"])["first_token_matches_dense"].mean().unstack()
    summary = dict(by_length=out, first_token_match=first.round(3).to_dict(orient="index"))
    json.dump(summary, open(os.path.join(a.out, "summary.json"), "w"), indent=2)
    pd.DataFrame([{k: v for k, v in r.items() if k != "median_ms_by_config"} for r in out]).to_csv(
        os.path.join(a.out, "by_length.csv"), index=False)
    for r in out:
        print(f"L={r['passage_len']:5d} N~{r['mean_tokens']:5.0f} dense {r['dense_ms']:7.2f} ms  full reuse "
              f"{r['full_reuse_ms']:7.2f} ({r['full_reuse_saving_pct']:+5.1f}%)  overhead {r['overhead_ms']:5.2f} ms  "
              f"{r['slope_us_per_row']:5.1f} us/row  break-even {r['breakeven_rows']:6.0f} rows "
              f"({100 * r['breakeven_frac_of_passage']:4.0f}% of passage)  gate pass e1 {100 * r['pass_frac_e1']:3.0f}% "
              f"-> {r['gate_e1_saving_pct']:+5.1f}%  n42 {100 * r['pass_frac_n42']:3.0f}% -> {r['gate_n42_saving_pct']:+5.1f}%")
    print("first-token match:", summary["first_token_match"])
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams.update({"font.size": 8, "axes.grid": True, "grid.alpha": 0.3, "pdf.fonttype": 42,
                             "savefig.bbox": "tight", "lines.linewidth": 1.2, "lines.markersize": 4})
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(3.33 * 2, 2.1))
        Ls = [r["passage_len"] for r in out]
        a1.plot(Ls, [r["full_reuse_saving_pct"] for r in out], "o-", label="reuse whole passage")
        a1.plot(Ls, [r["gate_e1_saving_pct"] for r in out], "s-", label="gate, $\\tau$ = 1.09e-3")
        a1.plot(Ls, [r["gate_n42_saving_pct"] for r in out], "^-", label="gate, $\\tau$ = 5.35e-4")
        a1.axhline(0, color="k", lw=0.8)
        a1.set_xscale("log", base=2)
        a1.set_xticks(Ls)
        a1.set_xticklabels([str(x) for x in Ls])
        a1.set_xlabel("reusable passage length (tokens)")
        a1.set_ylabel("time saved vs. dense (%)")
        a1.legend(fontsize=7)
        a2.plot(Ls, [r["breakeven_frac_of_passage"] * 100 for r in out], "o-", color="#d62728", label="break-even")
        a2.plot(Ls, [r["pass_frac_e1"] * 100 for r in out], "s--", color="#ff7f0e", label="gate passes, $\\tau$ 1.09e-3")
        a2.plot(Ls, [r["pass_frac_n42"] * 100 for r in out], "^--", color="#2ca02c", label="gate passes, $\\tau$ 5.35e-4")
        a2.set_xscale("log", base=2)
        a2.set_xticks(Ls)
        a2.set_xticklabels([str(x) for x in Ls])
        a2.set_xlabel("reusable passage length (tokens)")
        a2.set_ylabel("share of passage rows (%)")
        a2.set_ylim(0, 105)
        a2.legend(fontsize=7)
        fig.tight_layout()
        os.makedirs(os.path.dirname(a.fig), exist_ok=True)
        fig.savefig(a.fig)
        print("wrote", a.fig)
    except ImportError:
        print("matplotlib not available; no figure")


if __name__ == "__main__":
    main()
