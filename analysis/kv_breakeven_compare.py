#!/usr/bin/env python3
"""Compare the break-even runs on Last-rite's old (N45, f64d547) and reworked (N46, b520286) executors.

Left: time saved vs dense against reusable passage length, reusing 25% or 100% of the passage (old and new),
plus N46's verifier-in-the-clock run as measured and with the per-row host sync removed (projected).
Right: N46 row-count sweep on a 1,145-token prompt (every active count 790-905) with the pad-up-to-8 envelope.
Inputs are the summaries written by analysis/kv_breakeven_analysis.py and the N46 raw CSV.
"""
import argparse
import json

import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--old", default="results/analysis/kv_breakeven/summary.json")
    ap.add_argument("--new", default="results/analysis/kv_breakeven2/summary.json")
    ap.add_argument("--csv", default="results/raw/kvbreakeven2_h100_qwen3-8b.csv")
    ap.add_argument("--fig", default="figures/kv_breakeven_compare.pdf")
    a = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.grid": True, "grid.alpha": 0.3, "pdf.fonttype": 42,
                         "savefig.bbox": "tight", "lines.linewidth": 1.2, "lines.markersize": 4})
    old, new = json.load(open(a.old)), json.load(open(a.new))

    def sav(s, cfg):
        return [100 * (r["median_ms_by_config"]["dense"] - r["median_ms_by_config"][cfg]) / r["median_ms_by_config"]["dense"]
                for r in s["by_length"]]
    Ls = [r["passage_len"] for r in new["by_length"]]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(3.33 * 2, 2.3))
    a1.plot(Ls, sav(old, "reuse1"), "o--", color="#1f77b4", alpha=0.6, label="old executor, reuse 100%")
    a1.plot(Ls, sav(new, "reuse1"), "o-", color="#1f77b4", label="new executor, reuse 100%")
    a1.plot(Ls, sav(old, "reuse0.25"), "s--", color="#ff7f0e", alpha=0.6, label="old executor, reuse 25%")
    a1.plot(Ls, sav(new, "reuse0.25"), "s-", color="#ff7f0e", label="new executor, reuse 25%")
    g = new["gate_inpath"]
    a1.plot(Ls, [r["saving_pct"] for r in g], "^-", color="#d62728", label="new, verifier in clock (measured)")
    a1.plot(Ls, [r["projected_saving_pct_without_row_sync"] for r in g], "^:", color="#2ca02c",
            label="new, verifier in clock, sync removed (proj.)")
    a1.axhline(0, color="k", lw=0.8)
    a1.set_xscale("log", base=2)
    a1.set_xticks(Ls)
    a1.set_xticklabels([str(x) for x in Ls])
    a1.set_xlabel("reusable passage length (tokens)")
    a1.set_ylabel("time saved vs. dense (%)")
    a1.legend(fontsize=5.5, loc="upper left")
    d = pd.read_csv(a.csv)
    sw = d[d.config.str.startswith("sweep") & (d.passage_len == 1024)]
    t = sw.groupby("active_rows")["sparse_ms"].median()
    env = pd.Series([t.loc[n:n + 8].min() for n in t.index], index=t.index)
    a2.plot(t.index, t.values, color="#1f77b4", lw=1.0, label="measured (median of 3)")
    a2.plot(env.index, env.values, color="#2ca02c", lw=0.8, label="pad up to 8 rows")
    for n in (832, 896):
        a2.annotate(str(n), (n, t[n]), textcoords="offset points", xytext=(0, 3), ha="center", fontsize=6)
    a2.set_xlabel(f"active rows (prompt {int(sw.n_tokens.iloc[0])} tokens)")
    a2.set_ylabel("prefill (ms)")
    a2.legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(a.fig)
    print("wrote", a.fig)


if __name__ == "__main__":
    main()
