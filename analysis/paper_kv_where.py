#!/usr/bin/env python3
"""Paper figure for Sec. 4.6 (Q3, where non-prefix reuse pays): paper/figures/kv_where.pdf.

(a) context-window replay of SWE-agent and WildChat sessions: share of prompt tokens served by the exact prefix
    cache, reusable only by non-prefix reuse, and new (results/analysis/kv_truncation/summary.csv,
    analysis/kv_truncation_replay.py);
(b) serving simulation, Qwen3-8B, 8K window: mean step latency against session arrival rate;
(c) sustained session rate at a 2 s mean step latency, relative to TP=2 with prefix caching only, per model size
    (results/analysis/kv_serving_sim/runs.csv, analysis/kv_serving_sim.py).
  python analysis/paper_kv_where.py [--replay CSV] [--sim CSV] [--out PDF]
"""
import argparse

import numpy as np
import pandas as pd


def sustained(h, slo=2000.0):
    h = h.sort_values("rate")
    r, y = h.rate.to_numpy(), np.log(h.step_mean.to_numpy())
    if y[0] > np.log(slo):
        return 0.0
    for i in range(1, len(r)):
        if y[i] > np.log(slo):
            return float(r[i - 1] + (r[i] - r[i - 1]) * (np.log(slo) - y[i - 1]) / (y[i] - y[i - 1]))
    return float(r[-1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--replay", default="results/analysis/kv_truncation/summary.csv")
    ap.add_argument("--sim", default="results/analysis/kv_serving_sim/runs.csv")
    ap.add_argument("--out", default="paper/figures/kv_where.pdf")
    a = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 7, "axes.grid": True, "grid.alpha": 0.3, "pdf.fonttype": 42, "savefig.bbox": "tight",
                         "lines.markersize": 3.5, "lines.linewidth": 1.1, "legend.frameon": False})
    P = pd.read_csv(a.replay)
    R = pd.read_csv(a.sim)
    R["sens"] = R["sens"].fillna("")
    fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.45), gridspec_kw=dict(width_ratios=[1.0, 1.0, 1.0]))

    # (a) replay
    pick = [("swe_agent", "full", "SWE-agent, no limit"), ("swe_agent", "window_8192", "SWE-agent, 8K window"),
            ("swe_agent", "window_16384", "SWE-agent, 16K window"), ("swe_agent", "compact_16384", "SWE-agent, compaction"),
            ("swe_agent", "elide_5", "SWE-agent, elide old outputs"), ("wildchat", "full", "WildChat, no limit"),
            ("wildchat", "window_4096", "WildChat, 4K window")][::-1]
    y = np.arange(len(pick))
    vals = [P[(P.dataset == d) & (P.policy == p)].iloc[0] for d, p, _ in pick]
    pre = np.array([100 * v.share_prefix for v in vals])
    non = np.array([100 * v.share_nonprefix for v in vals])
    new = np.array([100 * v.share_new for v in vals])
    ax[0].barh(y, pre, 0.7, color="#4c72b0", label="exact prefix")
    ax[0].barh(y, non, 0.7, left=pre, color="#dd8452", label="non-prefix only")
    ax[0].barh(y, new, 0.7, left=pre + non, color="#c8c8c8", label="new")
    ax[0].set_yticks(y)
    ax[0].set_yticklabels([l for _, _, l in pick], fontsize=5.8)
    ax[0].set_xlim(0, 100)
    ax[0].set_xlabel("prompt tokens (%)")
    ax[0].set_title("(a) context-window replay", fontsize=7)
    ax[0].legend(fontsize=5.5, loc="upper center", bbox_to_anchor=(0.4, -0.27), ncol=3, handlelength=1.0, columnspacing=0.8)
    ax[0].grid(axis="y", visible=False)

    # (b) 8B step latency vs rate
    M = R[R.sens == ""]
    g = M[(M.model == "Qwen3-8B") & (M.policy == "window_8192")]
    systems = [("tp2", "prefix", "-", "TP=2, prefix cache", "#4c72b0", "o--"),
               ("tp2", "reuse", "-", "TP=2 + reuse", "#4c72b0", "o-"),
               ("copies", "prefix", "sticky", "replicas, affinity, prefix", "#dd8452", "s--"),
               ("copies", "reuse", "sticky", "replicas, affinity + reuse", "#dd8452", "s-"),
               ("copies", "reuse", "random", "replicas, random + reuse", "#55a868", "^-")]
    for d, m, r, lab, col, sty in systems:
        h = g[(g.deploy == d) & (g["mode"] == m) & (g.route == r)].sort_values("rate")
        h = h[h.rate <= 1.5]
        ax[1].plot(h.rate, h.step_mean / 1e3, sty, color=col, label=lab)
    ax[1].set_yscale("log")
    ax[1].axhline(2.0, color="k", lw=0.6, ls=":")
    ax[1].set_xlabel("sessions arriving per second")
    ax[1].set_ylabel("mean step latency (s)")
    ax[1].set_title("(b) Qwen3-8B, 8K window", fontsize=7)
    ax[1].legend(fontsize=5.0, loc="upper center", bbox_to_anchor=(0.45, -0.27), ncol=2, handlelength=1.6, columnspacing=0.6)

    # (c) sustained rate, relative to TP=2 prefix cache
    models = ["Qwen3-1.7B", "Qwen3-4B", "Qwen3-8B"]
    bars = [("TP=2 + reuse", "#4c72b0", 1.0, ""), ("TP=2 + reuse, no TP gain", "#4c72b0", 0.5, "//"),
            ("replicas, affinity + reuse", "#dd8452", 1.0, ""), ("replicas, affinity, prefix", "#dd8452", 0.45, "//"),
            ("replicas, random + reuse", "#55a868", 1.0, "")]
    W = 0.16
    for j, (lab, col, alpha, hatch) in enumerate(bars):
        v = []
        for mdl in models:
            h = R[(R.model == mdl) & (R.policy == "window_8192")]
            base = sustained(h[(h.sens == "") & (h.deploy == "tp2") & (h["mode"] == "prefix")])
            if lab == "TP=2 + reuse, no TP gain":
                s = sustained(h[h.sens.str.contains("no_gain")])
            else:
                d, m, r = {"TP=2 + reuse": ("tp2", "reuse", "-"), "replicas, affinity + reuse": ("copies", "reuse", "sticky"),
                           "replicas, affinity, prefix": ("copies", "prefix", "sticky"),
                           "replicas, random + reuse": ("copies", "reuse", "random")}[lab]
                s = sustained(h[(h.sens == "") & (h.deploy == d) & (h["mode"] == m) & (h.route == r)])
            v.append(s / base)
        ax[2].bar(np.arange(3) + (j - 2) * W, v, W, color=col, alpha=alpha, hatch=hatch, edgecolor=col, lw=0.4, label=lab)
    ax[2].axhline(1, color="k", lw=0.6)
    ax[2].set_xticks(range(3))
    ax[2].set_xticklabels([m.replace("Qwen3-", "") for m in models])
    ax[2].set_ylim(0, 3.6)
    ax[2].set_ylabel("sustained rate / TP=2 prefix")
    ax[2].set_title("(c) sessions/s at 2 s mean step", fontsize=7)
    ax[2].legend(fontsize=5.0, loc="upper left", ncol=1, handlelength=1.4)
    ax[2].grid(axis="x", visible=False)
    fig.tight_layout(w_pad=0.6)
    fig.savefig(a.out)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
