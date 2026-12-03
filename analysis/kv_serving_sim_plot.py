#!/usr/bin/env python3
"""Tables and figure for analysis/kv_serving_sim.py (results/analysis/kv_serving_sim/runs.csv).

Prints, per model / context policy / session rate, mean and p90 step latency, median TTFT and the share of prompt
tokens served from cache (exact prefix + reused), and the highest simulated rate each system sustains under a
latency target. Writes summary.json next to runs.csv and figures/kv_serving_sim.pdf.
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

SYS = [("tp2", "prefix", "-", None, "TP=2, prefix cache", "#4c72b0", "o--"),
       ("tp2", "reuse", "-", None, "TP=2 + KV reuse", "#4c72b0", "o-"),
       ("copies", "prefix", "sticky", None, "2 copies sticky, prefix cache", "#dd8452", "s--"),
       ("copies", "reuse", "sticky", None, "2 copies sticky + KV reuse", "#dd8452", "s-"),
       ("copies", "reuse", "random", None, "2 copies random + KV reuse", "#55a868", "^-"),
       ("copies", "prefix", "random", None, "2 copies random, prefix cache", "#55a868", "^--")]


def name(r):
    for d, m, ro, fc, lab, *_ in SYS:
        if r.deploy == d and r["mode"] == m and r.route == ro:
            return lab
    return f"2 copies {r.route} ({r.forecast}) + KV reuse" if r.route == "sticky_lb" else f"{r.deploy}/{r['mode']}/{r.route}"


def sustained(h, slo):
    """Highest session rate whose mean step latency stays <= slo (linear in rate, log in latency)."""
    h = h.sort_values("rate")
    r, y = h.rate.to_numpy(), np.log(h.step_mean.to_numpy())
    if y[0] > np.log(slo):
        return 0.0
    for i in range(1, len(r)):
        if y[i] > np.log(slo):
            return float(r[i - 1] + (r[i] - r[i - 1]) * (np.log(slo) - y[i - 1]) / (y[i] - y[i - 1]))
    return float("inf")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="results/analysis/kv_serving_sim/runs.csv")
    ap.add_argument("--fig", default="figures/kv_serving_sim.pdf")
    ap.add_argument("--slo", type=float, default=2000.0, help="mean step latency target (ms) for the sustained-rate table")
    a = ap.parse_args()
    R = pd.read_csv(a.runs)
    R["forecast"] = R["forecast"].fillna("")
    R["sens"] = R["sens"].fillna("") if "sens" in R else ""
    R["system"] = [name(r) for _, r in R.iterrows()]
    main_ = R[R.sens == ""]
    pd.set_option("display.width", 220)
    S = {}
    for (m, pol), g in main_.groupby(["model", "policy"]):
        t = g.pivot_table(index="rate", columns="system", values="step_mean").round(0)
        print(f"\n== {m} {pol}: mean step latency (ms)\n{t.to_string()}")
        t2 = g.pivot_table(index="rate", columns="system", values="ttft_p50").round(1)
        print(f"-- median TTFT (ms)\n{t2.to_string()}")
        t3 = g.assign(cached=g.share_prefix + g.share_reused).pivot_table(index="rate", columns="system", values="cached").round(3)
        print(f"-- share of prompt tokens from cache (prefix + reused)\n{t3.to_string()}")
        sus = {k: round(sustained(h, a.slo), 3) for k, h in g.groupby("system")}
        print(f"-- sustained session rate (mean step latency <= {a.slo:.0f} ms, log-interpolated): {json.dumps(sus)}")
        S[f"{m}/{pol}"] = dict(step_mean=t.to_dict(), ttft_p50=t2.to_dict(), cached_share=t3.to_dict(), sustained_rate=sus)
    sens = R[R.sens != ""]
    if len(sens):
        t = sens.pivot_table(index=["sens", "rate"], columns="system", values="step_mean").round(0)
        print(f"\n== sensitivity (8B, window 8K): mean step latency (ms)\n{t.to_string()}")
        S["sensitivity"] = {f"{k[0]} rate {k[1]}": v for k, v in t.to_dict(orient="index").items()}
    json.dump(S, open(os.path.join(os.path.dirname(a.runs), "summary.json"), "w"), indent=1, default=str)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams.update({"font.size": 8, "axes.grid": True, "grid.alpha": 0.3, "pdf.fonttype": 42, "savefig.bbox": "tight",
                             "lines.markersize": 4})
        fig, ax = plt.subplots(1, 3, figsize=(10, 2.8))
        g = main_[(main_.model == "Qwen3-8B") & (main_.policy == "window_8192")]
        for d, m, ro, fc, lab, col, sty in SYS:
            h = g[(g.deploy == d) & (g["mode"] == m) & (g.route == ro)].sort_values("rate")
            ax[0].plot(h.rate, h.step_mean / 1e3, sty, color=col, label=lab)
            ax[1].plot(h.rate, 100 * (h.share_prefix + h.share_reused), sty, color=col, label=lab)
        ax[0].set_yscale("log")
        ax[0].set_xlabel("agent sessions arriving per second")
        ax[0].set_ylabel("mean step latency (s)")
        ax[0].set_title("Qwen3-8B, 8K sliding window")
        ax[0].legend(fontsize=5.5)
        ax[1].set_xlabel("agent sessions arriving per second")
        ax[1].set_ylabel("prompt tokens served from cache (%)")
        ax[1].set_title("cache reach (prefix + reused)")
        bars = [s for s in SYS if s[4] != "2 copies random, prefix cache"]
        models = ["Qwen3-1.7B", "Qwen3-4B", "Qwen3-8B"]
        wdt = 0.8 / len(bars)
        for j, (d, m_, ro, fc, lab, col, sty) in enumerate(bars):
            vals = []
            for m in models:
                h = main_[(main_.model == m) & (main_.policy == "window_8192")]
                ref = sustained(h[(h.deploy == "tp2") & (h["mode"] == "prefix")], a.slo)
                vals.append(sustained(h[(h.deploy == d) & (h["mode"] == m_) & (h.route == ro)], a.slo) / ref)
            ax[2].bar(np.arange(3) + (j - (len(bars) - 1) / 2) * wdt, vals, wdt, color=col, alpha=1.0 if m_ == "reuse" else 0.45,
                      hatch="" if m_ == "reuse" else "//", label=lab)
        ax[2].axhline(1, color="k", lw=0.7)
        ax[2].set_xticks(range(3))
        ax[2].set_xticklabels([m.replace("Qwen3-", "") for m in models])
        ax[2].set_ylabel("sustained session rate / TP=2 prefix cache")
        ax[2].set_title(f"load at mean step latency {a.slo / 1e3:.0f} s")
        fig.tight_layout()
        os.makedirs(os.path.dirname(a.fig), exist_ok=True)
        fig.savefig(a.fig)
        print("wrote", a.fig)
    except ImportError:
        print("matplotlib not available")


if __name__ == "__main__":
    main()
