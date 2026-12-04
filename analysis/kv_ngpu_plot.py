#!/usr/bin/env python3
"""Figure for the N-GPU cache-copy router study (analysis/kv_ngpu_router.py), in the paper's style.

Left: compute saved per reused passage over a random choice of copy, versus the number of GPUs N.
Right: share of the best-of-N saving each router captures. Workload A solid, workload B dashed;
85% gate. Writes figures/kv_ngpu.pdf and paper/figures/kv_ngpu.pdf.
"""
import csv
import os
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COL_W = 3.33
plt.rcParams.update({
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "legend.fontsize": 8,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "lines.linewidth": 1.2,
    "lines.markersize": 4, "axes.grid": True, "grid.alpha": 0.3,
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})
ROUTERS = [("probe-first (exact)", "#1f77b4", "o", "probe first (exact)"),
           ("learned metadata+history", "#9467bd", "v", "metadata + history"),
           ("learned metadata", "#2ca02c", "s", "metadata"),
           ("similar-context", "#ff7f0e", "D", "most similar context"),
           ("history", "#d62728", "^", "history only")]


def main():
    rows = [r for r in csv.DictReader(open(os.path.join(ROOT, "results/analysis/kv_ngpu/ngpu_router.csv")))
            if r["gate"] == "85%"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(COL_W, 2.0))
    for wl, ls in (("A", "-"), ("B", "--")):
        for key, color, mk, label in ROUTERS:
            d = sorted((int(r["N"]), float(r["gain_us"]), float(r["captured"]))
                       for r in rows if r["workload"] == wl and r["router"] == key)
            n = [x[0] for x in d]
            a1.plot(n, [x[1] for x in d], ls, color=color, marker=mk, label=label if wl == "A" else None)
            if key != "probe-first (exact)":
                a2.plot(n, [100 * x[2] for x in d], ls, color=color, marker=mk)
    for ax in (a1, a2):
        ax.set_xscale("log", base=2)
        ax.set_xticks([2, 4, 8, 16])
        ax.set_xticklabels(["2", "4", "8", "16"])
        ax.set_xlabel("GPUs holding a copy ($N$)")
    a1.set_ylabel("saved vs. random ($\\mu$s)")
    a2.set_ylabel("best-of-$N$ saving captured (%)")
    a2.set_ylim(0, 100)
    fig.legend(loc="lower center", ncol=2, bbox_to_anchor=(0.5, 1.0), frameon=False, columnspacing=0.8,
               handlelength=1.6)
    fig.tight_layout(w_pad=0.6)
    os.makedirs(os.path.join(ROOT, "figures"), exist_ok=True)
    out = os.path.join(ROOT, "figures", "kv_ngpu.pdf")
    fig.savefig(out)
    shutil.copy(out, os.path.join(ROOT, "paper", "figures", "kv_ngpu.pdf"))
    print("wrote", out)


if __name__ == "__main__":
    main()
