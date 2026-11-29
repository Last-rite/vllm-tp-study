#!/usr/bin/env python3
"""Produce every paper figure and table from results/.

Figures are drawn at their printed size (single column = 3.33 in) with fonts
>= 8 pt, as the ACM/PPoPP template requires, and written to figures/ and to
<paper>/figures/ if --paper is given.

  python analysis/model.py                       # first: fits the model
  python analysis/make_figures.py --paper ../template
"""
import argparse
import glob
import os
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from model import ROOT, load_allreduce, load_bench  # noqa: E402

COL_W = 3.33
plt.rcParams.update({
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "legend.fontsize": 7.5,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "lines.linewidth": 1.2,
    "lines.markersize": 4, "axes.grid": True, "grid.alpha": 0.3,
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})
STYLE = {"h100": dict(color="#1f77b4", marker="o", label="H100 (NVLink)"),
         "rtx4090": dict(color="#d62728", marker="s", label="RTX 4090 (PCIe)"),
         "rtx4060": dict(color="#7f7f7f", marker="^", label="RTX 4060"),
         "h100_nccl": dict(color="#9467bd", marker="v", label="NVLink, NCCL"),
         "h100_shm": dict(color="#ff7f0e", marker="s", label="host memory (SHM)"),
         "h100_net": dict(color="#2ca02c", marker="D", label="network (IB)")}
# label of the default path in the communication-path figures
PATH_LABEL = {"h100": "NVLink, custom AR"}
FIG = os.path.join(ROOT, "figures")


def save(fig, name):
    os.makedirs(FIG, exist_ok=True)
    fig.savefig(os.path.join(FIG, name))
    plt.close(fig)
    print("wrote", name)


def med(df, keys, col):
    g = df.groupby(keys)[col]
    return g.median().rename("med").to_frame().join(g.std().rename("std")).reset_index()


def fig_allreduce(ar):
    """Time per all-reduce for small and medium messages (the latency-bound range of
    decode), timed eagerly (dashed) and inside a CUDA graph (solid), per path."""
    if ar.empty:
        return
    fig, ax = plt.subplots(figsize=(COL_W, 2.1))
    if "mode" not in ar:
        ar["mode"] = "eager"
    ar["mode"] = ar["mode"].fillna("eager")
    ar = ar[ar["bytes"] <= (4 << 20)]
    for (plat, p, mode), g in ar.groupby(["platform", "p", "mode"]):
        if p < 2:
            continue
        g = g.groupby("bytes", as_index=False)["time_us"].median()
        st = STYLE.get(plat, {})
        lab = "NVLink" if plat == "h100" else st.get("label", plat)
        ax.plot(g["bytes"], g["time_us"], marker=st.get("marker"), color=st.get("color"),
                ms=3, linestyle="-" if mode == "graph" else "--",
                mfc=st.get("color") if mode == "graph" else "none",
                label=f"{lab}, {mode}")
    # message sizes of one decode all-reduce in our runs: B x h x 2 bytes, B = 1..64
    h = 4096
    ax.axvspan(1 * h * 2, 64 * h * 2, color="0.88", zorder=0, lw=0)
    ax.text((1 * h * 2 * 64 * h * 2) ** 0.5, 6, "decode, $B$=1..64", ha="center",
            va="bottom", fontsize=6.5)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_ylim(5, 600)
    ax.set_xlabel("Message size (bytes)")
    ax.set_ylabel("Time per all-reduce ($\\mu$s)")
    ax.legend(loc="upper left", fontsize=6, ncol=2)
    save(fig, "allreduce_bw.pdf")


def fig_strong(df):
    """Strong scaling: for each batch size (fixed problem), speedup of TP=p over TP=1."""
    m = df.groupby(["platform", "tp", "batch"])[["tpot_s", "t_prefill_s"]].median().reset_index()
    fig, ax = plt.subplots(figsize=(COL_W, 2.0))
    tps_all = set()
    for plat, g in m.groupby("platform"):
        st = STYLE.get(plat, {})
        base = g[g["tp"] == 1].set_index("batch")
        for tp, gt in g[g["tp"] > 1].groupby("tp"):
            tps_all.add(tp)
            gt = gt.set_index("batch").join(base, rsuffix="_1", how="inner")
            lab = st.get("label", plat) + (f", $p$={tp}" if len(g["tp"].unique()) > 2 else "")
            ax.plot(gt.index, gt["tpot_s_1"] / gt["tpot_s"], color=st.get("color"),
                    marker=st.get("marker"), label=f"{lab}: decode")
            ax.plot(gt.index, gt["t_prefill_s_1"] / gt["t_prefill_s"], color=st.get("color"),
                    marker=st.get("marker"), linestyle="--", mfc="none", label=f"{lab}: prefill")
    for tp in sorted(tps_all):
        ax.axhline(tp, color="k", ls=":", lw=0.8)
    ax.axhline(1, color="0.5", ls="-", lw=0.6)
    ax.set_xscale("log", base=2)
    bs = sorted(m["batch"].unique())
    ax.set_xticks(bs)
    ax.set_xticklabels([str(b) for b in bs])
    ax.set_xlabel("Batch size $B$")
    ax.set_ylabel("Speedup $S(p)$ over TP=1")
    ax.set_ylim(0, max(tps_all | {2}) + 0.3)
    ax.legend(loc="lower right", fontsize=7)
    save(fig, "strong_scaling.pdf")


def fig_weak(df):
    """Weak scaling: total batch grows with p.  TP (one replica on p GPUs) versus
    p data-parallel replicas, each serving B/p requests on one GPU (no communication,
    estimated from TP=1 runs)."""
    m = df.groupby(["platform", "tp", "batch"])["tpot_s"].median().reset_index()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(COL_W, 1.9))
    for plat, g in m.groupby("platform"):
        st = STYLE.get(plat, {})
        one = g[g["tp"] == 1].set_index("batch")["tpot_s"]
        for tp, gt in g[g["tp"] > 1].groupby("tp"):
            gt = gt.set_index("batch")["tpot_s"]
            bs = [b for b in gt.index if b % tp == 0 and (b // tp) in one.index]
            tp_thr = [b / gt[b] / 1e3 for b in bs]
            dp_thr = [b / one[b // tp] / 1e3 for b in bs]
            a1.plot(bs, tp_thr, color=st.get("color"), marker=st.get("marker"), label=f"TP={tp}")
            a1.plot(bs, dp_thr, color=st.get("color"), marker=st.get("marker"), ls="--",
                    mfc="none", label=f"DP {tp}$\\times$1")
            a2.plot(bs, [gt[b] * 1e3 for b in bs], color=st.get("color"), marker=st.get("marker"))
            a2.plot(bs, [one[b // tp] * 1e3 for b in bs], color=st.get("color"),
                    marker=st.get("marker"), ls="--", mfc="none")
    for a in (a1, a2):
        a.set_xscale("log", base=2)
        a.set_xlabel("Total batch $B$")
        a.set_xticks([8, 16, 32, 64])
        a.set_xticklabels(["8", "16", "32", "64"])
        a.minorticks_off()
    a1.set_ylabel("Decode throughput (k tok/s)")
    a2.set_ylabel("Time per output token (ms)")
    a2.set_ylim(bottom=0)
    a1.legend(fontsize=7, loc="upper left")
    fig.tight_layout(w_pad=0.6)
    save(fig, "weak_scaling.pdf")


def fig_paths(all_df):
    """Same H100 pair, four communication paths: decode TPOT (left) and TP=2 speedup
    over TP=1 (right) versus batch size."""
    d = all_df[all_df["tag"].isin(["main", "no_car"])].copy()
    d.loc[d["tag"] == "no_car", "platform"] = d.loc[d["tag"] == "no_car", "platform"] + "_nccl"
    m = d.groupby(["platform", "tp", "batch"])["tpot_s"].median() * 1e3
    if ("h100", 1) not in m.index.droplevel("batch"):
        return
    one = m.loc[("h100", 1)]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(COL_W, 2.0))
    a1.plot(one.index, one.values, "k-", marker="o", ms=3, mfc="white", label="TP=1")
    rows = []
    for plat in ["h100", "h100_nccl", "h100_shm", "h100_net"]:
        if (plat, 2) not in m.index.droplevel("batch"):
            continue
        t = m.loc[(plat, 2)]
        st = STYLE.get(plat, {})
        lab = PATH_LABEL.get(plat, st.get("label", plat))
        a1.plot(t.index, t.values, color=st.get("color"), marker=st.get("marker"), ms=3, label=lab)
        sp = one.reindex(t.index) / t
        a2.plot(t.index, sp.values, color=st.get("color"), marker=st.get("marker"), ms=3)
        for b in t.index:
            rows.append({"path": plat, "batch": b, "tpot2_ms": t[b], "tpot1_ms": one.get(b),
                         "speedup": sp[b]})
    a2.axhline(1, color="0.4", lw=0.8)
    a2.axhline(2, color="k", ls=":", lw=0.8)
    for a in (a1, a2):
        a.set_xscale("log", base=2)
        a.set_xticks([1, 4, 16, 64])
        a.set_xticklabels(["1", "4", "16", "64"])
        a.minorticks_off()
        a.set_xlabel("Batch size $B$")
    a1.set_ylabel("Time per output token (ms)")
    a1.set_ylim(bottom=0)
    a2.set_ylabel("Decode speedup, TP=2")
    a2.set_ylim(0, 2.1)
    a1.legend(fontsize=6, loc="upper left")
    fig.tight_layout(w_pad=0.6)
    save(fig, "paths.pdf")
    pd.DataFrame(rows).to_csv(os.path.join(ROOT, "results", "paths_decode.csv"), index=False)


def fig_model_error():
    """Decode MAPE of TP=2 predictions per communication path for the three ways of
    obtaining the all-reduce cost."""
    variants = [("model_predictions", "eager microbenchmark"),
                ("model_predictions_matched", "CUDA-graph microbenchmark"),
                ("model_predictions_matched_delta", "graph + one in-situ point")]
    paths = ["h100", "h100_nccl", "h100_shm", "h100_net"]
    names = {"h100": "NVLink\ncustom", "h100_nccl": "NVLink\nNCCL",
             "h100_shm": "host\nmemory", "h100_net": "network"}
    vals = {}
    for f, lab in variants:
        path = os.path.join(ROOT, "results", f + ".csv")
        if not os.path.exists(path):
            return
        r = pd.read_csv(path)
        r = r[(r["tp"] > 1) & (r["phase"] == "decode") & (~r["calibration"])]
        vals[lab] = [r[r["platform"] == p]["ape"].mean() * 100 for p in paths]
    fig, ax = plt.subplots(figsize=(COL_W, 1.9))
    x = np.arange(len(paths))
    w = 0.26
    colors = ["#bbbbbb", "#4c72b0", "#c44e52"]
    for i, (lab, v) in enumerate(vals.items()):
        bars = ax.bar(x + (i - 1) * w, v, w, label=lab, color=colors[i])
        for b_, val in zip(bars, v):
            ax.text(b_.get_x() + b_.get_width() / 2, val + 0.8, f"{val:.0f}", ha="center",
                    va="bottom", fontsize=6)
    ax.set_xticks(x)
    ax.set_xticklabels([names[p] for p in paths])
    ax.set_ylabel("Decode MAPE, TP=2 (%)")
    ax.set_ylim(0, max(max(v) for v in vals.values()) * 1.25)
    ax.legend(fontsize=6.5, loc="upper left")
    ax.grid(axis="x", visible=False)
    save(fig, "model_error.pdf")


def ar_kernel_stats():
    """Median duration and count of vLLM's custom all-reduce kernel from the TP=2
    Nsight kernel summary with the most such calls."""
    best = None
    for path in glob.glob(os.path.join(ROOT, "results", "nsys", "*tp2*_cuda_gpu_kern_sum.csv")):
        d = pd.read_csv(path)
        r = d[d["Name"].str.contains("cross_device_reduce", na=False)]
        if r.empty:
            continue
        r = r.iloc[0]
        if best is None or r["Instances"] > best["calls"]:
            best = {"file": os.path.basename(path), "calls": int(r["Instances"]),
                    "median_us": r["Med (ns)"] / 1e3, "mean_us": r["Avg (ns)"] / 1e3}
    return best


def fig_overhead(df):
    """Decomposition of the TP=2 decode step: ideal TPOT(1)/2, all-reduce kernel time
    (2L calls x median kernel duration), extra cost of NCCL instead of the custom
    kernel (from the ablation), and the remaining overhead."""
    ark = ar_kernel_stats()
    if ark is None:
        return None
    m = df[df["tag"] == "main"].groupby(["platform", "tp", "batch"])["tpot_s"].median()
    rows = []
    for (plat, tp, b), t in m.items():
        if tp != 2 or (plat, 1, b) not in m.index:
            continue
        L = df["num_layers"].dropna().iloc[0]
        ideal = m[(plat, 1, b)] / 2
        comm = 2 * L * ark["median_us"] * 1e-6
        rows.append({"batch": b, "ideal": ideal * 1e3, "comm": comm * 1e3,
                     "rest": (t - ideal - comm) * 1e3, "tpot": t * 1e3,
                     "tpot1": m[(plat, 1, b)] * 1e3})
    r = pd.DataFrame(rows).sort_values("batch")
    fig, ax = plt.subplots(figsize=(COL_W, 1.9))
    x = np.arange(len(r))
    ax.bar(x, r["ideal"], color="#4c72b0", label="ideal: TPOT(1)/2")
    ax.bar(x, r["comm"], bottom=r["ideal"], color="#c44e52", label="all-reduce kernels")
    ax.bar(x, r["rest"], bottom=r["ideal"] + r["comm"], color="#bbbbbb", label="other overhead")
    ax.plot(x, r["tpot1"], "k_", ms=12, mew=1.5, label="TPOT, TP=1")
    ax.set_xticks(x)
    ax.set_xticklabels([str(b) for b in r["batch"]])
    ax.set_xlabel("Batch size $B$")
    ax.set_ylabel("TP=2 decode step (ms)")
    ax.set_ylim(0, r["tpot1"].max() * 1.35)
    ax.legend(ncol=2, fontsize=6.5, loc="upper left")
    ax.grid(axis="x", visible=False)
    save(fig, "overhead_breakdown.pdf")
    r.to_csv(os.path.join(ROOT, "results", "overhead_breakdown.csv"), index=False)
    return ark


def fig_model(name="model_predictions"):
    path = os.path.join(ROOT, "results", f"{name}.csv")
    if not os.path.exists(path):
        return
    r = pd.read_csv(path)
    fig, ax = plt.subplots(figsize=(COL_W, 2.4))
    for (plat, cal), g in r.groupby(["platform", "calibration"]):
        if cal and plat != "h100":
            continue                      # same TP=1 points as h100
        st = STYLE.get(plat, {})
        ax.scatter(g["measured_s"] * 1e3, g["pred_s"] * 1e3, s=12, color=st.get("color"),
                   marker=st.get("marker"), facecolors="none" if cal else st.get("color"),
                   label="TP=1 (calibration)" if cal else f"TP=2, {PATH_LABEL.get(plat, st.get('label', plat))}")
    lo = min(r["measured_s"].min(), r["pred_s"].min()) * 1e3 * 0.8
    hi = max(r["measured_s"].max(), r["pred_s"].max()) * 1e3 * 1.2
    ax.plot([lo, hi], [lo, hi], "k:", lw=0.8)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Measured time (ms)")
    ax.set_ylabel("Predicted time (ms)")
    ax.legend(fontsize=6, loc="upper left")
    save(fig, "model_vs_measured.pdf" if name == "model_predictions" else f"model_vs_measured{name[17:]}.pdf")


def fig_breakdown():
    path = os.path.join(ROOT, "results", "kernel_breakdown.csv")
    if not os.path.exists(path):
        return
    b = pd.read_csv(path)  # columns: run, category, time_ms
    piv = b.pivot_table(index="run", columns="category", values="time_ms", aggfunc="sum").fillna(0)
    share = piv.div(piv.sum(axis=1), axis=0) * 100
    order = [c for c in ["GEMM", "Attention", "Communication", "Other"] if c in share.columns]
    fig, ax = plt.subplots(figsize=(COL_W, 0.4 + 0.35 * len(share)))
    left = np.zeros(len(share))
    colors = {"GEMM": "#4c72b0", "Attention": "#55a868", "Communication": "#c44e52", "Other": "#bbbbbb"}
    for c in order:
        ax.barh(share.index, share[c], left=left, color=colors[c], label=c)
        left += share[c].to_numpy()
    ax.set_xlabel("Share of GPU kernel time (%)")
    ax.set_xlim(0, 100)
    ax.legend(ncol=4, fontsize=6.5, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)
    ax.grid(axis="y", visible=False)
    save(fig, "kernel_breakdown.pdf")


def tab_ablation(all_df, batches=(1, 8, 64)):
    d = all_df[all_df["tag"].isin(["main", "no_car", "eager"])]
    m = d.groupby(["platform", "tp", "tag", "batch"])["tpot_s"].median() * 1e3
    names = [("main", "default"), ("no_car", "NCCL all-reduce"), ("eager", "no CUDA graphs")]
    lines = [r"\begin{tabular}{ll" + "r" * len(batches) + "}", r"\toprule",
             r"$p$ & Configuration & " + " & ".join(f"$B$={b}" for b in batches) + r" \\",
             r"\midrule"]
    for plat in sorted(d["platform"].unique()):
        for tp in sorted(d[d["platform"] == plat]["tp"].unique()):
            for tag, label in names:
                if (plat, tp, tag) not in m.index.droplevel("batch"):
                    continue
                cells = []
                for b in batches:
                    k = (plat, tp, tag, b)
                    if k not in m.index:
                        cells.append("--")
                    elif tag == "main":
                        cells.append(f"{m[k]:.2f}")
                    else:
                        cells.append(f"{m[k]:.2f} ({m[k] / m[(plat, tp, 'main', b)]:.2f}$\\times$)")
                lines.append(f"{tp} & {label} & " + " & ".join(cells) + r" \\")
            lines.append(r"\addlinespace")
    lines[-1] = r"\bottomrule"
    lines.append(r"\end{tabular}")
    with open(os.path.join(FIG, "tab_ablation.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("wrote tab_ablation.tex")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paper", help="paper folder; figures are copied to <paper>/figures")
    ap.add_argument("--strong-batch", type=int, default=32)
    ap.add_argument("--weak-per-gpu", type=int, default=8)
    a = ap.parse_args()
    all_df = load_bench(tags=None)
    main_df = all_df[all_df["tag"] == "main"]
    fig_allreduce(load_allreduce())
    h = main_df[main_df["platform"] == "h100"]
    fig_strong(h)
    fig_weak(h)
    fig_paths(all_df)
    fig_model()
    if os.path.exists(os.path.join(ROOT, "results", "model_predictions_matched_delta.csv")):
        fig_model("model_predictions_matched_delta")
    fig_model_error()
    ark = fig_overhead(all_df)
    if ark:
        print("custom all-reduce kernel:", ark)
    tab_ablation(all_df[all_df["platform"] == "h100"])
    if a.paper:
        dst = os.path.join(a.paper, "figures")
        os.makedirs(dst, exist_ok=True)
        for f in os.listdir(FIG):
            if f.endswith((".pdf", ".tex")):
                shutil.copy(os.path.join(FIG, f), dst)
        print("copied figures to", dst)


if __name__ == "__main__":
    main()
