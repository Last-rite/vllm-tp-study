#!/usr/bin/env python3
"""Figure for the KV-reuse part of the paper, from the frozen executor runs (no GPU).

  python3 analysis/kv_paper_figures.py            # writes paper/figures/kv_e3.pdf

(a) E3 (jobs 514937, 514570): time saved against the packed all-fresh baseline per episode and donor,
    against the upper-block rows removed, at the N42 tau and at the E1 tau.
(b) K6 service curve (job 514813): upper-block time minus each prompt's straight-line fit, against the
    active-row count, for the four prompts.
"""
import collections
import csv
import statistics as st
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
X = ROOT / "results/kv/executor"
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, MUTED = "#222222", "#6b6b6b"


def e3_points(path):
    cell = collections.defaultdict(list)
    for r in csv.DictReader(open(path)):
        cell[(r["request"], r["worker"])].append(r)
    pts = []
    for (q, w), rs in cell.items():
        if w not in ("A", "B"):
            continue
        base = cell[(q, "dense_packed")]
        n = int(rs[0]["n_tokens"])
        removed = n - int(rs[0]["active_rows"])
        saved = st.median(float(r["sparse_ms"]) for r in base) - st.median(float(r["sparse_ms"]) for r in rs)
        pts.append((removed, saved))
    return pts


def curve_resid(path):
    by = collections.defaultdict(lambda: collections.defaultdict(list))
    ntok = {}
    for r in csv.DictReader(open(path)):
        by[r["request"]][int(r["active_rows"])].append(float(r["upper_ms"]))
        ntok[r["request"]] = int(r["n_tokens"])
    out = []
    for q, d in sorted(by.items(), key=lambda kv: min(kv[1])):
        xs = sorted(d)
        m = [st.median(d[x]) for x in xs]
        mx, my = st.mean(xs), st.mean(m)
        sl = sum((x - mx) * (y - my) for x, y in zip(xs, m)) / sum((x - mx) ** 2 for x in xs)
        out.append((ntok[q], xs, [y - (my + sl * (x - mx)) for x, y in zip(xs, m)]))
    return out


def main():
    plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
                         "legend.fontsize": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED, "pdf.fonttype": 42})
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.1), gridspec_kw=dict(wspace=0.28))
    for path, color, label in ((next(X.glob("runs_e3-test-o0_*_514570.csv")), ORANGE, r"$\tau$=1.09e-3 (E1)"),
                               (next(X.glob("runs_e3-test-o0_*_514937.csv")), BLUE, r"$\tau$=5.35e-4 (N42)")):
        pts = e3_points(path)
        a.scatter([p[0] for p in pts], [p[1] for p in pts], s=9, color=color, alpha=0.55, linewidths=0, label=label)
    a.axhline(0, color=MUTED, lw=0.8)
    a.set_xlabel("upper-block rows removed by reuse")
    a.set_ylabel("time saved vs. all-fresh (ms)")
    a.set_title("(a) E3 on one H100, verifier in the clock", fontsize=8, color=INK)
    a.legend(frameon=False, loc="upper left", handletextpad=0.2, markerscale=1.5)
    a.grid(alpha=0.25, lw=0.5)
    for (n, xs, rs), color in zip(curve_resid(next(X.glob("runs_curve_*_514813.csv"))), (BLUE, ORANGE, AQUA, YELLOW)):
        b.plot(xs, rs, color=color, lw=0.9, label=f"{n}-token prompt")
    b.axhline(0, color=MUTED, lw=0.8)
    for x, lab in ((516, "513-520"), (576, "576"), (704, "704")):
        b.annotate(lab, xy=(x, 1.85 if x != 704 else 1.15), ha="center", fontsize=8, color=INK)
    b.set_xlabel("active rows in blocks 5-35")
    b.set_ylabel("upper-block time minus\nlinear fit (ms)")
    b.set_title("(b) service curve, four prompts", fontsize=8, color=INK)
    b.set_ylim(-2.45, 2.3)
    b.set_yticks([-1, 0, 1, 2])
    leg = b.legend(frameon=False, loc="lower center", ncol=2, handlelength=1.4, columnspacing=1.0, borderaxespad=0.1)
    for h in leg.get_lines():
        h.set_linewidth(2.0)
    b.grid(alpha=0.25, lw=0.5)
    for ax in (a, b):
        ax.spines[["top", "right"]].set_visible(False)
    out = ROOT / "paper/figures/kv_e3.pdf"
    fig.savefig(out, bbox_inches="tight")
    print("wrote", out)


if __name__ == "__main__":
    main()
