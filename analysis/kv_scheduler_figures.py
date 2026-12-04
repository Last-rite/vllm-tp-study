"""Build the paper's scheduler figures from the frozen research artifacts.

All plots share one style: the ACM template's sans font (Linux Biolinum) at
caption size, drawn at the exact column width so LaTeX never rescales them.
The dispatch diagram is TikZ (paper/figures/scheduler_dispatch.tex); the decision
summary is emitted as a LaTeX table (scheduler_transitions.tex).
"""
import argparse
import shutil
import subprocess
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

from kv_paper_review_sensitivity import contracts
from kv_scheduler_paper_figure import agent_pairs, contract_pairs, read

INK = "#1e3039"
TEAL = "#176b68"
RUST = "#a74723"
GREY = "#64737a"
LIGHTGREY = "#a4afb3"
LIGHT = "#e9f3f1"
PALE = "#f5ebe5"

COLUMN = 3.33  # acmart sigplan \columnwidth in inches
FONT_DIRS = ["/usr/share/fonts/opentype/linux-libertine",
             "/usr/share/texlive/texmf-dist/fonts/opentype/public/libertine"]


def style():
    """Match the paper: Linux Biolinum at caption size, thin lines, no chart junk."""
    for folder in map(Path, FONT_DIRS):
        if folder.is_dir():
            for path in folder.glob("Lin*.otf"):
                font_manager.fontManager.addfont(str(path))
    names = {f.name for f in font_manager.fontManager.ttflist}
    sans = "Linux Biolinum O" if "Linux Biolinum O" in names else "DejaVu Sans"
    serif = "Linux Libertine O" if "Linux Libertine O" in names else "DejaVu Serif"
    plt.rcParams.update({
        "font.family": sans, "font.size": 8.5, "axes.labelsize": 8.5,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
        "mathtext.fontset": "custom", "mathtext.rm": serif,
        "mathtext.it": f"{serif}:italic", "mathtext.bf": f"{serif}:bold",
        "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": GREY,
        "xtick.color": INK, "ytick.color": INK, "axes.linewidth": .6,
        "xtick.major.width": .6, "ytick.major.width": .6,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "axes.spines.top": False, "axes.spines.right": False,
        "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": .015,
    })


def save(fig, path):
    """Save, then re-embed fonts with Ghostscript when available.

    Matplotlib writes CFF-flavoured OpenType fonts (Libertine/Biolinum) as Type 42,
    which pdffonts and some publication checkers flag as a type mismatch. A
    pdfwrite pass re-embeds them as proper CFF (CID Type 0C) subsets.
    """
    path = Path(path)
    fig.savefig(path, metadata={"CreationDate": None})
    plt.close(fig)
    if shutil.which("gs"):
        tmp = path.with_suffix(".gs.pdf")
        subprocess.run(["gs", "-q", "-dNOPAUSE", "-dBATCH", "-dSAFER", "-sDEVICE=pdfwrite",
                        "-dCompatibilityLevel=1.5", "-dEmbedAllFonts=true",
                        f"-sOutputFile={tmp}", str(path)], check=True)
        tmp.replace(path)


def decisions(root, path):
    """Fig. 1: what moving saved on every timed agent stay/move decision.

    Each point is one OpenHands turn where both staying (ordinary prefill on the
    native replica) and moving (verified prefill on the donor replica) were timed on
    both H100s: the 23 Joint-vs-Fallback stays (census) and the 24 sampled shared
    moves. Left: against the exact-prefix tokens the move gives up. Right: against
    the donor rows that passed verification.
    """
    timing = read(root / "openhands_final/timing.json")
    panel = {r["id"]: r for r in read(root / "openhands_final/panel.json")["rows"]}
    pts = []
    for r in timing["rows"]:
        q = panel[r["id"]]
        pre = [s["prefix"] for s in q["states"]]
        if r["stratum"] == "stay":
            move, benefit = r["actions"]["fallback"], -r["comparisons"]["fallback"]["saving"]
        elif r["stratum"] == "shared_move":
            move, benefit = r["actions"]["B"], r["comparisons"]["A_plus"]["saving"]
        else:
            continue
        assert move % 2 == 1 and move // 2 != q["native"]
        pts.append((pre[q["native"]] - pre[move // 2], r["accepted"][str(move)], benefit))
    assert len(pts) == 47
    fig, axes = plt.subplots(1, 2, figsize=(COLUMN, 1.75), sharey=True,
                             gridspec_kw={"wspace": .12})
    for ax, idx, label in [(axes[0], 0, "Prefix given up (tokens)"),
                           (axes[1], 1, "Accepted donor rows")]:
        ax.axhline(0, color=GREY, lw=.6)
        for p in pts:
            ax.plot(p[idx], p[2], "o" if p[2] > 0 else "D", ms=3.2, alpha=.85,
                    color=TEAL if p[2] > 0 else RUST, mec="none")
        ax.set_xlabel(label, labelpad=1)
    axes[0].axvline(2048, color=INK, lw=.7, ls=(0, (3, 2)))
    axes[0].text(2250, 110, "donor\nlength", fontsize=7.5, va="top", color=INK)
    axes[0].set(xlim=(-200, 8000), xticks=[0, 2000, 4000, 6000, 8000],
                xticklabels=["0", "2K", "4K", "6K", "8K"])
    axes[1].set(xlim=(0, 2100), xticks=[0, 500, 1000, 1500, 2000],
                xticklabels=["0", "500", "1K", "1.5K", "2K"])
    axes[0].set_ylabel("Moving saved (ms)", labelpad=1)
    axes[0].set_ylim(-360, 130)
    save(fig, path)


def workload(root, path):
    """Fig. 5: placement effect per admitted arrival, with intervals."""
    contract = read(root / "contract_census/results.json")["effects"]["A_plus-B"]["saved_ms"]
    oh = read(root / "openhands_final/timing.json")
    qa = read(root / "quality_validation/validation-inference.json")
    q = qa["by_span"]["2048"]["effects"]["A_plus_to_B"]["saved_ms"]
    audit = contracts(root)
    rows = [("Contracts, raw", contract["mean"], contract["contract95"], 2),
            ("Contracts, gap removed", audit["standardized"], audit["contract95"], 2),
            ("OpenHands", oh["all_arrival_saved_ms"]["A_plus"], oh["secondary_sampling95_ms"], 3),
            ("QuALITY", q["mean"], q["article95"], 2)]
    fig, ax = plt.subplots(figsize=(COLUMN, 1.45))
    ax.axvline(0, color=GREY, lw=.7, ls=(0, (3, 2)))
    for i, (_, effect, (lo, hi), digits) in enumerate(rows):
        col = TEAL if effect > 0 else RUST
        ax.errorbar(effect, i, xerr=[[effect - lo], [hi - effect]],
                    marker="o" if effect > 0 else "D", ms=4, capsize=2.5,
                    color=col, lw=1, capthick=1)
        ax.text(max(hi, 0) + .12, i, f"{effect:+.{digits}f}", va="center",
                color=col, fontsize=7.5, weight="bold")
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.set(xlim=(-2, 4.4), ylim=(len(rows) - .5, -.5), xticks=[-2, -1, 0, 1, 2, 3, 4],
           xlabel="GPU prefill saved per admitted arrival (ms)")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=3)
    save(fig, path)


def history(root, path):
    """Fig. 4: forecast error improves, placement regret does not.

    Classic systems-paper bar style: two panels (one per metric, since units
    differ), black-outlined bars, hatching for the history model, 95% family
    bootstrap intervals as capped error bars, and a shared legend on top.
    """
    models = read(root / "overnight_residency/natural-count-primary.json")["groups"]
    variants = [("metadata", "Context features", "#c9d3d6", None),
                ("history", "+ last failed fraction", TEAL, "////")]
    fig, axes = plt.subplots(1, 2, figsize=(COLUMN, 1.75), gridspec_kw={"wspace": .45})
    for ax, metric, title, top, ticks in [
        (axes[0], "donor_error", "(a) Forecast error\n(rows per donor)", 80, [0, 20, 40, 60, 80]),
        (axes[1], "regret", "(b) Placement regret\n(rows per request)", 15, [0, 5, 10, 15]),
    ]:
        for x, (model, label, color, hatch) in enumerate(variants):
            r = models[model][metric]["rows"]
            lo, hi = r["family_bootstrap_95"]
            ax.bar(x, r["mean"], width=.62, color=color, edgecolor=INK, linewidth=.7,
                   hatch=hatch, label=label, zorder=2)
            ax.errorbar(x, r["mean"], yerr=[[r["mean"] - lo], [hi - r["mean"]]], fmt="none",
                        ecolor=INK, elinewidth=.8, capsize=2.5, capthick=.8, zorder=3)
            ax.text(x, hi + top * .03, f"{r['mean']:.2f}", ha="center", va="bottom",
                    fontsize=7.5, color=INK)
        ax.set(xlim=(-.6, 1.6), ylim=(0, top), yticks=ticks, xticks=[])
        ax.set_xlabel(title, fontsize=8, labelpad=3)
        for side in ("top", "right"):
            ax.spines[side].set_visible(True)
        ax.tick_params(axis="y", direction="in", length=2.5)
        ax.yaxis.grid(True, color="#d9dee0", lw=.5, zorder=0)
        ax.set_axisbelow(True)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(.5, 1.06), ncol=2,
               frameon=False, handlelength=1.6, handleheight=.9, columnspacing=1.4)
    save(fig, path)


def transitions_table(root, path):
    """Table: which decisions paid, as booktabs rows (replaces the old dot figure)."""
    groups = contract_pairs(root) + agent_pairs(root)
    assert [len(v) for v in groups] == [53, 181, 23, 6, 24]
    wins = [sum(t > 0 for t in values) for values in groups]
    assert wins == [51, 119, 22, 2, 23]
    rows = [("ContractNLI", "Unlock sole donor", "Donor, ordinary"),
            ("", "Switch donors", "Local"),
            ("OpenHands", "Keep native prefix", "Fallback"),
            ("", "Switch donors", "Fallback"),
            ("", "Unlock sole donor", "Local")]
    out = ["% Generated by analysis/kv_scheduler_figures.py; do not edit by hand.",
           r"\begin{tabular}{@{}llrr@{}}", r"\toprule",
           r"Joint decision & Against & ms saved & Faster \\", r"\midrule"]
    for i, ((work, decision, against), values) in enumerate(zip(rows, groups, strict=True)):
        delta = mean(values)
        value = f"{delta:+.2f}".replace("-", "$-$")
        if delta > 0:
            value = rf"\textbf{{{value}}}"
        if work:
            if i:
                out.append(r"\addlinespace")
            out.append(rf"\multicolumn{{4}}{{@{{}}l}}{{\emph{{{work}}}}} \\")
        out.append(rf"\quad {decision} & {against} & {value} & "
                   f"{wins[i]}/{len(values)} \\\\")
    out += [r"\bottomrule", r"\end{tabular}", ""]
    Path(path).write_text("\n".join(out))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, help="research checkout's results/kv directory")
    parser.add_argument("--output-dir", type=Path, default=Path("paper/figures"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    style()
    for name, draw in [("decisions", decisions), ("workloads", workload),
                       ("history", history)]:
        draw(args.results, args.output_dir / f"scheduler_{name}.pdf")
    transitions_table(args.results, args.output_dir / "scheduler_transitions.tex")


if __name__ == "__main__":
    main()
