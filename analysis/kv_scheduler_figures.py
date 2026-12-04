"""Build the paper's scheduler figures from the frozen research artifacts.

All plots share one style: the ACM template's sans font (Linux Biolinum) at
caption size, drawn at the exact column width so LaTeX never rescales them.
The dispatch diagram is TikZ in the paper source (kvreuse.tex); the decision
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


def examples(root, path):
    """Fig. 1: stay or move on two recorded agent turns."""
    timing = read(root / "openhands_final/timing.json")
    dvc = next(r for r in timing["rows"] if r["id"] == "1293/4")
    dp = next(r for r in read(root / "openhands_final/panel.json")["rows"] if r["id"] == dvc["id"])
    issue = "pydantic__pydantic-6283"
    py = next(r for r in read(root / "four_arm/results.json")["issues"] if r["issue"] == issue)
    pp = next(r for r in read(root / "four_arm/decisions.json")["rows"] if r["issue"] == issue)
    assert dvc["issue"] == "iterative__dvc-4961" and dp["native"] == 0
    assert pp["donor_worker"] == 0 and pp["native"]["worker"] == 1
    cases = [
        ("DVC 4961", [s["prefix"] for s in dp["states"]],
         [dvc["arm_ms"][a] for a in ("A_plus", "fallback")]),
        ("Pydantic 6283", list(reversed(pp["prefixes"])),
         [mean(py["ms_by_mapping"][a]) for a in ("A_plus", "B")]),
    ]
    fig, axes = plt.subplots(2, 1, figsize=(COLUMN, 1.42), sharex=True,
                             gridspec_kw={"hspace": .75})
    for ax, (name, prefixes, times) in zip(axes, cases, strict=True):
        best = min(times)
        winner = "staying" if times[0] < times[1] else "moving"
        labels = [f"Stay: ordinary, {prefixes[0]:,}-token prefix",
                  f"Move: verify, {prefixes[1]:,}-token prefix"]
        for y, (ms, label) in enumerate(zip(times, labels, strict=True)):
            ax.barh(y, ms, height=.62, color=TEAL if ms == best else LIGHTGREY)
            ax.text(ms + 1.5, y, f"{ms:.2f}", va="center", fontsize=7.5,
                    weight="bold" if ms == best else "normal")
        ax.set_yticks([0, 1], labels)
        ax.set_ylim(1.55, -.55)
        ax.tick_params(axis="y", length=0, pad=3)
        ax.spines["left"].set_visible(False)
        ax.set_title(f"{name}: {winner} saves {abs(times[0] - times[1]):.2f} ms",
                     loc="left", fontsize=8, weight="bold", pad=3)
    axes[-1].set_xlim(0, 125)
    axes[-1].set_xticks([0, 25, 50, 75, 100, 125])
    axes[-1].set_xlabel("Measured prefill (ms)", labelpad=1)
    save(fig, path)


def threshold(root, path):
    """Fig. 3: the break-even line between moving and staying."""
    rows = read(root / "four_arm/decisions.json")["rows"]
    rec = next(r for r in rows if r["issue"] == "pydantic__pydantic-6283")
    penalty = rec["ordinary_ms"][rec["donor_worker"]] - min(rec["ordinary_ms"])
    gain = rec["text_gain"]
    fig, ax = plt.subplots(figsize=(COLUMN, 1.72))
    ax.fill_between([0, 60], [0, 60], 60, color=LIGHT, lw=0)
    ax.fill_between([0, 60], 0, [0, 60], color=PALE, lw=0)
    ax.plot([0, 60], [0, 60], c=GREY, lw=.9)
    ax.text(44, 39, "break-even $g_w = d_w$", rotation=30, color=GREY, fontsize=7.5,
            ha="center", va="top", rotation_mode="anchor")
    ax.plot(penalty, gain, "o", ms=5, color=TEAL, zorder=3)
    ax.annotate(f"Pydantic 6283 ({penalty:.2f}, {gain:.2f})",
                xy=(penalty, gain), xytext=(14, 52), fontsize=7.5, va="center",
                arrowprops=dict(arrowstyle="-", color=GREY, lw=.6))
    ax.text(3, 28, "Verify on the donor\ncan win", color=TEAL, weight="bold", fontsize=7.5)
    ax.text(57, 6, "Staying on the prefix\ncosts less", color=RUST, weight="bold",
            fontsize=7.5, ha="right")
    ax.set(xlim=(0, 60), ylim=(0, 60), xticks=[0, 20, 40, 60], yticks=[0, 20, 40, 60],
           xlabel="Cost of giving up the prefix, $d_w$ (ms)",
           ylabel="Local verifier saving, $g_w$ (ms)")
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
    """Fig. 4: forecast error improves, placement regret does not."""
    models = read(root / "overnight_residency/natural-count-primary.json")["groups"]
    fig, axes = plt.subplots(1, 2, figsize=(COLUMN, 1.12), sharey=True,
                             gridspec_kw={"wspace": .35})
    for ax, metric, title, end, ticks, unit in [
        (axes[0], "donor_error", "Donor forecast error", 74, [0, 30, 60], "rows / donor"),
        (axes[1], "regret", "Placement regret", 9.4, [0, 4, 8], "rows / request"),
    ]:
        for y, model, color in [(0, "metadata", "#81969c"), (1, "history", TEAL)]:
            value = models[model][metric]["rows"]["mean"]
            ax.barh(y, value, color=color, height=.55)
            ax.text(value + end * .02, y, f"{value:.2f}", va="center", fontsize=7.5)
        ax.set(ylim=(1.5, -.5), xlim=(0, end), xticks=ticks)
        ax.set_xlabel(unit, labelpad=1)
        ax.set_title(title, fontsize=8, weight="bold", pad=3, loc="left")
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0, pad=3)
    axes[0].set_yticks([0, 1], ["Context", "+ history"])
    save(fig, path)


def hardware(root, path):
    """Fig. 7: where the GPU time goes for the Pydantic request."""
    prof = read(root / "four_arm/profile-results.json")["arms"]
    modes = ["router_ordinary", "donor_ordinary", "joint_verify"]
    phases = [("upper", "Upper layers", TEAL), ("lower", "Early layers", "#9bb3c3"),
              ("other", "Other kernels", "#d59760")]
    fig, ax = plt.subplots(figsize=(COLUMN, 1.3))
    for i, mode in enumerate(modes):
        r = prof[mode]
        phase = r["phase_kernel_ms"]
        start = 0
        for key, label, color in phases:
            value = phase[key] if key != "other" else sum(
                v for k, v in phase.items() if k not in ("upper", "lower"))
            ax.barh(i, value, left=start, height=.58, color=color,
                    label=label if i == 0 else None)
            if key == "upper":
                ax.text(value / 2, i, f"{value:.2f}", va="center", ha="center",
                        color="white", weight="bold", fontsize=7.5)
            start += value
        assert abs(start - r["mean_kernel_ms"]) < 1e-6
        ax.text(start + 1.5, i, f"{start:.1f} total", va="center", fontsize=7.5, color=GREY)
    ax.set_yticks([0, 1, 2], ["Native, ordinary", "Donor, ordinary", "Donor, verified"])
    ax.set(xlim=(0, 128), ylim=(2.5, -.5), xticks=[0, 25, 50, 75, 100, 125],
           xlabel="Summed GPU kernel time (ms)")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=3)
    ax.legend(loc="lower center", bbox_to_anchor=(.45, 1.0), ncol=3, frameon=False,
              handlelength=.9, columnspacing=1, handletextpad=.4, borderaxespad=.1)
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
    for name, draw in [("examples", examples), ("threshold", threshold), ("workloads", workload),
                       ("kernels", hardware), ("history", history)]:
        draw(args.results, args.output_dir / f"scheduler_{name}.pdf")
    transitions_table(args.results, args.output_dir / "scheduler_transitions.tex")


if __name__ == "__main__":
    main()
