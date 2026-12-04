"""Build the paper's scheduler figures from the frozen research artifacts."""
import argparse
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle

from kv_paper_review_sensitivity import contracts
from kv_scheduler_paper_figure import read, transitions

INK = "#1e3039"
TEAL = "#176b68"
RUST = "#a74723"
GREY = "#64737a"
LIGHT = "#e9f3f1"
PALE = "#f5ebe5"


def canvas(width, height):
    fig = plt.figure(figsize=(width, height))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    return fig, ax


def save(fig, path):
    fig.savefig(path, metadata={"CreationDate": None})
    plt.close(fig)


def note(ax, x, y, label, **opts):
    ax.text(x, y, label, color=opts.pop("color", INK), va="center", **opts)


def arrow(ax, start, end, color=INK):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=10,
                                 lw=1.25, color=color, shrinkA=0, shrinkB=0))


def dispatch(path):
    fig, ax = canvas(7, 2.05)
    for x, width, title in [(0.005, .26, "1   Read cache state"),
                            (.31, .382, "2   Score feasible actions"),
                            (.738, .257, "3   Run one action")]:
        ax.add_patch(Rectangle((x, .25), width, .64, facecolor="#f7f9f9",
                               edgecolor="#9aa9aa", lw=.8))
        note(ax, x+.014, .80, title, weight="bold", fontsize=10)
    note(ax, .019, .62, "On each replica")
    note(ax, .019, .49, "Exact prefix length")
    note(ax, .019, .36, "Eligible donor + context")
    for x, label in [(.325, "Replica"), (.446, "Ordinary"), (.563, "Verify*")]:
        note(ax, x, .62, label, weight="bold")
    for y, w in [(.48, 0), (.34, 1)]:
        note(ax, .325, y, f"GPU {w}")
        note(ax, .46, y, f"$d_{w}$")
        note(ax, .563, y, f"$d_{w}-g_{w}$")
    note(ax, .752, .62, "Choose lowest score.")
    note(ax, .752, .49, "Send prompt and mode")
    note(ax, .752, .36, "to the chosen replica.")
    arrow(ax, (.267, .55), (.306, .55))
    arrow(ax, (.694, .55), (.734, .55))
    ax.plot([.87, .87, .14], [.24, .08, .08], ls="--", lw=1.1, color=TEAL)
    arrow(ax, (.14, .08), (.14, .24), TEAL)
    ax.text(.51, .08, "Completed verification updates this donor for later arrivals",
            va="center", ha="center", color=TEAL, backgroundcolor="white", fontsize=8.6)
    save(fig, path)


def examples(root, path):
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
    fig, ax = canvas(3.34, 2.37)
    for (name, prefixes, times), top in zip(cases, [.90, .43], strict=True):
        saving = abs(times[0] - times[1])
        winner = "Stay" if times[0] < times[1] else "Move"
        note(ax, .01, top, name, weight="bold", fontsize=10)
        note(ax, .985, top, f"{winner} saves {saving:.2f} ms", ha="right", weight="bold",
             color=TEAL, fontsize=9)
        for i, (prefix, ms) in enumerate(zip(prefixes, times, strict=True)):
            y = top-.145-.133*i
            note(ax, .01, y, "Ordinary" if i == 0 else "Verify")
            note(ax, .21, y, f"{prefix:,} prefix", fontsize=8.5)
            ax.add_patch(Rectangle((.466, y-.033), ms/120*.32, .066,
                                   facecolor=TEAL if ms == min(times) else "#a4afb3"))
            note(ax, .985, y, f"{ms:.2f} ms", ha="right")
    ax.axhline(.506, color="#bcc7c9", lw=.7)
    save(fig, path)


def threshold(root, path):
    rows = read(root / "four_arm/decisions.json")["rows"]
    rec = next(r for r in rows if r["issue"] == "pydantic__pydantic-6283")
    penalty = rec["ordinary_ms"][rec["donor_worker"]] - min(rec["ordinary_ms"])
    gain = rec["text_gain"]
    fig, ax = plt.subplots(figsize=(3.34, 2.50))
    fig.subplots_adjust(left=.164, bottom=.205, right=.968, top=.965)
    ax.fill_between([0, 60], [0, 60], 60, color=LIGHT)
    ax.fill_between([0, 60], 0, [0, 60], color=PALE)
    ax.plot([0, 60], [0, 60], c=GREY, lw=1.1)
    ax.plot(penalty, gain, "o", ms=6, color=TEAL)
    ax.annotate(f"Pydantic 6283\n({penalty:.2f}, {gain:.2f})",
                xy=(penalty, gain), xytext=(15, 48), fontsize=8.5, va="center",
                arrowprops=dict(arrowstyle="-", color=GREY, lw=.8))
    ax.text(2, 30, "Verify can win", color=TEAL, weight="bold", fontsize=8.5)
    ax.text(24, 8, "Ordinary costs less", color=RUST, weight="bold", fontsize=8.5)
    ax.set(xlim=(0, 60), ylim=(0, 60), xticks=[0, 20, 40, 60], yticks=[0, 20, 40, 60],
           xlabel="Cost of giving up the prefix, $d_w$ (ms)",
           ylabel="Local verifier saving, $g_w$ (ms)")
    ax.spines[["top", "right"]].set_visible(False)
    save(fig, path)


def workload(root, path):
    contract = read(root / "contract_census/results.json")["effects"]["A_plus-B"]["saved_ms"]
    oh = read(root / "openhands_final/timing.json")
    qa = read(root / "quality_validation/validation-inference.json")
    q = qa["by_span"]["2048"]["effects"]["A_plus_to_B"]["saved_ms"]
    audit = contracts(root)
    rows = [(contract["mean"], contract["contract95"]),
            (audit["standardized"], audit["contract95"]),
            (oh["all_arrival_saved_ms"]["A_plus"], oh["secondary_sampling95_ms"]),
            (q["mean"], q["article95"])]
    fig = plt.figure(figsize=(3.34, 2.00))
    ax = fig.add_axes([.375, .25, .60, .73])
    ax.axvline(0, color=GREY, lw=.9, ls="--")
    for i, (effect, (lo, hi)) in enumerate(rows):
        col = TEAL if effect > 0 else RUST
        ax.errorbar(effect, i, xerr=[[effect-lo], [hi-effect]], marker="o" if effect>0 else "D",
                    ms=4.5, capsize=3.5, color=col, lw=1.3)
        ax.annotate(f"{effect:+.3f}" if i==2 else f"{effect:+.2f}", (effect,i),
                    xytext=(0,7), textcoords="offset points", ha="center", color=col,
                    fontsize=8.5, weight="bold")
    ax.set(xlim=(-2,4), ylim=(3.46,-.68), yticks=[0,1,2,3],
           yticklabels=["Contracts: raw","Gap removed","OpenHands","QuALITY"], xticks=[-2,0,2,4],
           xlabel="GPU prefill saved per arrival (ms)")
    ax.spines[["top","right","left"]].set_visible(False)
    ax.tick_params(axis="y",length=0)
    save(fig,path)


def history(root, path):
    record = read(root / "overnight_residency/natural-count-primary.json")
    models = record["groups"]
    fig = plt.figure(figsize=(3.34, 1.72))
    for left, metric, title, end, ticks in [
        (.195, "donor_error", "Donor forecast error", 74, [0, 30, 60]),
        (.65, "regret", "Placement regret", 9.4, [0, 4, 8]),
    ]:
        ax = fig.add_axes([left, .31, .28, .48])
        for y, model, color in [(0, "metadata", "#81969c"), (1, "history", TEAL)]:
            value = models[model][metric]["rows"]["mean"]
            ax.barh(y, value, color=color, height=.43)
            ax.annotate(f"{value:.2f}", (value, y), xytext=(2, 0), textcoords="offset points",
                        va="center", fontsize=8.2)
        labels = ["Context", "+ history"] if metric == "donor_error" else ["", ""]
        ax.set(ylim=(1.45, -.5), xlim=(0, end), yticks=[0, 1], yticklabels=labels,
               xticks=ticks, xlabel="Rows / donor" if metric == "donor_error" else "Rows / request")
        ax.set_title(title, fontsize=9, pad=5)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0, pad=3)
    save(fig, path)


def hardware(root, path):
    prof = read(root / "four_arm/profile-results.json")["arms"]
    modes = ["router_ordinary", "donor_ordinary", "joint_verify"]
    phases = [("upper", "Upper layers", TEAL), ("lower", "Early layers", "#9bb3c3"),
              ("other", "Other kernels", "#d59760")]
    fig = plt.figure(figsize=(3.34, 2.00))
    ax = fig.add_axes([.31,.29,.67,.57])
    for i, mode in enumerate(modes):
        r = prof[mode]
        phase = r["phase_kernel_ms"]
        start = 0
        for key, label, color in phases:
            value = phase[key] if key != "other" else sum(v for k,v in phase.items() if k not in ("upper","lower"))
            ax.barh(i, value, left=start, height=.51, color=color,
                    label=label if i == 0 else None)
            if key=="upper":
                ax.text(value/2,i,f"{value:.2f}",va="center",ha="center",color="white",weight="bold")
            start += value
        assert abs(start-r["mean_kernel_ms"]) < 1e-6
    ax.set(xlim=(0,115),ylim=(2.5,-.54),xticks=[0,25,50,75,100],
           yticks=[0,1,2],yticklabels=["Native ordinary","Donor ordinary","Donor verified"],
           xlabel="Summed GPU kernel time (ms)")
    ax.spines[["top","right","left"]].set_visible(False)
    ax.tick_params(axis="y",length=0,pad=2)
    fig.legend(*ax.get_legend_handles_labels(),loc="upper center", ncol=3, frameon=False,
               fontsize=8, handlelength=.95,columnspacing=1,handletextpad=.45)
    save(fig,path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, help="research checkout's results/kv directory")
    parser.add_argument("--output-dir", type=Path, default=Path("paper/figures"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size":9,"axes.labelsize":9,"font.family":"DejaVu Sans",
                         "text.color":INK,"axes.labelcolor":INK,"xtick.color":INK,
                         "ytick.color":INK,"pdf.fonttype":42})
    dispatch(args.output_dir / "scheduler_dispatch.pdf")
    for name, draw in [("examples", examples), ("threshold", threshold), ("workloads", workload),
                       ("transitions", transitions), ("kernels", hardware), ("history", history)]:
        draw(args.results, args.output_dir / f"scheduler_{name}.pdf")


if __name__ == "__main__":
    main()
