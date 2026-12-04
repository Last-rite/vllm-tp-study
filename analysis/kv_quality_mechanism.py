"""Compare the observed donor changes and plot their contribution across workloads."""

from collections import defaultdict
from pathlib import Path
from statistics import mean, median

import numpy as np

from analysis.kv_cache_residency import read
from analysis.kv_contract_four_arm import PUB, QUALITY, SIZES
from analysis.kv_contract_validation_report import interval
from analysis.kv_long_agent_external import keep
from analysis.kv_overnight_screen import fingerprint, private_rows


def decompose(root):
    frame = private_rows(root / "request-index.json.gz")
    decisions = private_rows(root / "decisions.json.gz")
    panel = read(root / "service-panel.json")
    cards = sorted(read(root / "service-raw.json")["cards"], key=lambda c: c["rank"])
    docs = {d: i for i, d in enumerate(sorted({r["doc"] for r in frame}))}
    doc_counts = np.bincount([docs[r["doc"]] for r in frame])
    draws = np.random.default_rng(41173).integers(0, len(docs), (5000, len(docs)))
    pop, sample, members = defaultdict(list), defaultdict(list), defaultdict(list)

    def transition(t):
        a, b = t["choices"]["A_plus"], t["choices"]["B"]
        return "same" if a == b else f"{a % 2}to{b % 2}"

    for t in decisions:
        if t["n"] == 2048:
            r = frame[t["i"]]
            pop[t["group"]].append(docs[r["doc"]])
            members[t["group"]].append(r)
    donor_rows = []
    for t, left, right in zip(
        panel["tasks"], cards[0]["rows"], cards[1]["rows"], strict=True
    ):
        if t["n"] != 2048:
            continue
        i = t["i"]
        assert left["i"] == right["i"] == i
        a, b = (t["choices"][k] for k in ("A_plus", "B"))
        gain = mean(
            median(c["ms"][str(a)]) - median(c["ms"][str(b)]) for c in (left, right)
        )
        rec = dict(i=i, doc=docs[frame[i]["doc"]], kind=transition(t), gain=gain)
        sample[t["group"]].append(rec)
        if rec["kind"] == "1to1":
            counts = [
                [c["quality"][str(w // 2)]["accepted"] for w in (a, b)]
                for c in (left, right)
            ]
            donor_rows.append(
                dict(
                    i=i,
                    stratum=t["group"],
                    accepted_by_card=counts,
                    delta_rows=mean(y - x for x, y in counts),
                    saved_ms=gain,
                    exact_prefix_Aplus=t["pre"][a // 2],
                    exact_prefix_B=t["pre"][b // 2],
                )
            )
    for g, pool in members.items():
        k = len(sample[g])
        expected = sorted(
            pool, key=lambda r: fingerprint("contract-four-panel-1", 2048, r["id"])
        )[:k]
        assert {r["i"] for r in expected} == {r["i"] for r in sample[g]}
    figure = {}
    official = read(root / "results.json")["by_span"]["2048"]
    for kind, key in (("0to1", "0_to_1"), ("1to1", "1_to_1")):
        v = interval(
            sample,
            pop,
            draws,
            doc_counts,
            lambda r: r["gain"] if r["kind"] == kind else 0.0,
        )
        mechanism = official["mechanism"][f"A_plus_to_B/{key}"]
        assert np.isclose(v["mean"], mechanism["contribution_ms_per_arrival"])
        figure[kind] = dict(
            ms=v["mean"],
            document95=v["contract95"],
            sampling95=v["sampling95"],
            count=mechanism["changed"],
            arrivals=len(frame),
        )
    categories = defaultdict(list)
    for r in donor_rows:
        k = (
            "more"
            if r["delta_rows"] > 0
            else "fewer"
            if r["delta_rows"] < 0
            else "equal"
        )
        categories[k].append(r)
    summary = {
        k: dict(
            sample=len(rs),
            faster=sum(r["saved_ms"] > 0 for r in rs),
            mean_saved_ms=mean(r["saved_ms"] for r in rs),
            median_delta_rows=median(r["delta_rows"] for r in rs),
        )
        for k, rs in categories.items()
    }
    return dict(
        contributions=figure, donor_acceptance=summary, donor_switches=donor_rows
    )


def plot(data, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.6, 3.5), layout="constrained")
    for offset, kind, color, marker, label in (
        (-0.14, "0to1", "#1a6292", "o", "Ordinary → verification"),
        (0.14, "1to1", "#c35d16", "s", "Verification → verification"),
    ):
        for j, (name, result) in enumerate(data.items()):
            p = result["contributions"][kind]
            x = p["ms"]
            lo, hi = p["document95"]
            ax.hlines(j + offset, lo, hi, color=color, linewidth=2)
            ax.scatter(
                x,
                j + offset,
                s=48,
                marker=marker,
                color=color,
                label=label if j == 0 else None,
                zorder=3,
            )
    ax.set_yticks([0, 1], list(data))
    ax.set_ylim(1.55, -0.5)
    ax.axvline(0, ls="--", lw=1, color="0.45")
    ax.grid(axis="x", alpha=0.2)
    ax.set_xlabel("Mean prefill time saved per incoming request (ms)")
    ax.set_title(
        "What changes when placement can use both workers’ donor information?",
        fontsize=12,
    )
    ax.legend(loc="lower right", fontsize=9, frameon=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def unlock_geometry(root):
    """Descriptive medians of the timed ordinary-to-verification switches."""
    frame = private_rows(root / "request-index.json.gz")
    panel = read(root / "service-panel.json")["tasks"]
    cards = sorted(read(root / "service-raw.json")["cards"], key=lambda c: c["rank"])
    observations = defaultdict(list)
    for t, c0, c1 in zip(panel, cards[0]["rows"], cards[1]["rows"], strict=True):
        a, b = (t["choices"][k] for k in ("A_plus", "B"))
        if t["n"] != 2048 or a % 2 or not b % 2:
            continue
        f = frame[t["i"]]
        ac = [c["quality"][str(b // 2)]["accepted"] for c in (c0, c1)]
        assert c0["i"] == c1["i"] == t["i"] and ac[0] == ac[1]
        for k, v in dict(
            prompt_tokens=f["length"],
            span_share=2048 / f["length"],
            accepted_rows=ac[0],
            accepted_share=ac[0] / f["length"],
            suffix_tokens=f["length"] - f["start"] - 2048,
        ).items():
            observations[k].append(v)
    return {k: median(v) for k, v in observations.items()}


if __name__ == "__main__":
    assert QUALITY and SIZES == (2048,)
    data = {
        k: decompose(p)
        for k, p in (
            ("ContractNLI", PUB.parent / "contract_validation"),
            ("QuALITY", PUB),
        )
    }
    keep(PUB / "cross-workload-mechanism.json", data)
    keep(
        PUB / "switch-geometry.json",
        {
            "ContractNLI": unlock_geometry(PUB.parent / "contract_validation"),
            "QuALITY": unlock_geometry(PUB),
        },
    )
    plot(data, Path("docs/figures/kv-heldout-donor-placement.png"))
