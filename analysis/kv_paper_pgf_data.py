"""Write the data tables behind the paper's pgfplots figures.

The figures themselves are TikZ/pgfplots sources in paper/figures/fig_*.tex, so they
use the paper's fonts and line widths. This script only extracts numbers from the
frozen research artifacts into small whitespace tables under paper/figures/data/.

  python analysis/kv_paper_pgf_data.py ../kv-research/results/kv

The research directory is results/kv of a checkout that contains 844c5ae
(kv/ian-fresh-time-routing) and the executor's cross-domain results (kv/executor,
7330346). Standard library only.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

PAPER = Path(__file__).resolve().parents[1] / "paper"


def read(path):
    return json.loads(Path(path).read_text())


def table(path, header, rows):
    lines = [" ".join(header)]
    for row in rows:
        lines.append(" ".join(f"{v:.6g}" if isinstance(v, float) else str(v) for v in row))
    path.write_text("\n".join(lines) + "\n")


def examples(root, out):
    """Fig. 1: two recorded agent turns, stay versus move."""
    timing = read(root / "openhands_final/timing.json")
    dvc = next(r for r in timing["rows"] if r["id"] == "1293/4")
    dp = next(r for r in read(root / "openhands_final/panel.json")["rows"] if r["id"] == "1293/4")
    issue = "pydantic__pydantic-6283"
    py = next(r for r in read(root / "four_arm/results.json")["issues"] if r["issue"] == issue)
    pp = next(r for r in read(root / "four_arm/decisions.json")["rows"] if r["issue"] == issue)
    assert dvc["issue"] == "iterative__dvc-4961" and dp["native"] == 0
    dpre = [s["prefix"] for s in dp["states"]]
    ppre = list(reversed(pp["prefixes"]))
    rows = [(1, "DVC", "stay", dpre[0], dvc["arm_ms"]["A_plus"]),
            (2, "DVC", "move", dpre[1], dvc["arm_ms"]["fallback"]),
            (4, "Pydantic", "stay", ppre[0], mean(py["ms_by_mapping"]["A_plus"])),
            (5, "Pydantic", "move", ppre[1], mean(py["ms_by_mapping"]["B"]))]
    best = {c: min(r[4] for r in rows if r[1] == c) for c in ("DVC", "Pydantic")}
    rows = [(*r, "win" if r[4] == best[r[1]] else "lose") for r in rows]
    table(out / "examples.dat", ["y", "case", "action", "prefix", "ms", "result"], rows)


def threshold(root, out):
    """Fig. 3: the integration-pilot decisions in the (d_w, g_w) plane."""
    rows = []
    for r in read(root / "four_arm/decisions.json")["rows"]:
        d = r["ordinary_ms"][r["donor_worker"]] - min(r["ordinary_ms"])
        rows.append((d, r["text_gain"], r["issue"].split("__")[1].replace("-", "")))
    table(out / "threshold.dat", ["d", "g", "issue"], rows)


def history(root, out):
    """Fig. 4: forecast error and placement regret, with family-bootstrap intervals."""
    g = read(root / "overnight_residency/natural-count-primary.json")["groups"]
    rows = []
    for y, model in [(1, "metadata"), (0, "history")]:
        for metric in ("donor_error", "regret"):
            v = g[model][metric]["rows"]
            lo, hi = v["family_bootstrap_95"]
            rows.append((metric, y, model, v["mean"], v["mean"] - lo, hi - v["mean"]))
    for metric in ("donor_error", "regret"):
        table(out / f"history_{metric}.dat", ["metric", "y", "model", "mean", "lo", "hi"],
              [r for r in rows if r[0] == metric])


def attempts(evidence, root, out):
    """Fig. 5: where OpenHands opportunity comes from."""
    s = read(evidence / "issue8/summary.json")["by_attempts"]
    groups = {"1": ["1"], "2": ["2"], "8--10": ["8", "9", "10"]}
    tot = {k: sum(v[k] for v in s.values()) for k in ("admitted_turns", "eligible_turns",
                                                       "changed_placements", "issues")}
    rows = []
    for i, (label, keys) in enumerate(groups.items()):
        agg = {k: sum(s[a][k] for a in keys) for k in tot}
        rows.append((i, label, 100 * agg["issues"] / tot["issues"],
                     100 * agg["admitted_turns"] / tot["admitted_turns"],
                     100 * agg["eligible_turns"] / tot["eligible_turns"],
                     100 * agg["changed_placements"] / tot["changed_placements"],
                     agg["issues"], agg["admitted_turns"], agg["eligible_turns"],
                     agg["changed_placements"]))
    table(out / "attempts_share.dat",
          ["x", "group", "issues", "turns", "eligible", "moves", "nissues", "nturns",
           "neligible", "nmoves"], rows)
    sc = read(root / "openhands_long/scenarios.json")
    small = sum(s[a]["changed_placements"] for a in ("1", "2"))
    small_n = sum(s[a]["admitted_turns"] for a in ("1", "2"))
    rate = [("Primary,all", 1000 * tot["changed_placements"] / tot["admitted_turns"], 12),
            ("Primary,1--2", 1000 * small / small_n, 12),
            ("Two,attempts", sc["two_attempts/12288"]["per_1000_admitted"]["A_plus!=B"], 12),
            ("First,attempt", 0.0, 12),
            ("Two,attempts", sc["two_attempts/24576"]["per_1000_admitted"]["A_plus!=B"], 24),
            ("First,attempt", sc["first_attempt/24576"]["per_1000_admitted"]["A_plus!=B"], 24)]
    assert sc["first_attempt/12288"]["donor_eligible"] == 0
    table(out / "attempts_rate.dat", ["y", "label", "rate", "limit"],
          [(len(rate) - 1 - i, name, r, lim) for i, (name, r, lim) in enumerate(rate)])


def workloads(evidence, root, out):
    """Fig. 6: placement effect per arrival and the contract decomposition."""
    c = read(root / "contract_census/results.json")["effects"]["A_plus-B"]["saved_ms"]
    oh = read(root / "openhands_final/timing.json")
    q = read(root / "quality_validation/validation-inference.json")
    q = q["by_span"]["2048"]["effects"]["A_plus_to_B"]["saved_ms"]
    dec = read(evidence / "issue7/decomposition.json")["contracts"]
    rows = [(3, "Contracts,raw", c["mean"], *c["contract95"]),
            (2, "Contracts,gap removed", dec["standardized"], *dec["contract95"]),
            (1, "OpenHands", oh["all_arrival_saved_ms"]["A_plus"], *oh["secondary_sampling95_ms"]),
            (0, "QuALITY", q["mean"], *q["article95"])]
    table(out / "workloads.dat", ["y", "name", "mean", "lo", "hi", "labx"],
          [(y, n.replace(" ", "~"), m, m - lo, hi - m, hi)
           for y, n, m, lo, hi in rows])
    parts = [("gap", dec["gap_per_arrival"]), ("reuse", dec["reuse_per_arrival"]),
             ("rankeq", dec["rank_equal_per_arrival"]), ("rankuneq", dec["rank_unequal_per_arrival"])]
    assert abs(sum(v for _, v in parts) - dec["raw"]) < 1e-9
    table(out / "decomposition.dat", ["part", "ms"], parts)


def guard(root, out):
    """Fig. 7: forfeited exact prefix versus measured saving for every timed agent change."""
    panel = {r["id"]: r for r in read(root / "openhands_final/panel.json")["rows"]}
    rows = []
    for t in read(root / "openhands_final/timing.json")["rows"]:
        if t["stratum"] == "agree":
            continue
        p = panel[t["id"]]
        pre = [s["prefix"] for s in p["states"]]
        n = p["native"]
        loss = pre[n] - pre[1 - n]
        against = "A_plus" if t["stratum"] == "shared_move" else "fallback"
        rows.append((t["stratum"], loss, t["comparisons"][against]["saving"]))
    for stratum in ("stay", "shared_move", "other_donor"):
        table(out / f"guard_{stratum}.dat", ["stratum", "loss", "saved"],
              [r for r in rows if r[0] == stratum])
    assert sum(r[1] >= 2048 for r in rows if r[0] == "stay") == 20
    assert not any(r[1] >= 2048 for r in rows if r[0] == "shared_move")


def kernels(root, out):
    """Fig. 8a: summed kernel time on the Pydantic request; 8b: same-worker breakdown."""
    prof = read(root / "four_arm/profile-results.json")["arms"]
    rows = []
    for y, mode in [(2, "router_ordinary"), (1, "donor_ordinary"), (0, "joint_verify")]:
        ph = prof[mode]["phase_kernel_ms"]
        other = sum(v for k, v in ph.items() if k not in ("upper", "lower"))
        assert abs(ph["upper"] + ph["lower"] + other - prof[mode]["mean_kernel_ms"]) < 1e-6
        rows.append((y, mode, ph["upper"], ph["lower"], other, prof[mode]["mean_kernel_ms"]))
    table(out / "kernels.dat", ["y", "mode", "upper", "lower", "other", "total"], rows)
    groups = defaultdict(list)
    for p in read(root / "breakdown/results.json")["pairs"]:
        groups[p["source"]].append(p)
    order = [("openhands/12288/common", "OpenHands~12K"), ("openhands/24576/common", "OpenHands~24K"),
             ("openhands/24576/new", "OpenHands~24K~new"), ("retail/balanced", "Retail")]
    rows = []
    for y, (key, name) in zip(range(len(order) - 1, -1, -1), order):
        a = [p["attribution_ms"] for p in groups[key]]
        upper, net = mean(x["upper_saved"] for x in a), mean(x["net_saved"] for x in a)
        rows.append((y, name, upper, upper - net, net, len(a),
                     mean(x["rerotate_cost"] for x in a)))
    table(out / "breakdown.dat", ["y", "name", "upper", "cost", "net", "n", "rerotate"], rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("results", type=Path, help="research checkout's results/kv directory")
    ap.add_argument("--evidence", type=Path, default=PAPER / "evidence")
    ap.add_argument("--output-dir", type=Path, default=PAPER / "figures" / "data")
    a = ap.parse_args()
    a.output_dir.mkdir(parents=True, exist_ok=True)
    examples(a.results, a.output_dir)
    threshold(a.results, a.output_dir)
    history(a.results, a.output_dir)
    attempts(a.evidence, a.results, a.output_dir)
    workloads(a.evidence, a.results, a.output_dir)
    guard(a.results, a.output_dir)
    kernels(a.results, a.output_dir)


if __name__ == "__main__":
    main()
