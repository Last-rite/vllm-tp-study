"""Write the data tables behind the paper's pgfplots figures (Figs. 1 and 3).

The figures are pgfplots sources in paper/figures/fig_*.tex, typeset in grayscale with
the paper's own fonts. This script only extracts numbers from the frozen research
artifacts into whitespace tables under paper/figures/data/.

  python3 analysis/kv_paper_pgf_data.py ../kv-paper-evidence/results/kv

The research directory is results/kv of a checkout that contains 844c5ae
(kv/ian-fresh-time-routing). Standard library only.
"""
import argparse
import json
from pathlib import Path

PAPER = Path(__file__).resolve().parents[1] / "paper"


def read(path):
    return json.loads(Path(path).read_text())


def table(path, header, rows):
    lines = [" ".join(header)]
    lines += [" ".join(f"{v:.6g}" if isinstance(v, float) else str(v) for v in row) for row in rows]
    path.write_text("\n".join(lines) + "\n")


def decisions(root, out):
    """Fig. 1: what moving saved on every timed agent stay/move decision.

    The 23 Joint-vs-Fallback stays (census) and the 24 sampled shared moves; the same
    selection as the earlier Matplotlib figure. benefit > 0 means moving was faster.
    """
    timing = read(root / "openhands_final/timing.json")
    panel = {r["id"]: r for r in read(root / "openhands_final/panel.json")["rows"]}
    rows = []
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
        loss = pre[q["native"]] - pre[move // 2]
        rows.append((loss, r["accepted"][str(move)], benefit,
                     "win" if benefit > 0 else "loss", r["stratum"]))
    assert len(rows) == 47
    below = [x for x in rows if x[0] < 2048]
    assert sum(x[2] > 0 for x in below) == 24 and len(below) == 27
    assert not any(x[2] > 0 for x in rows if x[0] >= 2048)
    table(out / "decisions.dat", ["loss", "accepted", "benefit", "result", "stratum"], rows)


def workloads(evidence, root, out):
    """Fig. 3: Joint minus Local GPU prefill per admitted arrival, with 95% intervals."""
    c = read(root / "contract_census/results.json")["effects"]["A_plus-B"]["saved_ms"]
    oh = read(root / "openhands_final/timing.json")
    q = read(root / "quality_validation/validation-inference.json")
    q = q["by_span"]["2048"]["effects"]["A_plus_to_B"]["saved_ms"]
    dec = read(evidence / "issue7/decomposition.json")["contracts"]
    rows = [(3, c["mean"], *c["contract95"]),
            (2, dec["standardized"], *dec["contract95"]),
            (1, oh["all_arrival_saved_ms"]["A_plus"], *oh["secondary_sampling95_ms"]),
            (0, q["mean"], *q["article95"])]
    table(out / "workloads.dat", ["y", "mean", "lo", "hi", "labx"],
          [(y, m, m - lo, hi - m, hi) for y, m, lo, hi in rows])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("results", type=Path, help="research checkout's results/kv directory")
    ap.add_argument("--evidence", type=Path, default=PAPER / "evidence")
    ap.add_argument("--output-dir", type=Path, default=PAPER / "figures" / "data")
    a = ap.parse_args()
    a.output_dir.mkdir(parents=True, exist_ok=True)
    decisions(a.results, a.output_dir)
    workloads(a.evidence, a.results, a.output_dir)


if __name__ == "__main__":
    main()
