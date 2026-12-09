"""E4 GPU report (job 523432): service attribution from the sealed 40-case panel.

Times are the mean over 6 rounds per path (3 per card, both cards), CUDA events, ms.
  * stay  = ordinary prefill on the native worker.
  * move  = verified prefill on the remote donor worker (donor not on the native worker), or
            verified prefill on the native worker when the donor is local ("stay" bin).
  * move_minus_stay > 0 means the donor action is slower.
Capacity rows report each arm's action time under the 192,000-token geometry.

  python3 -m analysis.rebuttal_e4_gpu
"""
import json
from pathlib import Path
import shutil
import statistics as st
from collections import defaultdict

from analysis.kv_cache_residency import digest, read
from analysis.kv_overnight_screen import atomic_json

PUB = Path("results/rebuttal/e4")
OUT = Path("../kv-exec-work/rebuttal-e4")


def main():
    raw = PUB / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    for f in ("breakdown-0.json", "breakdown-1.json", "slurm-523432.log", "checksums"):
        shutil.copy(OUT / "out" / f, raw / f)
    for f in ("receipt.json", "spec.json"):
        shutil.copy(OUT / f, raw / f)
    cards = [read(raw / f"breakdown-{c}.json") for c in (0, 1)]
    assert all(c["design"] == digest(PUB / "panel.json") for c in cards)
    panel = {(r["id"], r["span"], r["source"]): r for r in read(PUB / "panel.json")["rows"]}
    paths = defaultdict(lambda: defaultdict(list))
    meta, accepted = {}, defaultdict(dict)
    for c in cards:
        for r in c["rows"]:
            k = (r["id"].split("@")[0], r["span"], r["source"])
            meta[k] = r
            accepted[k].update(r["accepted"])
            for p, rounds in r["rounds"].items():
                paths[k][p] += [x["total"] for x in rounds]
    assert set(paths) == set(panel)
    rows = []
    for k, ps in paths.items():
        p = panel[k]
        n = p["native"]
        t = {name: st.mean(v) for name, v in ps.items()}
        time_of = lambda a: t[f"{'verified' if a % 2 else 'ordinary'}-{a // 2}"]  # noqa: E731
        donor = n if p["donors"][n] else 1 - n
        move = t[f"verified-{donor}"]
        stay = t[f"ordinary-{n}"]
        forfeited = p["prefixes"][n] - p["prefixes"][donor]
        rows.append(dict(id=k[0], span=k[1], source=k[2], bin=p.get("bin"), tokens=p["tokens"],
                         forfeited=forfeited, forfeited_over_span=forfeited / k[1],
                         accepted=accepted[k].get(f"verified-{donor}"), stay_ms=stay, move_ms=move,
                         move_minus_stay_ms=move - stay,
                         arm_ms={a: time_of(v) for a, v in p["actions"].items() if a in
                                 ("D0", "Local", "Joint", "Guard", "F")},
                         joint_saved_vs_local_ms=time_of(p["actions"]["Local"]) - time_of(p["actions"]["Joint"])))
    summary = dict(span_crossover={}, capacity={})
    for S in (512, 1024, 2048, 4096):
        for b in ("stay", "le0.5", "le1", "gt1"):
            rs = [r for r in rows if r["source"] == "span-crossover" and r["span"] == S and r["bin"] == b]
            if rs:
                summary["span_crossover"][f"S{S}/{b}"] = dict(
                    n=len(rs), forfeited_over_span=[round(r["forfeited_over_span"], 3) for r in rs],
                    accepted=[r["accepted"] for r in rs],
                    move_minus_stay_ms=[round(r["move_minus_stay_ms"], 1) for r in rs])
    cap = [r for r in rows if r["source"] == "capacity-192k"]
    summary["capacity"] = dict(rows=len(cap),
                               joint_saved_vs_local_ms=[round(r["joint_saved_vs_local_ms"], 1) for r in cap],
                               mean_joint_saved_vs_local_ms=st.mean(r["joint_saved_vs_local_ms"] for r in cap))
    receipt = read(raw / "receipt.json")
    atomic_json(PUB / "gpu-results.json", dict(note=__doc__.split("\n\n")[1], job="523432", su=receipt["su"],
                                               uuids=[c["uuid"] for c in cards], summary=summary, rows=rows))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
