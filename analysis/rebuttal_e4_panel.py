"""Rebuttal E4 GPU panel: one 6-minute dual-H100 job, timed with the unchanged
harness/kv_breakdown_receiver.py (ordinary on the native and every donor worker, verified on every
donor worker; CUDA events; both cards; three rounds after a warmup).

Fixed before any timing, from the CPU sweep only (results/rebuttal/e4/report.json):
  A. Capacity: every donor row whose geometry changes under the 192,000 + 192,000 cache
     (8 rows, 4 of them in the timed OpenHands-final panel), timed with the new geometry.
  B. Span crossover: rows donor-eligible at all four spans with identical start, donor origin
     start and prefixes (189). Bins by forfeited prefix / 2,048 at the remote donor worker:
     stay (donor on native worker), (0, 0.5], (0.5, 1], > 1. Two rows per bin, lowest
     fingerprint("rebuttal-v1/e4-span", record, turn), at most one per issue. Each row is timed
     at 512, 1,024, 2,048 and 4,096. A bin with fewer rows keeps what it has.
Reported as move-minus-stay against forfeited prefix / span, with counts; an empty bin is a gap.

  python3 -m analysis.rebuttal_e4_panel build
"""
import asyncio
import json
from pathlib import Path
import sys

from analysis.kv_cache_residency import digest, read
from analysis.kv_long_agent_external import keep
from analysis.kv_overnight_screen import atomic_json, fingerprint, private_rows
from analysis.kv_selective_work import TAU
from analysis.rebuttal_e4_sweep import PUB, SPANS, WORK, arms, name

JOB = Path("../kv-exec-work/rebuttal-e4")
LARGE = (2048, 192000, 192000, None)
PER_BIN = 2


def bin_of(r):
    n = r["native"]
    if r["donors"][n]:
        return "stay"
    f = (r["prefixes"][n] - r["prefixes"][1 - n]) / 2048
    return "le0.5" if f <= 0.5 else "le1" if f <= 1 else "gt1"


def capture(setting, keys):
    import analysis.kv_openhands_fresh_cpu as cpu
    from concurrent.futures import ProcessPoolExecutor
    from analysis.rebuttal_e4_sweep import run_group

    exclude = set(read(cpu.PUB / "coverage.json")["excluded_issues"])
    groups = private_rows(cpu.WORK / "clock.json.gz")
    prior = {(r["record"], r["turn"]): r["native"] for r in private_rows(cpu.PUB / "donor-decisions.json.gz")}
    want = set(keys)
    jobs = [(i, g, {(e["record"], e["turn"]): prior[e["record"], e["turn"]] for e in g
                    if (e["record"], e["turn"]) in prior}, setting, exclude, want)
            for i, g in enumerate(groups) if any((e["record"], e["turn"]) in want for e in g)]
    out = {}
    with ProcessPoolExecutor(max_workers=3) as pool:
        for res in pool.map(run_group, jobs):
            out.update(res["captured"])
    assert set(out) == {f"{a}/{b}" for a, b in want}, (len(out), len(want))
    return out


def build():
    report = read(PUB / "report.json")
    large_keys = [tuple(k) for k in report["changes"][name(LARGE)]["changed_geometry_keys"]]
    rows = {S: {(r["record"], r["turn"]): r for r in private_rows(WORK / f"rows-{name((S, 32768, 32768, None))}.json.gz")}
            for S in SPANS}
    common = [tuple(k) for k in report["span_crossover_common"]["keys"]]
    picked, seen = {}, set()
    for b in ("stay", "le0.5", "le1", "gt1"):
        cand = sorted((k for k in common if bin_of(rows[2048][k]) == b),
                      key=lambda k: fingerprint("rebuttal-v1/e4-span", *k))
        first = [k for k in cand if rows[2048][k]["issue"] not in seen]
        take = (first + [k for k in cand if k not in first])[:PER_BIN]
        for k in take:
            seen.add(rows[2048][k]["issue"])
            picked[k] = b
    large_rows = {(r["record"], r["turn"]): r for r in private_rows(WORK / f"rows-{name(LARGE)}.json.gz")}
    cases, seal = [], []

    def add(src, setting, k, r, c, extra):
        S = setting[0]
        a = arms(r, S)
        acts = {k2: v for k2, v in a.items() if v is not None}
        for w in (0, 1):
            if r["donors"][w]:
                acts[f"verify_{w}"] = 2 * w + 1      # time verified on every donor worker
        cases.append(dict(id=f"{k[0]}/{k[1]}@S{S}", source=src, tokens=c["tokens"], start=c["start"], length=S,
                          native=c["native"], actions=acts, workers=c["workers"]))
        seal.append(dict(id=f"{k[0]}/{k[1]}", source=src, setting=name(setting), span=S, tokens=len(c["tokens"]),
                         native=c["native"], prefixes=r["prefixes"], donors=r["donors"], actions=acts, **extra))

    cap = capture(LARGE, large_keys)
    for k in large_keys:
        add("capacity-192k", LARGE, k, large_rows[k], cap[f"{k[0]}/{k[1]}"], {})
    for S in SPANS:
        cap = capture((S, 32768, 32768, None), list(picked))
        for k, b in picked.items():
            add("span-crossover", (S, 32768, 32768, None), k, rows[S][k], cap[f"{k[0]}/{k[1]}"], dict(bin=b))
    PUB.mkdir(parents=True, exist_ok=True)
    keep(PUB / "panel.json", dict(rule=__doc__.split("\n\n")[1], rows=seal,
                                  bins={b: sum(v == b for v in picked.values()) for b in ("stay", "le0.5", "le1", "gt1")}))
    JOB.mkdir(parents=True, exist_ok=True)
    atomic_json(JOB / "breakdown.json.gz", dict(cases=cases, design=digest(PUB / "panel.json"), tau=TAU))
    print(len(cases), "cases;", json.dumps(read(PUB / "panel.json")["bins"]),
          "max tokens", max(len(c["tokens"]) for c in cases))


if __name__ == "__main__":
    {"build": build}[sys.argv[1]]()
