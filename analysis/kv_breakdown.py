"""Work item 5 fallback: prespecified cases for the ordinary versus verified work breakdown.

Chosen before the breakdown runs, from cases already in the sealed panels, by the lowest
fingerprint("cross-domain-v1/breakdown", source, id):
  * Retail, balanced frame, B verifies:                    6 cases (512-token span)
  * OpenHands 12,288 common, 24,576 common, 24,576 new, some arm verifies: 4 cases each (2,048 span)
One 6-minute dual-H100 job (harness/kv_breakdown_receiver.py), reported as service attribution.

  python3 -m analysis.kv_breakdown build
  python3 -m analysis.kv_breakdown report   # after the job: results.json (per-stage CUDA-event ms)
"""
import gzip
import json
from pathlib import Path

from analysis.kv_cache_residency import digest, read
from analysis.kv_long_agent_external import keep
from analysis.kv_overnight_screen import atomic_json, fingerprint
from analysis.kv_selective_work import TAU

PUB = Path("results/kv/breakdown")
WORK = Path("../kv-four-arm-work/breakdown")
SALT = "cross-domain-v1/breakdown"


def build():
    from analysis.kv_retail_four_arm import views
    from analysis.kv_retail_inputs import WORK as RW, PUB as RP, SPAN

    cases = []
    # Retail
    _, ids = views()
    fr = read(RW / "balanced" / "frame.json")
    rows = [r for r in read(RP / "panel.json")["rows"] if r["frame"] == "balanced" and r["actions"]["B"] % 2]
    for r in sorted(rows, key=lambda r: fingerprint(SALT, "retail", r["id"]))[:6]:
        x = next(v for v in fr if v["id"] == r["id"])
        workers = []
        for w in (0, 1):
            o = r["orig"][w]
            origin = None if o is None else dict(tokens=ids[fr[o]["id"]].tolist()[: fr[o]["start"] + SPAN],
                                                 start=fr[o]["start"])
            workers.append(dict(prefix=r["pre"][w], origin=origin))
        cases.append(dict(id=r["id"], source="retail/balanced", tokens=ids[r["id"]].tolist(), start=x["start"],
                          length=SPAN, native=r["native"], actions=r["actions"], workers=workers))
    # OpenHands
    jobs = read(Path("results/kv/openhands_long/jobs.json"))["jobs"]
    pool = {}
    for j in jobs:
        if not str(j["job"]).isdigit():
            continue
        with gzip.open(Path("../kv-four-arm-work/openhands-long/jobs") / f"service-{j['job']}.json.gz", "rt") as f:
            for c in json.load(f)["cases"]:
                row = "common" if len(c["tokens"]) <= 12288 else "new"
                if any(a % 2 for a in c["actions"].values()):
                    pool.setdefault(f"openhands/{j['limit']}/{row}", []).append(c)
    for src in ("openhands/12288/common", "openhands/24576/common", "openhands/24576/new"):
        for c in sorted(pool[src], key=lambda c: fingerprint(SALT, src, c["id"]))[:4]:
            cases.append(dict(c, source=src))
    PUB.mkdir(parents=True, exist_ok=True)
    seal = PUB / "panel.json"
    keep(seal, dict(selection="lowest fingerprint(cross-domain-v1/breakdown, source, id)",
                    rows=[dict(id=c["id"], source=c["source"], length=len(c["tokens"]), span=c["length"],
                               native=c["native"], actions=c["actions"],
                               prefixes=[w["prefix"] for w in c["workers"]]) for c in cases]))
    WORK.mkdir(parents=True, exist_ok=True)
    atomic_json(WORK / "breakdown.json.gz", dict(cases=cases, design=digest(seal), tau=TAU))
    print(len(cases), "cases;", [(c["source"], len(c["tokens"])) for c in cases])


def report():
    import shutil
    import statistics as st
    from collections import defaultdict

    out = Path("../kv-exec-work/breakdown/out")
    raw = PUB / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    for f in ("breakdown-0.json", "breakdown-1.json", "slurm-516997.log", "checksums"):
        shutil.copy(out / f, raw / f)
    for f in ("receipt.json", "spec.json"):
        shutil.copy(out.parent / f, raw / f)
    panel = {(r["source"], r["id"]) for r in read(PUB / "panel.json")["rows"]}
    cards = [read(raw / f"breakdown-{c}.json") for c in (0, 1)]
    assert all(c["design"] == digest(PUB / "panel.json") for c in cards)
    merged = defaultdict(lambda: defaultdict(list))
    meta, accepted = {}, {}
    for c in cards:
        for r in c["rows"]:
            k = (r["source"], r["id"])
            meta[k] = r
            accepted.setdefault(k, {}).update(r["accepted"])
            for path, rounds in r["rounds"].items():
                merged[k][path] += rounds
    assert set(merged) == panel
    mean = lambda rs, s: st.mean(x[s] for x in rs)  # noqa: E731
    pairs = []
    for k, paths in merged.items():
        for path in paths:
            if not path.startswith("verified-"):
                continue
            w = path.split("-")[1]
            v, o = paths[path], paths[f"ordinary-{w}"]
            pairs.append(dict(
                source=k[0], id=k[1], worker=int(w), length=meta[k]["length"], span=meta[k]["span"],
                prefix=meta[k]["prefixes"][int(w)], accepted=accepted[k][path],
                ordinary=dict(lower=mean(o, "lower"), upper=mean(o, "upper"), total=mean(o, "total")),
                verified={s: mean(v, s) for s in ("rerotate", "lower", "verify_select", "upper", "total")}))
    for p in pairs:
        o, v = p["ordinary"], p["verified"]
        p["attribution_ms"] = dict(upper_saved=o["upper"] - v["upper"], rerotate_cost=v["rerotate"],
                                   verify_select_cost=v["verify_select"], lower_diff=v["lower"] - o["lower"],
                                   net_saved=o["total"] - v["total"])
    summary = {}
    for src in sorted({p["source"] for p in pairs}):
        ps = [p for p in pairs if p["source"] == src]
        summary[src] = dict(
            pairs=len(ps), cases=len({p["id"] for p in ps}),
            length_median=st.median(p["length"] for p in ps),
            accepted_rows_median=st.median(p["accepted"] for p in ps), span=ps[0]["span"],
            ordinary_ms_mean={s: st.mean(p["ordinary"][s] for p in ps) for s in ("lower", "upper", "total")},
            verified_ms_mean={s: st.mean(p["verified"][s] for p in ps)
                              for s in ("rerotate", "lower", "verify_select", "upper", "total")},
            attribution_ms_mean={s: st.mean(p["attribution_ms"][s] for p in ps) for s in pairs[0]["attribution_ms"]},
            net_saved_ms_range=[min(p["attribution_ms"]["net_saved"] for p in ps),
                                max(p["attribution_ms"]["net_saved"] for p in ps)])
    atomic_json(PUB / "results.json", dict(
        note="service attribution, not a causal estimate; 6 rounds per path (3 per card, both cards), "
             "CUDA events; verified and ordinary paired on the same worker and cached prefix",
        job="516997", su=read(raw / "receipt.json")["su"], uuids=[c["uuid"] for c in cards],
        summary=summary, pairs=pairs))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    import sys
    {"build": build, "report": report}[sys.argv[1] if len(sys.argv) > 1 else "build"]()
