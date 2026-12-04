"""Work item 5 fallback: prespecified cases for the ordinary versus verified work breakdown.

Chosen before the breakdown runs, from cases already in the sealed panels, by the lowest
fingerprint("cross-domain-v1/breakdown", source, id):
  * Retail, balanced frame, B verifies:                    6 cases (512-token span)
  * OpenHands 12,288 common, 24,576 common, 24,576 new, some arm verifies: 4 cases each (2,048 span)
One 6-minute dual-H100 job (harness/kv_breakdown_receiver.py), reported as service attribution.

  python3 -m analysis.kv_breakdown build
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


if __name__ == "__main__":
    build()
