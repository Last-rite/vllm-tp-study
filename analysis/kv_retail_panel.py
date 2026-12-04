"""Seal the Retail GPU panel (docs/KV_RETAIL_PROTOCOL.md) and write job packets for
harness/kv_docqa_device.py (`service` timing and controls; `answer` 64-token decode for tool calls).

Panel: every donor arrival of both frames (balanced 85, sticky 84), inclusion probability 1. A job
holds whole tasks in the order of fingerprint("cross-domain-v1/retail-panel", frame, id) until its
predicted card time reaches the budget. Job boundaries depend only on lengths and action counts.

  python3 -m analysis.kv_retail_panel build [SECONDS_PER_KTOK]   # default 0.045 (calibration)
"""
import json
from pathlib import Path
import sys

from analysis.kv_cache_residency import digest, read
from analysis.kv_long_agent_external import keep
from analysis.kv_overnight_screen import atomic_json, fingerprint
from analysis.kv_retail_inputs import PUB, WORK, SPAN
from analysis.kv_retail_four_arm import views
from analysis.kv_selective_work import TAU

FRAMES = ("balanced", "sticky")
BUDGET_S = 200          # per card per 6-minute job, after model load and margins
JOBS = WORK / "jobs"


def cost(task, length, rate):
    acts = set(task["choices"].values())
    timed = acts | {2 * (a // 2) for a in acts}
    workers = {a // 2 for a in acts}
    verified = {w for w in workers if 2 * w + 1 in acts}
    # setup prefixes + donors + rank-0 control (3 passes) + base and verified per verified worker
    passes = len(workers) + len(verified) * 6 + 3 * len(timed)
    return passes * length / 1000 * rate


def build(rate=0.045):
    census, ids = views()
    rows, manifest, packets = [], [], []
    for frame in FRAMES:
        fr = read(WORK / frame / "frame.json")
        decisions = read(WORK / frame / "decisions.json")
        assert read(PUB / frame / "decisions-cpu.json")["decisions"] == digest(WORK / frame / "decisions.json")
        for d in decisions:
            r = fr[d["i"]]
            orig = [b[0] if b else None for b in r["bank"]]
            task = dict(frame=frame, i=d["i"], n=SPAN, pre=r["pre"], w=d["native"], orig=orig,
                        choices=d["actions"])
            rows.append((fingerprint("cross-domain-v1/retail-panel", frame, d["id"]), task, r))
            manifest.append(dict(frame=frame, id=d["id"], task=d["task"], tool=d["tool"], scope=d["scope"],
                                 length=r["length"], pre=r["pre"], native=d["native"], orig=orig,
                                 actions=d["actions"]))
    seal = PUB / "panel.json"
    keep(seal, dict(protocol=digest(Path("docs/KV_RETAIL_PROTOCOL.md")), span=SPAN, tau=TAU,
                    inclusion_probability=1.0, rows=manifest))
    rows.sort(key=lambda x: (FRAMES.index(x[1]["frame"]), x[0]))   # the receiver keys views by index,
    jobs, cur, used = [], [], 0.0                                   # so a job holds one frame
    for _, task, r in rows:
        c = cost(task, r["length"], rate)
        if cur and (used + c > BUDGET_S or cur[0][0]["frame"] != task["frame"]):
            jobs.append(cur)
            cur, used = [], 0.0
        cur.append((task, r))
        used += c
    jobs.append(cur)
    JOBS.mkdir(parents=True, exist_ok=True)
    plan = []
    for k, job in enumerate(jobs):
        frames = {t["frame"] for t, _ in job}
        assert len(frames) == 1
        views_needed = {}
        tasks = []
        for t, r in job:
            fr = read(WORK / t["frame"] / "frame.json")
            for ix in [t["i"], *[o for o in t["orig"] if o is not None]]:
                v = fr[ix]
                views_needed[str(ix)] = dict(tokens=ids[v["id"]].tolist(), start=v["start"])
            tasks.append(t)
        packet = JOBS / f"retail-{k}.json.gz"
        atomic_json(packet, dict(views=views_needed, tasks=tasks, tau=TAU, seal=digest(seal),
                                 check_empty_prefix=True))
        pred = sum(cost(t, r["length"], rate) for t, r in job)
        plan.append(dict(job=k, tasks=len(tasks), frames=sorted(frames), predicted_card_s=round(pred, 1),
                         packet=digest(packet)))
    keep(PUB / "jobs.json", dict(panel=digest(seal), rate_s_per_ktok_pass=rate, budget_s=BUDGET_S, jobs=plan))
    print(json.dumps(plan, indent=1))


if __name__ == "__main__":
    build(float(sys.argv[2]) if len(sys.argv) > 2 else 0.045)
