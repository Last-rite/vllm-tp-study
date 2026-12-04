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


def rechunk(rate, done_packets):
    """Redraw job boundaries for the panel tasks not yet timed (same order, one frame per job)."""
    import gzip
    done = set()
    for f in done_packets:
        with gzip.open(f, "rt") as z:
            done.update((t["frame"], t["i"]) for t in json.load(z)["tasks"])
    census, ids = views()
    panel = read(PUB / "panel.json")
    jobs = []
    for frame in FRAMES:
        fr = read(WORK / frame / "frame.json")
        index = {x["id"]: x["i"] for x in fr}
        order = sorted((r for r in panel["rows"] if r["frame"] == frame and (frame, index[r["id"]]) not in done),
                       key=lambda r: fingerprint("cross-domain-v1/retail-panel", frame, r["id"]))
        cur, used = [], 0.0
        for r in order:
            t = dict(frame=frame, i=index[r["id"]], n=SPAN, pre=r["pre"], w=r["native"], orig=r["orig"],
                     choices=r["actions"])
            c = cost(t, r["length"], rate)
            if cur and used + c > BUDGET_S:
                jobs.append((cur, fr))
                cur, used = [], 0.0
            cur.append((t, r["length"]))
            used += c
        if cur:
            jobs.append((cur, fr))
    plan = []
    for k, (job, fr) in enumerate(jobs):
        need = {}
        for t, _ in job:
            for ix in [t["i"], *[o for o in t["orig"] if o is not None]]:
                need[str(ix)] = dict(tokens=ids[fr[ix]["id"]].tolist(), start=fr[ix]["start"])
        packet = JOBS / f"service-v2-{k}.json.gz"
        atomic_json(packet, dict(views=need, tasks=[t for t, _ in job], tau=TAU, seal=digest(PUB / "panel.json"),
                                 check_empty_prefix=True))
        plan.append(dict(job=k, frame=job[0][0]["frame"], tasks=len(job),
                         predicted_card_s=round(sum(cost(t, n, rate) for t, n in job), 1), packet=digest(packet)))
    keep(PUB / "jobs-v2.json", dict(panel=digest(PUB / "panel.json"), rate_s_per_ktok_pass=rate, budget_s=BUDGET_S,
                                    after=[str(f) for f in done_packets], timed_before=len(done), jobs=plan))
    print(json.dumps(plan, indent=1))


def answer_cost(task, length, rate, decode_s=0.03):
    """Card seconds for answer mode: setup, one prefill per distinct action, 64 decode steps each."""
    acts = set(task["choices"].values())
    workers = {a // 2 for a in acts}
    verified = {w for w in workers if 2 * w + 1 in acts}
    return (len(workers) + len(verified) + len(acts)) * length / 1000 * rate + 64 * decode_s * len(acts)


def answers(rate=0.045):
    """Answer-mode packets over the sealed panel (same tasks, same order). The receiver gives task j to
    card j % 2, so a job is filled until either card's predicted time reaches the budget."""
    panel = read(PUB / "panel.json")
    census, ids = views()
    jobs = []
    for frame in FRAMES:
        fr = read(WORK / frame / "frame.json")
        order = sorted((r for r in panel["rows"] if r["frame"] == frame),
                       key=lambda r: fingerprint("cross-domain-v1/retail-panel", frame, r["id"]))
        cur, card = [], [0.0, 0.0]
        for r in order:
            i = next(x["i"] for x in fr if x["id"] == r["id"])
            t = dict(frame=frame, i=i, n=SPAN, pre=r["pre"], w=r["native"], orig=r["orig"], choices=r["actions"])
            c = answer_cost(t, r["length"], rate)
            k = len(cur) % 2
            if cur and card[k] + c > BUDGET_S:
                jobs.append(cur)
                cur, card = [], [0.0, 0.0]
                k = 0
            cur.append((t, fr))
            card[k] += c
        jobs.append(cur)
    plan = []
    for k, job in enumerate(jobs):
        frame = job[0][0]["frame"]
        fr = job[0][1]
        need = {}
        for t, _ in job:
            for ix in [t["i"], *[o for o in t["orig"] if o is not None]]:
                need[str(ix)] = dict(tokens=ids[fr[ix]["id"]].tolist(), start=fr[ix]["start"])
        packet = JOBS / f"answer-{k}.json.gz"
        atomic_json(packet, dict(views=need, tasks=[t for t, _ in job], tau=TAU, seal=digest(PUB / "panel.json"),
                                 check_empty_prefix=True))
        cards = [sum(answer_cost(t, fr[t["i"]]["length"], rate) for j, (t, _) in enumerate(job) if j % 2 == c)
                 for c in (0, 1)]
        plan.append(dict(job=k, frame=frame, tasks=len(job), predicted_card_s=[round(x, 1) for x in cards],
                         packet=digest(packet)))
    keep(PUB / "answer-jobs.json", dict(panel=digest(PUB / "panel.json"), rate_s_per_ktok_pass=rate,
                                        decode_s_per_token=0.03, budget_s=BUDGET_S, jobs=plan))
    print(json.dumps(plan, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "answers":
        answers()
    elif sys.argv[1] == "rechunk":
        rechunk(float(sys.argv[2]), sys.argv[3:])
    else:
        build(float(sys.argv[2]) if len(sys.argv) > 2 else 0.045)
