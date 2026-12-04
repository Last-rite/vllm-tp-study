"""Local incremental decision cost with existing Dynamo choice and donor lookup."""

import json
import os
from statistics import median
from time import perf_counter_ns

import numpy as np
from analysis.kv_openhands_final import cpu, OUT, WORK, rid
from analysis.kv_cache_residency import read
from analysis.kv_four_arm_pilot import ordinary_features
from analysis.kv_joint_finish import choose
from analysis.kv_local_mode_transfer import LOCK, predict
from analysis.kv_openhands_history_ablation import inputs
from analysis.kv_overnight_screen import private_rows, atomic_json
from analysis.kv_trust_inputs import similarity


def gain(row, w, model):
    o = w["origin"]
    if o is None:
        return None
    last = w["prior"] or dict(**o, prefix=0)
    n = len(row["tokens"])
    vec = inputs(2048, o, last, row, 0.0)["previous"]
    features = np.r_[
        vec,
        w["prefix"],
        n - w["prefix"],
        last["prefix"],
        len(last["tokens"]) - last["prefix"],
    ]
    return predict(model, features)


def route(arm, row, model, beta):
    # With neither donor, the original three policies return the shared upstream route.
    if row is None:
        return 0
    j = row["native"]
    ws = row["workers"]
    if arm == "fallback":
        if ws[j]["origin"] is None and ws[1 - j]["origin"] is not None:
            j = 1 - j
        return 2 * j + (ws[j]["origin"] is not None)
    if arm == "A_plus":
        v = gain(row, ws[j], model)
        return 2 * j + (v is not None and v > 0)
    gs = [gain(row, w, model) for w in ws]
    n = len(row["tokens"])
    costs = [float(np.dot(beta, ordinary_features(n, w["prefix"]))) for w in ws]
    gap = costs[1] - costs[0]
    a = choose(gap, gs, j)
    if a % 2 and None not in gs:
        net = [gs[0] - max(0, -gap), gs[1] - max(0, gap)]
        if min(net) > 0 and abs(net[0] - net[1]) <= 1e-9:
            sims = [similarity(w["origin"], row) for w in ws]
            if sims[0] != sims[1]:
                return 1 if sims[0] > sims[1] else 3
    return a


def run():
    rows = private_rows(WORK / "dispatch.json.gz")
    byid = {r["id"]: r for r in rows}
    cov = read(cpu.PUB / "coverage.json")
    exclude = set(cov["excluded_issues"])
    stream = []
    for group in private_rows(cpu.WORK / "clock.json.gz"):
        lengths = {}
        for rec in {e["record"] for e in group if e["issue"] not in exclude}:
            with np.load(cpu.VIEWS / f"{rec}.npz", allow_pickle=False) as z:
                lengths[rec] = json.loads(str(z["meta"]))
        for e in group:
            if (
                e["issue"] not in exclude
                and not lengths[e["record"]][str(e["turn"])]["oversize"]
            ):
                stream.append(byid.get(rid(e)))
    assert len(stream) == 41148 and sum(r is not None for r in stream) == 310
    beta = read(cpu.PILOT / "decisions.json")["ordinary_beta"]
    model = read(LOCK)["models"]["text"]
    arms = ["fallback", "A_plus", "B"]
    for arm in arms:
        assert all(route(arm, r, model, beta) == r["chosen"][arm] for r in rows)
    measurements = {arm: [] for arm in arms}
    for rot in range(6):
        order = arms[rot % 3 :] + arms[: rot % 3]
        if rot >= 3:
            order = order[::-1]
        for arm in order:
            t = perf_counter_ns()
            for r in stream:
                route(arm, r, model, beta)
            measurements[arm].append((perf_counter_ns() - t) / 1000 / len(stream))
    cpu_name = next(
        (
            line.split(":", 1)[1].strip()
            for line in open("/proc/cpuinfo")
            if line.startswith("model name")
        ),
        "unknown",
    )
    res = dict(
        local_cpu=cpu_name,
        affinity=len(os.sched_getaffinity(0)),
        requests=len(stream),
        donors=len(rows),
        threads=int(os.environ["OPENBLAS_NUM_THREADS"]),
        us_per_arrival=measurements,
        medians_us={a: median(v) for a, v in measurements.items()},
    )
    atomic_json(OUT / "cpu-overhead.json", res)
    print(res["medians_us"])


if __name__ == "__main__":
    run()
