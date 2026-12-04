"""Replay identical arrivals while changing only the forecasts for waiting prefills."""
import argparse
from collections import deque
from dataclasses import dataclass

import numpy as np

from analysis.kv_context_reliability import LOCK, labels, read
from analysis.kv_fresh_policy import calibration, digest, time_choice
from analysis.kv_context_overlap import write

OUT = LOCK.parent.parent / "queued_service"
ARMS = ("metadata", "history", "known_waiting_cost")
REGIMES = ("idle", "medium", "burst")


@dataclass(frozen=True)
class Request:
    ref: int
    metadata: tuple
    history: tuple
    measured: tuple


@dataclass(frozen=True)
class Job:
    worker: int
    request: Request
    start: float
    end: float


def backlog(queue, now, arm):
    """Caller has received completion and start notifications through 'now'."""
    if not queue:
        return 0.
    running = queue[0]
    wait = max(0., running.request.metadata[running.worker] - (now-running.start))
    for j in list(queue)[1:]:
        if arm == "known_waiting_cost":
            wait += j.request.measured[j.worker]
        else:
            wait += getattr(j.request, arm)[j.worker]
    return wait


def task_stream(n, seed, regime):
    order_rng = np.random.default_rng(51203 + seed)
    clock_rng = np.random.default_rng(30215 + seed)
    order = np.concatenate([order_rng.permutation(n) for _ in range(12)])
    interval = 52/(2*.75)
    if regime == "medium":
        clock = np.cumsum(clock_rng.exponential(interval,size=len(order)))
    elif regime == "burst":
        clock = np.arange(len(order))//8 * (8*interval)
    else:
        clock = np.arange(len(order))*200.
    return zip(clock,order,strict=True)


def run(tasks, seed, regime, arm):
    queues = [deque(),deque()]
    waits, responses, routes, errors = [], [], [], []
    exposed = 0
    window_start = None
    busy = 0.
    for i,(now,idx) in enumerate(task_stream(len(tasks),seed,regime)):
        req = tasks[idx]
        for q in queues:
            while q and q[0].end <= now:
                q.popleft()
        charge = i >= 2*len(tasks)
        if charge and window_start is None:
            window_start = now
        estimates = [backlog(q,now,arm) for q in queues]
        if charge and arm=="metadata":
            for w,q in enumerate(queues):
                truth = q[-1].end-now if q else 0.
                errors.append((abs(estimates[w]-truth),abs(backlog(q,now,"history")-truth),
                               len(q)>1))
        completion = [eta+ms for eta,ms in zip(estimates,req.metadata,strict=True)]
        w = time_choice(completion,req.ref,True,True)
        queue = queues[w]
        start = max(now,queue[-1].end) if queue else now
        end = start + req.measured[w]
        if charge:
            exposed += any(len(q)>1 for q in queues)
            waits.append(float(start-now))
            responses.append(float(end-now))
            busy += req.measured[w]
            routes.append(w)
        queue.append(Job(w,req,start,end))
    # Demand divided by two times elapsed from the first scored arrival to the last
    # scored completion. Excludes warmup work in the numerator.
    stop = max(q[-1].end for q in queues if q)
    metrics = dict(p95_ms=float(np.quantile(responses,.95)),mean_response_ms=float(np.mean(responses)),
                   mean_wait_ms=float(np.mean(waits)),waiting_exposure=exposed/len(waits),
                   utilization=float(busy/(2*(stop-window_start))),requests=len(routes))
    if errors:
        a = np.asarray(errors)
        has_waiting = a[:,2].astype(bool)
        metrics["common_schedule_wait_mae_ms"] = a[:,:2].mean(0).tolist()
        metrics["exposed_replica_wait_mae_ms"] = a[has_waiting,:2].mean(0).tolist() if has_waiting.any() else None
    return routes,metrics


def effect(scores):
    values = np.asarray(scores)
    rng = np.random.default_rng(12032026)
    bounds = np.quantile(values[rng.integers(len(values),size=(10000,len(values)))].mean(1),[.025,.975])
    return dict(mean=float(values.mean()),seed_ci=bounds.tolist())


def replay():
    truth = labels()
    rows = read(LOCK)["rows"]
    fallback = calibration()[0][1024]
    by_cohort, trials = {}, []
    for cohort in ("early","fresh"):
        tasks = []
        for r in rows:
            if r["cohort"]==cohort:
                md,hs = (tuple(r["forecasts"][k]) if r["covered"] else (fallback,fallback)
                         for k in ("metadata","history"))
                tasks.append(Request(r["ref"],md,hs,tuple(truth[r["task"]]["ms"])))
        for regime in REGIMES:
            rounds=[]
            for seed in range(32):
                base_routes, base = run(tasks,seed,regime,"metadata")
                data = dict(seed=seed,cohort=cohort,regime=regime,metadata=base)
                for arm in ARMS[1:]:
                    routes, stats = run(tasks,seed,regime,arm)
                    stats["route_differences"] = sum(a!=b for a,b in zip(base_routes,routes,strict=True))
                    saved = base["p95_ms"]-stats["p95_ms"]
                    stats.update(p95_saved_ms=saved,p95_saved_pct=100*saved/base["p95_ms"])
                    if regime == "idle":
                        assert routes==base_routes and saved==0 and stats["waiting_exposure"]==0
                    data[arm]=stats
                rounds.append(data)
            trials.extend(rounds)
            by_cohort[cohort,regime] = rounds
    summary={}
    for regime in REGIMES:
        group = {}
        for cohort in ("early","fresh"):
            rs = by_cohort[cohort,regime]
            common_mae = [a["metadata"]["common_schedule_wait_mae_ms"] for a in rs]
            exposed_mae = [a["metadata"]["exposed_replica_wait_mae_ms"] for a in rs]
            s = dict(metadata_p95_ms=float(np.mean([a["metadata"]["p95_ms"] for a in rs])),
                     metadata_mean_wait_ms=float(np.mean([a["metadata"]["mean_wait_ms"] for a in rs])),
                     metadata_mean_response_ms=float(np.mean([a["metadata"]["mean_response_ms"] for a in rs])),
                     exposure=float(np.mean([a["metadata"]["waiting_exposure"] for a in rs])),
                     utilization=float(np.mean([a["metadata"]["utilization"] for a in rs])),
                     wait_mae_same_schedule=np.mean(common_mae,axis=0).tolist(),
                     wait_mae_when_exposed=np.mean([v for v in exposed_mae if v],axis=0).tolist() if any(exposed_mae) else None)
            for arm in ARMS[1:]:
                s[arm] = dict(p95_saved_ms=effect([v[arm]["p95_saved_ms"] for v in rs]),
                              p95_saved_pct=effect([v[arm]["p95_saved_pct"] for v in rs]),
                              route_change_rate=float(np.mean([v[arm]["route_differences"]/v[arm]["requests"] for v in rs])),
                              mean_response_saved_ms=float(np.mean([v["metadata"]["mean_response_ms"]-v[arm]["mean_response_ms"] for v in rs])))
            group[cohort]=s
        group["paired_equal_cohort"] = {arm:{k:effect([np.mean([by_cohort[c,regime][i][arm][k] for c in ("early","fresh")])
                                                       for i in range(32)]) for k in ("p95_saved_ms","p95_saved_pct")} for arm in ARMS[1:]}
        summary[regime]=group
    return dict(inputs=digest(LOCK),protocol=digest(OUT/"protocol.md"),fallback_ms=fallback,
                metrics=summary,trials=trials)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("run","audit"))
    stage=parser.parse_args().stage
    output=OUT/"summary.json"
    result=replay()
    if stage=="run":
        write(output,result)
    else:
        assert read(output)==result
