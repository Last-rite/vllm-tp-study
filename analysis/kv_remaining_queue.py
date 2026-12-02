"""Disjoint-family replay with elapsed-time queue estimates from start and completion notifications."""
from collections import deque
from statistics import mean

import numpy as np

from analysis.kv_cache_residency import digest, read
from analysis.kv_history_report import paired
from analysis.kv_measured_queue import WARM, inputs, trace
from analysis.kv_overnight_screen import OUT, atomic_json


ROUTERS = ('signed_metadata', 'row_metadata', 'mse')
QUEUE_RULES = ('count', 'elapsed', 'tokens')
LOADS = (.70, .25, .95)


def remaining(outstanding, running_since, now, rule):
    """Inputs contain only estimates and the current worker's last observed start time."""
    if not outstanding or rule == 'count':
        return len(outstanding)
    return max(0., outstanding[0] - (now - running_since)) + sum(list(outstanding)[1:])


def replay(arrivals, families, mapping, service, estimate, prefer, rule, warmup=WARM):
    pending = [deque(), deque()]
    forecast = [deque(), deque()]
    running_since = [0., 0.]
    latency, waits, durations = [], [], []
    ties = both_empty = 0
    for i, (now, f) in enumerate(zip(arrivals, families, strict=True)):
        for w in (0, 1):
            while pending[w] and pending[w][0] <= now:
                # An actual completion also gives the start time of its immediate FIFO successor.
                running_since[w] = pending[w].popleft()
                forecast[w].popleft()
        a, b = [remaining(forecast[w], running_since[w], now, rule) for w in (0, 1)]
        tied = a == b
        worker = (int(prefer[f]) ^ int(mapping[f])) if tied else int(a > b)
        no_work = not pending[0] and not pending[1]
        start = pending[worker][-1] if pending[worker] else now
        if not pending[worker]:
            running_since[worker] = now
        # The event engine opens the measured service only after the worker is selected.
        duration = float(service[f, worker, worker ^ int(mapping[f])]); end = start + duration
        pending[worker].append(end); forecast[worker].append(float(estimate[f]))
        if i >= warmup:
            latency.append(end - now); waits.append(start - now); durations.append(duration)
            ties += tied; both_empty += no_work
    return dict(p95_ms=float(np.quantile(latency, .95)), mean_wait_ms=mean(waits),
                mean_service_ms=mean(durations), tie_fraction=ties/len(latency),
                two_idle_fraction=both_empty/len(latency))


def calibrate(train, lengths, service):
    s = service.mean(axis=(1, 2))
    return {'elapsed': np.full(len(lengths), s[train].mean()),
            'tokens': lengths * (s[train].sum()/lengths[train].sum()), 'count': np.ones(len(lengths))}


def paired_seeds(values):
    result = paired(values)
    return dict(mean=result["mean"], arrival_seed_bootstrap_95=result["family_bootstrap_95"])


def run():
    ids, hardware, choices = inputs()
    lengths = np.array([r['n'] for r in read(OUT/'physical-swap-device-0.json')['rows']])
    halves = [np.argsort(ids)[i::2] for i in (0, 1)]; assert not set(halves[0]) & set(halves[1])
    out = dict(protocol=digest(OUT/'remaining-queue-protocol.md'), families=len(ids), folds=[], loads={})
    forecasts = [calibrate(halves[1-i], lengths, hardware) for i in (0, 1)]
    for h, estimates in zip(halves, forecasts):
        out['folds'].append(dict(heldout=[ids[j] for j in h], forecast_mae_ms={
            k: float(abs(v[h] - hardware.mean(axis=(1, 2))[h]).mean()) for k,v in estimates.items() if k != 'count'}))
    for load in LOADS:
        by_seed = []
        for seed in range(96741, 96741+64):
            folds = []
            for h, estimates in zip(halves, forecasts):
                ts, fs, m = trace(seed, h, load, hardware)
                fold = {}
                for rule in QUEUE_RULES:
                    for arm in ROUTERS:
                        runs = [replay(ts, fs, orient, hardware, estimates[rule], choices[arm], rule)
                                for orient in (m, 1-m)]
                        fold[rule+'_'+arm] = {k: mean(r[k] for r in runs) for k in runs[0]}
                folds.append(fold)
            pooled = {arm: {k: sum(len(h)*f[arm][k] for h,f in zip(halves, folds))/len(ids)
                            for k in a} for arm,a in folds[0].items()}
            by_seed.append(dict(pooled=pooled, folds=folds))
        def summarize(group):
            metrics = {a: {k: mean(b[a][k] for b in group) for k in v} for a,v in group[0].items()}
            comparisons = [('count_signed_metadata','tokens_signed_metadata'),
                           ('count_signed_metadata','elapsed_signed_metadata'),('elapsed_signed_metadata','tokens_signed_metadata')]
            comparisons += [(r+'_'+m, r+'_mse') for r in QUEUE_RULES for m in ROUTERS[:2]]
            effect = {a+'__minus__'+b: {k: paired_seeds([v[a][k]-v[b][k] for v in group])
                      for k in ('p95_ms','mean_wait_ms','mean_service_ms')} for a,b in comparisons}
            return dict(means=metrics, savings=effect)
        out['loads'][str(load)] = dict(pooled=summarize([s['pooled'] for s in by_seed]),
                                       folds=[summarize([s['folds'][i] for s in by_seed]) for i in (0,1)])
        atomic_json(OUT/'remaining-queue-results.json', out)
        print('completed load', load, flush=True)
    return out


if __name__ == '__main__':
    run()
