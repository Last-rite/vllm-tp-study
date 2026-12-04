"""Controlled changes to the arrival clock using fixed physical H100 service."""
from statistics import mean
import numpy as np

from analysis.kv_cache_residency import digest, read
from analysis.kv_measured_queue import N, WARM, inputs
from analysis.kv_overnight_screen import OUT, atomic_json
from analysis.kv_rag_resident_changes import SOURCE, read_records
from analysis.kv_remaining_queue import replay


PATTERNS = ('regular', 'exponential', 'groups_of_four', 'ragpulse_timing')
ARMS = ('count_metadata', 'remaining_metadata', 'remaining_history')
METRICS = ('p95_ms', 'mean_wait_ms', 'mean_service_ms', 'tie_fraction', 'two_idle_fraction')


def clocks(released, rng):
    released = np.asarray(released)
    n = len(released)
    index = np.arange(n)
    shapes = (
        index,
        np.r_[0., np.cumsum(rng.exponential(1., n-1))],
        (index//4)*4 + (index%4)*.001,
        released - released[0],
    )
    normalized = {}
    for label, shape in zip(PATTERNS, shapes, strict=True):
        if shape[-1] <= 0 or np.any(np.diff(shape) < 0):
            raise ValueError('Timestamp window must be chronological with positive span')
        normalized[label] = (shape / shape[-1]) * (n-1)
    return normalized


def effect(samples):
    values = np.asarray(samples)
    rng = np.random.default_rng(890601)
    n = len(values)
    # Resample blocks of consecutive chronological windows, wrapping at the end.
    starts = rng.integers(0, n, (10000,(n+2)//3))
    indices = ((starts[:,:,None] + np.arange(3)) % n).reshape(10000,-1)[:,:n]
    means = values[indices].mean(axis=1)
    return dict(mean=float(values.mean()), block_bootstrap_95=np.percentile(means,[2.5,97.5]).tolist(),
                chronological_halves=[float(x.mean()) for x in np.array_split(values,2)])


def summarize(runs):
    means = {a:{k:mean(run[a][k] for run in runs) for k in METRICS} for a in ARMS}
    comparisons = [('queue', 'count_metadata', 'remaining_metadata'),
                   ('history', 'remaining_metadata', 'remaining_history')]
    savings = {key:{k:effect([run[a][k] - run[b][k] for run in runs]) for k in METRICS[:3]}
               for key,a,b in comparisons}
    return dict(means=means, savings=savings)


def run():
    ids, hardware, pref = inputs()
    timestamp = np.array([int(r['timestamp']) for r in read_records(SOURCE)], dtype=np.int64)
    assert len(timestamp) == 34987 and np.all(np.diff(timestamp)>=0)
    assert digest(SOURCE) == read(OUT/'rag-residency.json')['trace']
    lengths = np.array([r['n'] for r in read(OUT/'physical-swap-device-0.json')['rows']])/1000.
    folds = read(OUT/'queued-repair-results.json')['folds']
    prepared = []
    for fold in folds:
        held = [ids.index(article) for article in fold['heldout']]
        train = sorted(set(range(len(ids))) - set(held))
        linear, quadratic = fold['coefficients']['shape']
        prediction = np.maximum(1.,linear*lengths + quadratic*lengths**2)
        gap = float(hardware[train].mean()) / 1.4
        prepared.append((held, prediction, gap))
    assert set(prepared[0][0]).isdisjoint(prepared[1][0]) and sum(len(p[0]) for p in prepared)==len(ids)
    windows = []
    for i in range(30):
        times = timestamp[i*N:(i+1)*N]
        normalized = clocks(times, np.random.default_rng(841900+i))
        window = dict(ordinal=i, offset=i*N, fold_results=[], interarrival={})
        for name,shape in normalized.items():
            increments = np.diff(shape)
            window['interarrival'][name] = dict(cv=float(increments.std()/increments.mean()),
                                                  simultaneous=float(np.mean(increments==0)))
        for fold_id,(held, estimate, gap) in enumerate(prepared):
            choices = np.random.default_rng(np.random.SeedSequence([841900+i,fold_id,1]))
            families = choices.choice(held, N)
            mapping = choices.integers(0,2,len(ids))
            results = {}
            for name,shape in normalized.items():
                arrivals = gap*shape
                assert arrivals[0]==0 and abs(arrivals[-1]-(N-1)*gap)<1e-6
                results[name] = {}
                for arm in ARMS:
                    rule = 'count' if arm=='count_metadata' else 'tokens'
                    donor = pref['mse' if arm=='remaining_history' else 'signed_metadata']
                    replicas = [replay(arrivals,families,placement,hardware,estimate,donor,rule,prefer_idle=True)
                                for placement in (mapping,1-mapping)]
                    results[name][arm]={k:mean(r[k] for r in replicas) for k in METRICS}
            window['fold_results'].append(results)
        windows.append(window)
    pooled, separately = {}, {}
    for pat in PATTERNS:
        by_fold = [[win['fold_results'][j][pat] for win in windows] for j in range(2)]
        separately[pat] = [summarize(x) for x in by_fold]
        run_means = [{a:{k:sum(len(p[0])*f[i][a][k] for p,f in zip(prepared,by_fold))/len(ids)
                         for k in METRICS} for a in ARMS} for i in range(len(windows))]
        pooled[pat] = summarize(run_means)
        pooled[pat]['interarrival']={k:mean(win['interarrival'][pat][k] for win in windows) for k in ('cv','simultaneous')}
    return dict(protocol=digest(OUT/'arrival-pattern-protocol.md'),physical_source=digest(OUT/'physical-swap-result.json'),
                timing_source=digest(SOURCE),forecast_source=digest(OUT/'queued-repair-results.json'),
                events_per_window=N, warmup=WARM, unused_source_arrivals=len(timestamp)-N*len(windows),
                windows=windows, summaries=pooled, summaries_by_fold=separately)


if __name__=='__main__':
    data=run()
    atomic_json(OUT/'arrival-pattern-results.json',data)
    for name,metrics in data['summaries'].items():
        print(name, 'p95 savings', {k:v['p95_ms'] for k,v in metrics['savings'].items()})
