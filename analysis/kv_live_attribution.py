"""Attribute the measured client percentile on each arm and run fixed-route placebo replays."""
from collections import defaultdict
from statistics import mean
import numpy as np
from analysis.kv_cache_residency import read,digest
from analysis.kv_actual_queue import inputs
from analysis.kv_overnight_screen import OUT,atomic_json

FIELDS=['scheduled','decision_start','decided','worker_start','worker_end','received']
PARTS=['client_late','router_cpu','queue_and_handoff','worker_service','return']


def observed(rows):
    r=rows[8:]
    ns=np.array([[x[k] for k in FIELDS] for x in r],dtype=np.int64)
    parts=np.diff(ns,axis=1)*1e-6
    assert (parts>=0).all()
    latency=(ns[:,-1]-ns[:,0])*1e-6
    ordered=latency.argsort(kind='stable')
    lo,hi=ordered[52:54]
    # NumPy linear 95th percentile of 56 scored arrivals has fractional rank 52.25.
    contributions=.75*parts[lo]+.25*parts[hi]
    assert abs(contributions.sum()-np.quantile(latency,.95))<1e-8
    return dict(p95=float(contributions.sum()),parts_ms=dict(zip(PARTS,contributions.tolist())),
                tail_requests=[r[lo]['ix'],r[hi]['ix']],tail_families=[r[lo]['f'],r[hi]['f']],
                mean_ms=dict(zip(PARTS,parts.mean(0).tolist())))


def fixed_replay(rows,service):
    end=[0.,0.];lat=[]
    for r in rows:
        dest=r['rank'];arrival=r['scheduled']*1e-6
        end[dest]=max(end[dest],arrival)+service(r)
        lat.append(end[dest]-arrival)
    return float(np.quantile(lat[8:],.95))


def run():
    ra=OUT/'live-pilot-0-raw.json';raw=read(ra);summ=read(OUT/'live-pilot-0-summary.json')
    assert digest(ra)==summ['raw']
    _,timings,_=inputs()
    family_base=timings.mean((1,2))
    medrank=timings.mean(2)
    output=defaultdict(dict)
    for block in raw['blocks']:
        rows=block['rows'];arm=block['arm'];seed=str(block['seed']);d=observed(rows)
        assert abs(d['p95']-summ['seeds'][seed][arm]['p95_ms'])<1e-8
        scenarios={'own_services':lambda r:(r['worker_end']-r['worker_start'])*1e-6,
                   'independent_measured':lambda r:timings[r['f'],r['rank'],r['logical']],
                   'family_and_rank_no_donor':lambda r:medrank[r['f'],r['rank']],
                   'family_only':lambda r:family_base[r['f']],'constant':lambda r:float(family_base.mean())}
        d['replay_ms']={k:fixed_replay(rows,v) for k,v in scenarios.items()};output[seed][arm]=d
    contrasts={}
    for seed,arms in output.items():
        h=arms['mse'];m=arms['signed_metadata']
        diff=lambda key:{p:h[key][p]-m[key][p] for p in h[key]}
        value=h['p95']-m['p95'];parts=diff('parts_ms');assert abs(sum(parts.values())-value)<1e-7
        contrasts[seed]=dict(p95_history_minus_metadata_ms=value,component_ms=parts,
                             overlap_in_two_percentile_requests=len(set(h['tail_requests'])&set(m['tail_requests'])),
                             replay_history_minus_metadata_ms=diff('replay_ms'))
    avg={k:mean(c['component_ms'][k] for c in contrasts.values()) for k in PARTS}
    return dict(raw=digest(ra),physical_swap=digest(OUT/'physical-swap-device-0.json'),method='post-hoc measured tail decomposition and fixed-route FIFO replay',
                blocks=output,contrasts=contrasts,mean_contribution_ms=avg)


if __name__=='__main__':
    d=run();atomic_json(OUT/'live-tail-attribution.json',d)
    print(d['mean_contribution_ms'])
    for k,v in d['contrasts'].items():print(k,v['replay_history_minus_metadata_ms'])
