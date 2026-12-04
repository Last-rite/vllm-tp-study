"""Validate and time the joint router using existing numeric stand-ins for unfinished histories."""
from contextlib import ExitStack
from itertools import permutations
import os
from pathlib import Path
import time

import numpy as np

from analysis.kv_cache_residency import read, digest
from analysis.kv_history_report import paired
from analysis.kv_multiple_policy import FIT, lock, open_inputs
from analysis.kv_overnight_screen import OUT, atomic_json
from harness.kv_long_dispatch import prepare_worker
from harness.kv_multi_dispatch import score_request


ARMS=('signed_metadata','row_metadata','mse')


def standins(tasks):
    mapping={}
    for cohort,archive in [('rag-transfer','row-history'),('transport','row-history'),('row-history','row-history'),('capacity-transfer','capacity-transfer')]:
        for row in read(OUT/(cohort+'-cohort.json'))['rows']:
            assert row['passage'] not in mapping
            mapping[row['passage']]=archive,row['id']
    arrays={};sources={}
    with ExitStack() as stack:
        archives={}
        for name in ('row-history','capacity-transfer'):
            fname=OUT/(name+'-device-history-scores.npz')
            assert digest(fname)==read(OUT/(name+'-device-history-accounting.json'))['scores_sha256']
            sources[name]=digest(fname)
            archives[name]=stack.enter_context(np.load(fname))
        for task in tasks:
            for s in task['spans']:
                archive,old=mapping[s['passage']]
                for w in 'AB':
                    arr=archives[archive][old+'/'+w]
                    assert arr.shape==(s['length'],3)
                    arrays[s['id']+'/'+w]=arr
    return arrays,sources


def reverse_inputs(tasks,arrays):
    swap={'Z':'Z','A':'B','B':'A','A2':'B2','B2':'A2'}
    tasks=[dict(r,spans=[dict(s,views={w:s['views'][other] for w,other in swap.items()}) for s in r['spans']]) for r in tasks]
    return tasks,{k[:-1]+('B' if k[-1]=='A' else 'A'):v for k,v in arrays.items()}


def compile_rows(tasks,raw,program,t):
    cfg=program['operating_points'][t];m=cfg['models']
    fits={arm:({'signed_coef':np.array(m[arm]['coef']),'signed_intercept':m[arm]['intercept']} if arm=='signed_metadata'
               else {'row_coef':np.array(m[arm]['coef']),'row_intercept':m[arm]['intercept']}) for arm in ARMS}
    rows=[]
    for req in tasks:
        spans=[]
        for span in req['spans']:
            v=span['views']
            ws=[prepare_worker(v[w],v[w+'2'],raw[span['id']+'/'+w],program['scales'][0],cfg['tau']) for w in 'AB']
            spans.append((dict(v['Z'],length=span['length']),ws))
        rows.append(spans)
    return rows,fits


def measure():
    start_affinity=sorted(os.sched_getaffinity(0))
    os.sched_setaffinity(0,{9 if 9 in start_affinity else start_affinity[-1]})
    _,tasks=open_inputs();prog=read(FIT)
    raw,src=standins(tasks);checks=0;max_error=0
    for rev,(items,arrays) in enumerate(((tasks,raw),reverse_inputs(tasks,raw))):
        reference=lock(items,arrays,prog)
        for t in prog['operating_points']:
            rows,fits=compile_rows(items,arrays,prog,t)
            for example,r in zip(rows,reference[t],strict=True):
                for arm in ARMS:
                    for order in (example,example[::-1]):
                        worker,gap=score_request(arm,order,fits[arm])
                        max_error=max(max_error,abs(gap-r['decision']['gaps'][arm]))
                        assert worker==r['decision']['choices'][arm] and abs(gap-r['decision']['gaps'][arm])<.001
                        checks+=1
    rows,fits=compile_rows(tasks,raw,prog,'development_median')
    rng=np.random.default_rng(190681);orders=list(permutations(ARMS))
    wall={a:[[] for _ in rows] for a in ARMS};cpu={a:[[] for _ in rows] for a in ARMS}
    for rep in range(90):
        for j in rng.permutation(len(rows)):
            for arm in orders[(rep+j)%len(orders)]:
                wall0=time.perf_counter_ns();cpu0=time.thread_time_ns()
                score_request(arm,rows[j],fits[arm])
                elapsed_cpu=(time.thread_time_ns()-cpu0)/1000
                elapsed_wall=(time.perf_counter_ns()-wall0)/1000
                if rep>=10:
                    wall[arm][j].append(elapsed_wall);cpu[arm][j].append(elapsed_cpu)
    stats={};medians={}
    for arm in ARMS:
        medians[arm]=np.median(wall[arm],axis=1)
        stats[arm]=dict(p50_wall_us=float(np.median(wall[arm])),p95_wall_us=float(np.quantile(wall[arm],.95)),
                        p50_thread_us=float(np.median(cpu[arm])),family_median_wall_us=medians[arm].tolist())
    delta={arm:paired((medians['mse']-medians[arm]).tolist()) for arm in ARMS[:-1]}
    model=next(s.split(':',1)[1].strip() for s in Path('/proc/cpuinfo').read_text().splitlines() if s.startswith('model name'))
    return dict(protocol=digest(OUT/'multi-dispatch-cost-protocol.md'),fit=digest(FIT),standin_sources=src,
                implementation={n:digest(Path('harness')/n) for n in ('kv_long_dispatch.py','kv_multi_dispatch.py')},
                cpu=model,process_affinity=sorted(os.sched_getaffinity(0)),numpy=np.__version__,arms=stats,mse_increment_us=delta,
                paired_parity_checks=checks,max_gap_error=max_error,timed_calls_per_arm=24*80,geometry_requests=24,
                workload='real incoming tokens with numeric histories borrowed from other inputs for timing only')


if __name__=='__main__':
    d=measure();atomic_json(OUT/'multi-dispatch-cost-results.json',d)
    print(d['paired_parity_checks'],d['max_gap_error'],[(a,d['arms'][a]['p50_wall_us']) for a in ARMS],d['mse_increment_us'])
