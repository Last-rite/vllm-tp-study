"""Verify the online implementation against sealed choices and measure CPU routing overhead."""
import argparse
import platform
from pathlib import Path
import time
from statistics import mean

import numpy as np
from analysis.kv_cache_residency import read,digest
from analysis.kv_history_report import paired
from analysis.kv_overnight_screen import OUT,atomic_json
from analysis.kv_rag_row_history import cohorts
from analysis.kv_capacity_transfer import cases as capacity_cases
from harness.kv_long_dispatch import prepare_worker,score,coefficients


def prepared(panel):
    base=read(OUT/'row-history-lock.json');arm=base['arms']['development_median']
    history='row-history' if panel=='original' else 'capacity-transfer'
    cases=cohorts()[1] if panel=='original' else capacity_cases()
    chosen=read(OUT/(history+'-lock.json'))['arms']['development_median']['rows']
    assert [r['id'] for r in chosen]==[e['id'] for e in cases]
    rows=[];diff={a:0. for a in ('mse','signed_metadata')};fit=coefficients(arm)
    with np.load(OUT/(history+'-device-history-scores.npz')) as past:
        for e,r in zip(cases,chosen):
            v=e['views'];n=e['length'];z=dict(v['Z'],length=n)
            ws=[prepare_worker(v[w],v[w+'2'],past[e['id']+'/'+w],base['scales'][0],arm['threshold']) for w in 'AB']
            for a in diff:
                pick,g=score(a,z,ws,fit);assert pick==r['choices'][a]
                previous=r['gap'][a] if 'gap' in r else r['gaps'][a]
                diff[a]=max(diff[a],abs(g-previous))
            rows.append((z,ws,fit))
    assert max(diff.values())<.001
    return rows,diff


def measure(panel):
    rows,diff=prepared(panel);rng=np.random.default_rng(231204)
    sizes=len(rows);arms=('signed_metadata','mse');duration={a:[[] for _ in rows] for a in arms}
    for rep in range(51):
        for j in rng.permutation(sizes):
            z,ws,m=rows[j]
            for a in (arms if (rep+j)%2 else arms[::-1]):
                start=time.perf_counter_ns();score(a,z,ws,m);elapsed=(time.perf_counter_ns()-start)/1000
                if rep:duration[a][j].append(elapsed)
    data={a:dict(mean_us=mean(v for row in dur for v in row),p50_us=float(np.median(dur)),p95_us=float(np.quantile(dur,.95)),
               family_median_us=np.median(dur,axis=1).tolist()) for a,dur in duration.items()}
    extra=np.subtract(data['mse']['family_median_us'],data['signed_metadata']['family_median_us'])
    try:
        cpu=next(l.split(':',1)[1].strip() for l in open('/proc/cpuinfo') if l.startswith('model name'))
    except (OSError,StopIteration):cpu=platform.machine()
    return dict(protocol=digest(OUT/'dispatch-cost-protocol.md'),implementation=digest(Path('harness/kv_long_dispatch.py')),cpu=cpu,
          numpy=np.__version__,cases=sizes,measured_calls_per_arm=sizes*50,maximum_gap_error=diff,arms=data,
          incremental_family_median_us=paired(extra.tolist()))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('panel',choices=('original','capacity'));a=p.parse_args()
    d=measure(a.panel);atomic_json(OUT/('dispatch-cost-'+a.panel+'.json'),d);print(d['incremental_family_median_us'])
