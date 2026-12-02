"""Quantify how much a common prior question could help under a fixed target prefix."""
import argparse
from statistics import mean
import numpy as np
from analysis.kv_cache_residency import digest,read
from analysis.kv_history_report import paired
from analysis.kv_overnight_screen import OUT,atomic_json


ROOT=OUT/'cpu-question'


def capture(case):
    q=read(case/'decision.json');path=case/'current.npz'
    if digest(path)!=read(case/'result.json')['target']:raise ValueError('target file changed')
    arm={}
    with np.load(path) as z:
        # Open only the two hypothetical earlier observations in this stage.
        for k,m in q['thresholds'].items():
            counts=[int(np.count_nonzero(z['C'+w]>m['tau'])) for w in 'AB']
            choices={a:int(counts[0]>counts[1]) if counts[0]!=counts[1] else m['variants'][a]['signed_metadata'] for a in 'AB'}
            arm[k]=dict(previous_c_counts=counts,choices=choices)
    return dict(id=q['id'],source=digest(path),past_decision=digest(case/'decision.json'),arms=arm,protocol=digest(OUT/'common-question-control.md'))


def measure(case,lock):
    current=read(case/'result.json');res={}
    assert current['id']==lock['id'] and current['target']==lock['source']
    for k,r in lock['arms'].items():
        z=current['outcomes'][k];fa,fb=(np.array(z[i]['failed']) for i in 'AB')
        gap=[int(v[0]-v[1]) for v in (fa,fb)]
        calibrated=mean(float(z[v]['failed'][r['choices'][v]]) for v in 'AB')
        e={m:mean(float(z[v]['failed'][z[v]['choices'][m]]) for v in 'AB')-calibrated for m in ('signed_metadata','row_metadata','mse','follow_question')}
        res[k]=dict(calibrated_gain=e,strict_oracle_switch=gap[0]*gap[1]<0,
                    oracle_question_gain_over_best_fixed=float(np.min((fa+fb)/2) - (fa.min()+fb.min())/2),
                    common_count_tie=r['previous_c_counts'][0]==r['previous_c_counts'][1])
    return dict(id=lock['id'],lock=digest(case/'common-C-lock.json'),thresholds=res)


def update():
    rows=[]
    for path in sorted(ROOT.glob('case-*/result.json')):
        case=path.parent;seal=case/'common-C-lock.json';lock=capture(case)
        if seal.exists():assert read(seal)==lock
        else:atomic_json(seal,lock)
        rows.append(measure(case,lock))
    assert len({r['id'] for r in rows})==len(rows)
    groups={}
    if rows:
        for k in rows[0]['thresholds']:
            xs=[r['thresholds'][k] for r in rows]
            groups[k]=dict(families=len(xs),strict_oracle_switches=sum(r['strict_oracle_switch'] for r in xs),
                           common_count_ties=sum(r['common_count_tie'] for r in xs),
                           oracle_question_gain_over_best_fixed=paired([r['oracle_question_gain_over_best_fixed'] for r in xs]),
                           calibrated_gain={m:paired([r['calibrated_gain'][m] for r in xs]) for m in xs[0]['calibrated_gain']})
    return dict(protocol=digest(OUT/'common-question-control.md'),rows=rows,groups=groups)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.parse_args();d=update()
    if d['rows']:atomic_json(OUT/'common-question-results.json',d)
    print('complete articles',len(d['rows']))
