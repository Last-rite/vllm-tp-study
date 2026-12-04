"""Lock metadata-only rankings across both spans before any verifier collection."""
from statistics import mean
import numpy as np
from scipy.special import expit

from analysis.kv_cache_residency import digest,read
from analysis.kv_multiple_policy import COHORT,FIT,open_inputs
from analysis.kv_overnight_screen import OUT,atomic_json
from analysis.kv_rag_row_history import metadata_rows
from analysis.kv_rag_transfer_eval import pred,select
from analysis.kv_wrapped_quality_policy import signed_input


def run():
    cohort,tasks=open_inputs();program=read(FIT)
    assert program['cohort']==digest(COHORT)
    arms={}
    for t,cfg in program['operating_points'].items():
        m=cfg['models'];requests=[]
        for req in tasks:
            spans=[]
            for s in req['spans']:
                n=s['length'];x,fallback=signed_input(s)
                values=[float(expit(pred(m['row_metadata'],metadata_rows(s,w))).sum()) for w in 'AB']
                gap=dict(signed_metadata=float(pred(m['signed_metadata'],x))*n,row_metadata=values[0]-values[1])
                spans.append(dict(id=s['id'],n=n,gap=gap,suffix_difference=float(x[0]),fallback=fallback))
            longer=sorted(spans,key=lambda s:(-s['n'],s['id']))[0]
            summed_fallback=int(sum(s['suffix_difference'] for s in spans)<0);policies={}
            for name in ('signed_metadata','row_metadata'):
                a,b=[s['gap'][name] for s in spans]
                policies[name]=dict(sum_gap=a+b,sum_worker=select(a+b,summed_fallback),
                                     longer_worker=select(longer['gap'][name],longer['fallback']),
                                     opposite_nonzero=a*b<0,retained_gap=abs(a+b)/(abs(a)+abs(b)) if abs(a)+abs(b)>0 else None)
            requests.append(dict(id=req['id'],spans=spans,policies=policies))
        summary={}
        for name in ('signed_metadata','row_metadata'):
            p=[r['policies'][name] for r in requests];ratios=[x['retained_gap'] for x in p if x['retained_gap'] is not None]
            summary[name]=dict(opposite=sum(x['opposite_nonzero'] for x in p),
                              aggregate_changes=sum(x['sum_worker']!=x['longer_worker'] for x in p),
                              mean_absolute_gap_retained=mean(ratios) if ratios else None,ratio_cases=len(ratios),
                              mean_abs_sum_rows=mean(abs(x['sum_gap']) for x in p))
        both=sum(r['policies']['signed_metadata']['sum_worker']!=r['policies']['row_metadata']['sum_worker'] for r in requests)
        arms[t]=dict(articles=len(requests),rows=requests,disagreement_between_baselines=both,summary=summary)
    return dict(protocol=digest(OUT/'multi-passage-metadata-protocol.md'),cohort=digest(COHORT),fit=digest(FIT),arms=arms)


if __name__=='__main__':
    d=run();path=OUT/'multi-passage-metadata-lock.json'
    if path.exists():assert read(path)==d
    else:atomic_json(path,d)
    for t,v in d['arms'].items():print(t,v['disagreement_between_baselines'],v['summary'])
