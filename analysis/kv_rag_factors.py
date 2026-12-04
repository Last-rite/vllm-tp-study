"""Quantify attention/drift contributions and numerical controls without exposing current data to routing."""
import argparse
from statistics import mean,median
import numpy as np

from analysis.kv_cache_residency import read,digest
from analysis.kv_overnight_device import prepare_inputs
from analysis.kv_overnight_screen import OUT,atomic_json
from analysis.kv_rag_transfer_eval import cases


def prepare():
    chosen=[dict(id=r['id'],length=r['length'],views=r['views']) for r in cases() if r['split']=='holdout']
    assert len(chosen)==16
    prepare_inputs('history',chosen,'factor')


def report():
    seal=read(OUT/'rag-fit-lock.json');es=[r for r in cases() if r['split']=='holdout']
    thresholds={m:d['threshold'] for m,d in seal['arms'].items()}
    raw=OUT/'factor-device-history-scores.npz';scores=OUT/'rag-device-reveal-scores.npz';priors=OUT/'rag-device-history-scores.npz'
    results={};checks={'prior_max_abs':0.,'target_max_abs':0.,'threshold_flag_mismatches':0};control={}
    with np.load(raw) as f,np.load(priors) as prior,np.load(scores) as target:
        for e in es:
            k=e['id']
            for w in 'AB':
                for v,orig,name in [('pp',prior,'prior'),('tt',target,'target')]:
                    a=f[k+'/'+w+'/'+v];b=orig[k+'/'+w]
                    checks[name+'_max_abs']=max(checks[name+'_max_abs'],float(np.abs(a-b).max()))
                    for tau in thresholds.values():checks['threshold_flag_mismatches']+=int(np.count_nonzero((a>tau)!=(b>tau)))
        assert checks['threshold_flag_mismatches']==0 and max(checks['prior_max_abs'],checks['target_max_abs'])<1e-6
        for method,tau in thresholds.items():
            per=[]
            for e in es:
                k=e['id']
                ys={v:[int((f[k+'/'+w+'/'+v]>tau).sum()) for w in 'AB'] for v in ('pp','tp','pt','tt')}
                per.append(ys)
            arms={};gap_errors={}
            for v in ('pp','tp','pt','tt'):
                err=[(r[v][0]-r[v][1])-(r['tt'][0]-r['tt'][1]) for r in per]
                gap_errors[v]=mean(abs(t) for t in err)
                arms[v]=dict(count_mae=mean(abs(a-b) for r in per for a,b in zip(r[v],r['tt'])),
                    signed_gap_mae=gap_errors[v],signed_gap_rmse=mean(t*t for t in err)**.5,
                    strict_rank_reversals=sum((r[v][0]-r[v][1])*(r['tt'][0]-r['tt'][1])<0 for r in per),
                    excess_rows_fixed_A_ties=mean(r['tt'][int(r[v][0]>r[v][1])]-min(r['tt']) for r in per))
            v=.5*(gap_errors['pp']-gap_errors['tp']+gap_errors['pt']-gap_errors['tt'])
            a=.5*(gap_errors['pp']-gap_errors['pt']+gap_errors['tp']-gap_errors['tt'])
            assert abs(v+a-gap_errors['pp'])<1e-10
            results[method]=dict(arms=arms,gap_mae_contributions=dict(value_drift=v,attention=a))
        interventions=[]
        for e in es[:8]:
            k=e['id'];mass=f[k+'/attention_mass'].tolist()
            rec=dict(id=k,attention_mass=mass,max_V_change={w:f[k+'/'+w+'/v_delta'].tolist() for w in ('A','B','Z')},thresholds={})
            all_scores=[np.stack([f[k+'/'+w+'/mode'+str(m)] for w in 'AB']) for m in range(3)]
            rec['max_abs_score_after_control']=float(abs(all_scores[0]-all_scores[2]).max())
            rec['median_ratio_before_to_short']=float(np.median(all_scores[1][all_scores[0]>0]/all_scores[0][all_scores[0]>0])) if (all_scores[0]>0).any() else None
            for name,tau in thresholds.items():
                flags=[s>tau for s in all_scores];ys=[f.sum(axis=1).astype(int).tolist() for f in flags]
                rec['thresholds'][name]=dict(failed=ys,flips_before=int((flags[0]!=flags[1]).sum()),flips_after=int((flags[0]!=flags[2]).sum()),
                    reversed_before=(ys[0][0]-ys[0][1])*(ys[1][0]-ys[1][1])<0)
            interventions.append(rec)
        control=dict(rows=interventions,mean_passage_attention=[mean(r['attention_mass'][m] for r in interventions) for m in range(3)],
                max_V_after=max(r['max_V_change'][w][2] for r in interventions for w in ('Z','A','B')),
                max_V_before=max(r['max_V_change'][w][1] for r in interventions for w in ('Z','A','B')),
                median_score_ratio_before=median(r['median_ratio_before_to_short'] for r in interventions if r['median_ratio_before_to_short'] is not None),
                max_score_after=max(r['max_abs_score_after_control'] for r in interventions),
                comparisons_per_arm=2*sum(e['length'] for e in es[:8]))
        control['flag_flips']={name:{k:sum(r['thresholds'][name][k] for r in interventions) for k in ('flips_before','flips_after','reversed_before')} for name in thresholds}
    return dict(protocol=digest(OUT/'factor-protocol.md'),scores=digest(raw),archived_reproduction=checks,
                factorial=results,length_intervention=control)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=('prepare','report'));a=p.parse_args()
    if a.stage=='prepare':prepare()
    else:
        res=report();atomic_json(OUT/'factor-results.json',res);print(res['factorial'])
