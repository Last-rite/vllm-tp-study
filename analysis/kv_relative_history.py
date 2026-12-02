"""Measure within-row transfer separately from the routing headroom between donors."""
from collections import Counter
from statistics import mean

import numpy as np

from analysis.kv_cache_residency import digest, read
from analysis.kv_history_report import paired
from analysis.kv_overnight_screen import OUT, atomic_json


def divide(num, den):
    return num/den if den else None


def row_transfer(past, current):
    assert past.dtype==current.dtype==bool and past.shape==current.shape and past.shape[0]==2
    old=past[0].astype(int)-past[1]; new=current[0].astype(int)-current[1]
    c=Counter()
    c['rows']=len(old); c['historical_disagree']=int(np.count_nonzero(old));c['current_disagree']=int(np.count_nonzero(new))
    c['same_direction']=int((old*new>0).sum());c['reversed']=int((old*new<0).sum())
    c['newly_different']=int(((old==0)&(new!=0)).sum());c['became_tied']=int(((new==0)&(old!=0)).sum())
    c['both_tied']=int(((old==0)&(new==0)).sum())
    assert sum(c[k] for k in ('same_direction','reversed','newly_different','became_tied','both_tied'))==len(old)
    c['past_failed_options']=int(past.sum());c['past_passed_options']=int((~past).sum())
    c['now_fail_given_past_fail']=int((past&current).sum());c['now_fail_given_past_pass']=int(((~past)&current).sum())
    return dict(c)


def rates(c):
    a=divide(c['now_fail_given_past_fail'],c['past_failed_options']); b=divide(c['now_fail_given_past_pass'],c['past_passed_options'])
    return dict(absolute_selectivity=(a-b if (a is not None and b is not None) else None),
                current_failure_given_past_failure=a,current_failure_given_past_pass=b,
                differential_selectivity=divide(c['same_direction']-c['reversed'],c['historical_disagree']),
                decisive_agreement=divide(c['same_direction'],c['same_direction']+c['reversed']),
                current_disagreement=c['current_disagree']/c['rows'],historical_disagreement=c['historical_disagree']/c['rows'])


def confidence(values):
    x=[v for v in values if v is not None];return dict(families=len(x),**paired(x)) if x else dict(families=0)


def panel(tag,threshold):
    outcomes=read(OUT/(tag+'-results.json'))['arms']['development_median']['rows']
    scores={t:OUT/(tag+'-device-'+t+'-scores.npz') for t in ('history','reveal')}
    rows=[];totals=Counter()
    for stage,p in scores.items():assert digest(p)==read(OUT/(tag+'-device-'+stage+'-accounting.json'))['scores_sha256']
    with np.load(scores['history']) as h, np.load(scores['reveal']) as z:
        for r in outcomes:
            keys=[r['id']+'/'+w for w in 'AB']
            past=np.array([h[k][:,0]>threshold for k in keys]);current=np.array([z[k]>threshold for k in keys]);f=current.sum(1)
            assert f.tolist()==r['failed']
            counts=row_transfer(past,current);totals.update(counts);metrics=rates(counts)
            for arm in ('signed_metadata','row_metadata','mse'):
                chosen=f[r['choices'][arm]];metrics['headroom_'+arm]=int(chosen-f.min())
                if arm!='mse':
                    gain=int(chosen-f[r['choices']['mse']]);metrics['gain_'+arm]=gain
                    metrics['positive_gain_'+arm]=max(0,gain);metrics['foregone_'+arm]=max(0,-gain)
            rows.append(dict(id=r['id'],metrics=metrics,counts=counts))
    return dict(families=len(rows), rows=rows, totals=dict(totals),pooled_rates=rates(totals),
                family_means={k:confidence([r['metrics'][k] for r in rows]) for k in rows[0]['metrics']})


def run():
    tags=('row-history','capacity-transfer');thresholds=[read(OUT/(t+'-lock.json'))['arms']['development_median']['threshold'] for t in tags]
    assert thresholds[0]==thresholds[1]
    small,large=[panel(t,thresholds[0]) for t in tags]
    assert not {r['id'] for r in small['rows']}&{r['id'] for r in large['rows']}
    rng=np.random.default_rng(39075);diff={}
    for k in small['family_means']:
        def samples(p):
            vals=[r['metrics'][k] for r in p['rows'] if r['metrics'][k] is not None]
            return rng.choice(vals,(20000,len(vals)),replace=True).mean(1)
        delta=samples(large)-samples(small)
        diff[k]=dict(mean=large['family_means'][k]['mean']-small['family_means'][k]['mean'],
                     independent_article_95=np.quantile(delta,[.025,.975]).tolist())
    return dict(protocol=digest(OUT/'relative-history-protocol.md'),threshold=thresholds[0],small=small,large=large,large_minus_small=diff)


if __name__=='__main__':
    d=run();atomic_json(OUT/'relative-history-results.json',d)
    for k in ('absolute_selectivity','differential_selectivity','decisive_agreement','current_disagreement','headroom_signed_metadata','headroom_row_metadata','headroom_mse','positive_gain_signed_metadata','foregone_signed_metadata','gain_signed_metadata'):
        print(k,*(round(d[g]['family_means'][k]['mean'],4) for g in ('small','large')),d['large_minus_small'][k])
