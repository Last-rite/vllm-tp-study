"""Apply the previously frozen 64-family coefficients to a strictly disjoint 64K cache population."""
import argparse
from statistics import mean

import numpy as np
from scipy.special import expit

from analysis.kv_cache_residency import read,digest
from analysis.kv_history_report import paired
from analysis.kv_overnight_device import prepare_inputs
from analysis.kv_overnight_screen import OUT,PRIVATE,atomic_json,private_rows
from analysis.kv_rag_attention_transport import ratios
from analysis.kv_rag_row_history import cohorts,row_features
from analysis.kv_rag_transfer_eval import meta,pred,select


def cases():
    seal=read(OUT/'capacity-transfer-cohort.json');raw=PRIVATE/'capacity-transfer-surrogate.json.gz'
    assert digest(raw)==seal['private'] and seal['inventory']['shared_complete_context_ids']==0
    xs=private_rows(raw);assert 32<=len(xs)<=96
    for f in ('passage','session_sha256','article_sha256','id'):
        assert len({e[f] for e in xs})==len(xs)
        assert not {e[f] for e in xs}&{e[f] for panel in cohorts() for e in panel}
    return xs


def prepare(stage):
    keys=('A','B','A2','B2') if stage=='history' else ('A','B','Z')
    rows=[dict(id=e['id'],length=e['length'],views={w:e['views'][w] for w in keys}) for e in cases()]
    prepare_inputs(stage,rows,'capacity-transfer',None if stage=='history' else digest(OUT/'capacity-transfer-lock.json'))


def freeze():
    xs=cases();base=read(OUT/'row-history-lock.json');p=OUT/'capacity-transfer-device-history-scores.npz'
    assert digest(p)==read(OUT/'capacity-transfer-device-history-accounting.json')['scores_sha256']
    arms={}
    with np.load(p) as hist:
        assert set(hist.files)=={e['id']+'/'+w for e in xs for w in 'AB'}
        for name,trained in base['arms'].items():
            tau=trained['threshold'];locked=[]
            for e in xs:
                k=e['id'];z=e['views']['Z'];s=np.column_stack([meta(e),np.log(ratios(e))])
                counts={m:[] for m in trained['models']};rates=[];anchor=[]
                for w in 'AB':
                    vec=hist[k+'/'+w]
                    assert vec.shape==(e['length'],3) and np.isfinite(vec).all()
                    features=row_features(e,w,vec,base['scales'],tau)
                    for a,m in trained['models'].items():counts[a].append(float(expit(pred(m,features[a])).sum()))
                    rates.append(float((vec[:,0]>tau).mean()))
                    anchor.append(bool(set(z['tokens'][-32:]) & set(e['views'][w+'2']['tokens'][-32:])))
                gap={a:u-v for a,(u,v) in counts.items()}
                gap['signed_metadata']=float(pred(trained['signed_metadata'],s[0]-s[1]))*e['length']
                fallback=int(s[0,0]<s[1,0])
                choices={a:select(g,fallback) for a,g in gap.items()}
                assert all(choices[a]==1-select(-g,1-fallback) for a,g in gap.items())
                distance=len(z['tokens'])-15.5-z['start']-(e['length']+1)/2
                locked.append(dict(id=k,choices=choices,gaps=gap,counts=counts,settings=dict(long=len(z['tokens'])>=4500,
                        far=distance>=2048,anchors_overlap=all(anchor),prior_disagreement=abs(rates[0]-rates[1])>=.10)))
            arms[name]=dict(threshold=tau,rows=locked)
    return dict(frozen_fit=digest(OUT/'row-history-lock.json'),protocol=digest(OUT/'capacity-transfer-protocol.md'),
                roster=digest(OUT/'capacity-transfer-cohort.json'),histories=digest(p),arms=arms)


def group(rows):
    if not rows:return {'n':0}
    effects={};stats={}
    for a in rows[0]['choices']:
        values=[r['failed'][r['choices'][a]]-r['failed'][r['choices']['mse']] for r in rows]
        effects[a]=dict(saving=paired(values),switches=sum(r['choices'][a]!=r['choices']['mse'] for r in rows),
                       wins=sum(x>0 for x in values),losses=sum(x<0 for x in values))
        stats[a]=dict(oracle_gap=mean(r['failed'][r['choices'][a]]-min(r['failed']) for r in rows),
                  signed_mae=mean(abs(r['gaps'][a]-(r['failed'][0]-r['failed'][1])) for r in rows))
    return dict(n=len(rows),effects=effects,arms=stats,mean_donor_gap=mean(abs(r['failed'][0]-r['failed'][1]) for r in rows))


def report():
    lock=read(OUT/'capacity-transfer-lock.json');path=OUT/'capacity-transfer-device-reveal-scores.npz';out={}
    assert digest(path)==read(OUT/'capacity-transfer-device-reveal-accounting.json')['scores_sha256']
    with np.load(path) as scores:
        for name,a in lock['arms'].items():
            rows=[]
            for r in a['rows']:
                f=[int(np.count_nonzero(scores[r['id']+'/'+w]>a['threshold'])) for w in 'AB']
                rows.append(dict(r,failed=f))
            overall=group(rows);eff=overall['effects']
            ok=all(eff[a]['saving']['family_bootstrap_95'][0]>0 and eff[a]['wins']+eff[a]['losses']>=8 for a in ('row_metadata','signed_metadata'))
            settings={k:{str(v):group([r for r in rows if r['settings'][k]==v]) for v in (True,False)} for k in rows[0]['settings']}
            out[name]=dict(overall=overall,settings=settings,rows=rows,passes_gate=ok)
    return dict(lock=digest(OUT/'capacity-transfer-lock.json'),target=digest(path),arms=out)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=('history','freeze','reveal','report'));s=p.parse_args().stage
    if s in ('history','reveal'):prepare(s)
    else:
        d=freeze() if s=='freeze' else report();name='lock' if s=='freeze' else 'results';atomic_json(OUT/('capacity-transfer-'+name+'.json'),d);print(name)
