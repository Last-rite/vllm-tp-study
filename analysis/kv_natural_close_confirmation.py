"""Confirm the original close-cost gate, with matched order metadata at the same gate."""
import argparse
import numpy as np
from analysis.kv_cache_residency import digest,read
from analysis.kv_history_report import paired
from analysis.kv_long_agent_external import keep,observations
from analysis.kv_long_agent_policy import SEAL
from analysis.kv_long_input_settings import CUT
from analysis.kv_natural_decision_loss import LAYOUT,LOCK,JOINT,COHORT,data
from analysis.kv_natural_order_transport import FIT,feature
from analysis.kv_online_context_policy import features
from analysis.kv_overnight_screen import OUT
from analysis.kv_rag_transfer_eval import pred,select
from analysis.kv_selective_work import TAU
from analysis.kv_wrapped_quality_policy import signed_input

PROTO=OUT/'natural-close-confirmation-protocol.md'
CHOICES=OUT/'natural-close-confirmation-choices.json'


def lock():
    assert CHOICES.exists() or not (OUT/(LAYOUT+'-device-reveal-scores.npz')).exists()
    p,obs=observations('history',LAYOUT,data,LOCK)
    fit=read(SEAL)['models']['development_median']['fit'];cut=read(CUT)['gap'][0];order=read(FIT)['models']['order']
    rows=[]
    for e in data():
        v=features(e,obs,TAU);fb=signed_input(e)[1]
        g={name:e['length']*float(pred(fit[key],v[key])) for key,name in [('context','base'),('context_history','history')]}
        g['order']=e['length']*float(pred(order,feature(e,obs)['order']))
        c={name:select(val,fb) for name,val in g.items()};close=abs(g['base'])<=cut
        c['close_history']=c['history'] if close else c['base'];c['close_order']=c['order'] if close else c['base']
        rows.append(dict(id=e['id'],close=bool(close),gaps=g,choices=c))
    keep(CHOICES,dict(protocol=digest(PROTO),cohort=digest(COHORT),history=digest(p),fit=digest(SEAL),order=digest(FIT),thresholds=digest(CUT),rows=rows))


def report():
    assert read(JOINT)['close']==digest(CHOICES)
    p,obs=observations('reveal',LAYOUT,data,JOINT);priced=[]
    for r in read(CHOICES)['rows']:
        y=[int((obs[r['id']+'/'+w]>TAU).sum()) for w in 'AB']
        priced.append(dict(r,true=y,r={k:y[w]-min(y) for k,w in r['choices'].items()}))
    cols={}
    for key,rs in [('all',priced),('close',[r for r in priced if r['close']]),('far',[r for r in priced if not r['close']])]:
        effects={}
        for a,b in [('base','close_history'),('base','history'),('base','order'),('base','close_order'),('close_order','close_history')]:
            d=np.array([r['r'][a]-r['r'][b] for r in rs]);assert len(rs)>1
            effects[b+'_over_'+a]=dict(saved=paired(d.tolist()),wins=int(np.sum(d>0)),losses=int(np.sum(d<0)),
                         switches=sum(r['choices'][a]!=r['choices'][b] for r in rs),largest_win=int(max(d)),largest_loss=int(min(d)),
                         without_largest_win=float((sum(d)-max(d))/(len(d)-1)),without_largest_loss=float((sum(d)-min(d))/(len(d)-1)))
        cols[key]=dict(n=len(rs),effects=effects,regret={a:paired([r['r'][a] for r in rs]) for a in rs[0]['choices']},
                       oracle_headroom_at_least={str(k):sum(r['r']['base']>=k for r in rs) for k in (1,5,32)})
    primary=cols['all']['effects']['close_history_over_base']['saved']
    keep(OUT/'natural-close-confirmation-results.json',dict(choices=digest(CHOICES),target=digest(p),report=cols,
              replicated=primary['mean']>0 and primary['family_bootstrap_95'][0]>0))
    print('third-cohort close gate',primary)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['lock','report']);{'lock':lock,'report':report}[p.parse_args().action]()
