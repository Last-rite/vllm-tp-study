"""Prospectively test the same 20% mode rule on new prompts in previously seen software families."""
import argparse
from array import array
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256

import numpy as np
from analysis.kv_cache_residency import read,digest
from analysis.kv_long_agent_external import keep,matching,data as external
from analysis.kv_long_agent_policy import roster
from analysis.kv_natural_count_calibration import FIT
from analysis.kv_natural_decision_loss import data
from analysis.kv_natural_fresh_mode import (STAGE as FRESH,FIRST,HIGH,STREAM,OUT,PRIVATE,collect,submit,save_packet,
                                           trial_paths,scan,decisions,price,private_rows,fingerprint)
from analysis.kv_natural_executor_calibration import INITIAL,INDEPENDENT
from analysis.kv_online_context_policy import context
from analysis.kv_rag_attention_transport import ratios
from analysis.kv_rag_transfer_eval import meta,pred

STAGE='natural-recurring-mode'
PROTO,PAST,TARGET,DESIGN,LOCK,TEST=trial_paths(STAGE)


def prepare():
    source=read(OUT/(FRESH+'-population.json'))['segments']
    original,held=roster();knownrows=held+external()+data()+read(FIRST)['rows']+read(HIGH)['rows']
    candidates=matching()[0]
    reserved={r['repo'] for r in candidates[352:]}
    known={r['repo'] for r in knownrows}-{r['repo'] for r in original}-reserved
    banned_prompts=set()
    for r in original+knownrows:
        if 'views' in r:
            banned_prompts.add(sha256(array('I',r['views']['Z']['tokens']).tobytes()).hexdigest())
        if 'target' in r:banned_prompts.add(r['target'])
    for t in read(INITIAL)['segments']+read(INDEPENDENT)['segments']:
        banned_prompts.update(private_rows(STREAM/(t+'.json.gz'))['views'])
    tags=sorted(source)
    fitted=read(FIT)['models']['metadata']
    def prob(r,v):
        o,h,z=[v[r[k]] for k in ('origin','last','target')]
        e=dict(length=r['length'],views=dict(A=o,B=o,A2=h,B2=h,Z=z))
        def pre(x):return tuple(x['tokens'][:x['start']])
        x=np.r_[meta(e)[0],np.log(ratios(e)[0]),context(pre(z),pre(o)),context(pre(z),pre(h)),
                np.log1p([r['length'],len(z['tokens']),z['start'],len(o['tokens']),o['start'],len(h['tokens']),h['start']])]
        return r['length']/r['N']*(1-float(np.clip(pred(fitted,x),0,1)))
    with ProcessPoolExecutor(max_workers=3) as p:
        segments=dict(p.map(scan,[(t,set(),set()) for t in tags]))
    histories={};priority=defaultdict(float);all_repos=set()
    for tag,s in segments.items():
        assert s['arrivals']==source[tag]['arrivals'] and s['segment_sha']==source[tag]['segment_sha']
        viable=[r for r in s['rows'] if r['repo'] in known and r['target'] not in banned_prompts]
        s['known_fresh_filter']={'before':len(s['rows']),'after':len(viable)}
        v=private_rows(STREAM/(tag+'.json.gz'))['views']
        for r in viable:
            h=r['prior'];histories[h]=r;all_repos.add(r['repo'])
            priority[h]=max(priority[h],prob(r,v))
        s['rows']=viable
    path=OUT/(STAGE+'-population.json')
    keep(path,dict(protocol=digest(PROTO),segments=segments,known_repos=len(known),actual_repos=len(all_repos),
        unique_excluded_target_hashes=len(banned_prompts),reserved_repos=len(reserved)))
    chosen=[];groups={}
    for g,make_high,cap in [('upper',True,96),('lower',False,64)]:
        ks=sorted([h for h in histories if (priority[h]>=.12)==make_high],key=lambda h:fingerprint('recurring-mode-history',h))
        selected=ks[:cap];groups[g]=dict(population=len(ks),sample=len(selected))
        for h in selected:
            e={k:v for k,v in histories[h].items() if k in ('tag','length','origin','last','unit','prior')}
            chosen.append(dict(e,stratum=g,inclusion=len(selected)/len(ks)))
    keep(DESIGN,dict(protocol=digest(PROTO),population=digest(path),rows=chosen,eligible_prior_pairs=len(histories),strata=groups))
    save_packet(PAST,DESIGN,chosen,True);print(groups,'repos',len(all_repos),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['prepare','prior','get-prior','decisions','target','get-target','price'])
    mode=p.parse_args().mode
    {'prepare':prepare,'prior':lambda:submit(PRIVATE/PAST,PAST,4) if read(DESIGN)['rows'] else None,
     'get-prior':lambda:collect(PRIVATE/PAST,PAST,DESIGN,'prior.json'),'decisions':lambda:decisions(STAGE),
     'target':lambda:submit(PRIVATE/TARGET,TARGET,5) if read(TEST)['rows'] else print('all dense'),
     'get-target':lambda:collect(PRIVATE/TARGET,TARGET,TEST,'anchor.json'),'price':lambda:price(STAGE)}[mode]()
