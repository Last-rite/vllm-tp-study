"""Apply the locked eight-stream router to independently reached 32-stream heldout SWE repositories."""
import argparse
from collections import defaultdict
import numpy as np
from scipy.special import expit
from analysis.kv_cache_residency import digest,read
from analysis.kv_history_report import paired
from analysis.kv_long_agent_policy import COHORT as ORIGINAL,SEAL as MODEL
from analysis.kv_long_agent_replication import PUB,ROOT as INPUT
from analysis.kv_online_context_policy import features
from analysis.kv_overnight_device import prepare_inputs,stage_dir
from analysis.kv_overnight_screen import PRIVATE,OUT,atomic_json,fingerprint,private_rows
from analysis.kv_rag_row_history import row_features
from analysis.kv_rag_transfer_eval import pred,select
from analysis.kv_wrapped_quality_policy import signed_input

PROTO=OUT/'long-agent-independent-analysis.md'
COHORT=OUT/'long-agent-independent-roster.json'
LOCK=OUT/'long-agent-independent-choices.json'
RAW=PRIVATE/'long-agent-independent.json.gz'
LAYOUT='long-agent-external'


def keep(path,data):
    if path.exists():assert data==read(path)
    else:atomic_json(path,data)


def matching():
    primary=read(ORIGINAL);banned_repo={r['repo'] for r in primary['rows']};banned_tool={r['unit'] for r in primary['rows']}
    segs=sorted(PUB.glob('*.json'));assert len(segs)==264
    edges=defaultdict(dict);counts=defaultdict(int);source={}
    for f in segs:
        d=read(f);source[f.name]=digest(f)
        for r in d['candidates']:
            counts['candidates']+=1
            if r['repo'] in banned_repo:
                counts['primary_repo']+=1;continue
            if r['unit'] in banned_tool:
                counts['primary_tool_after_repo_filter']+=1;continue
            counts['eligible_examples']+=1
            g=edges[r['repo']];key=r['unit']
            if key not in g or g[key]['id']>r['id']:g[key]=r
    matches={}
    def add(repo,seen):
        for unit in sorted(edges[repo],key=lambda u:edges[repo][u]['id']):
            if unit in seen:continue
            seen.add(unit)
            if unit not in matches or add(matches[unit],seen):
                matches[unit]=repo;return True
        return False
    for repo in sorted(edges,key=lambda x:fingerprint('independent-agent-repo-v1',x)):add(repo,set())
    chosen=[edges[repo][u] for u,repo in matches.items()]
    chosen.sort(key=lambda v:fingerprint('external-agent-cap-v1',v['repo']))
    return chosen,segs,source,counts


def materialize(chosen,segs):
    order={r['id']:i for i,r in enumerate(chosen)}
    full=[]
    for f in segs:
        doc=read(f)
        if not any(r['id'] in order for r in doc['candidates']):continue
        gz=INPUT/(f.name+'.gz');assert digest(gz)==doc['private']
        full.extend(r for r in private_rows(gz) if r['id'] in order)
    full.sort(key=lambda r:order[r['id']]);assert [r['id'] for r in full]==list(order)
    assert len({r['repo'] for r in full})==len({r['unit'] for r in full})==len(full)
    return full


def cohort():
    chosen,segs,source,counts=matching();nmatched=len(chosen);chosen=chosen[:96];full=materialize(chosen,segs)
    old=read(ORIGINAL)['rows'];banned_repo={r['repo'] for r in old};banned_tool={r['unit'] for r in old}
    assert not any(r['repo'] in banned_repo or r['unit'] in banned_tool for r in full)
    atomic_json(RAW,full)
    obj=dict(protocol=digest(PROTO),original=digest(ORIGINAL),source_files=source,filters=counts,
             maximum_matching_size=nmatched,selected=chosen,eligible=len(full)>=16,private=digest(RAW))
    keep(COHORT,obj);print('eligible independent repositories',len(full),'matching',nmatched,'screen',dict(counts))


def data():
    c=read(COHORT);assert c['eligible'] and c['private']==digest(RAW)
    return private_rows(RAW)


def stage(kind):
    fields=('A','A2','B','B2') if kind=='history' else ('A','B','Z')
    cases=[dict(id=e['id'],length=e['length'],views={w:e['views'][w] for w in fields}) for e in data()]
    prepare_inputs(kind,cases,LAYOUT,None if kind=='history' else digest(LOCK))


def score(e,obs,fit,tau,scales):
    x,fb=signed_input(e);d=features(e,obs,tau)
    gaps={'signed_metadata':float(pred(fit['signed_metadata'],x))*e['length'],'carry':d['carry']*e['length']}
    for k in ('context','context_history'):gaps[k]=float(pred(fit[k],d[k]))*e['length']
    for w in 'AB':
        v=row_features(e,w,obs[e['id']+'/'+w],scales,tau)
        for k in ('row_metadata','mse','l1'):
            gaps[k]=gaps.get(k,0)+(1 if w=='A' else -1)*float(expit(pred(fit[k],v[k])).sum())
    choices={k:select(v,fb) for k,v in gaps.items()};choices['suffix']=fb
    return dict(id=e['id'],choices=choices,gaps=gaps)


def observations(kind,layout=LAYOUT,get_data=data,choice_file=LOCK):
    prefix=layout+'-device-'+kind;path=OUT/(prefix+'-scores.npz');r=read(OUT/(prefix+'-accounting.json'))
    local=stage_dir(kind,layout)
    input_=private_rows(local/'probe.json.gz')
    assert r['scores_sha256']==digest(path) and r['inputs']==digest(local/'checksums')
    if kind=='reveal':assert input_['decision_sha256']==digest(choice_file)
    es=get_data();assert [v['id'] for v in input_['cases']]==[e['id'] for e in es]
    for e,v in zip(es,input_['cases'],strict=True):
        for w,q in v['views'].items():assert q==e['views'][w]
    with np.load(path) as f:
        obs={k:f[k] for k in f.files}
    assert set(obs)=={e['id']+'/'+w for e in es for w in 'AB'}
    return path,obs


def lock():
    old=read(MODEL);p,obs=observations('history');rows={}
    for t,r in old['models'].items():
        rows[t]=[score(e,obs,r['fit'],r['tau'],old['scales']) for e in data()]
    keep(LOCK,dict(original_fit=digest(MODEL),cohort=digest(COHORT),past=digest(p),arms=rows))


def report():
    d=read(LOCK);old=read(MODEL);p,obs=observations('reveal');res={}
    assert d['original_fit']==digest(MODEL)
    for t,rr in d['arms'].items():
        rows=[]
        for e,r in zip(data(),rr,strict=True):
            assert e['id']==r['id']
            y=[]
            for w in 'AB':
                v=obs[e['id']+'/'+w];assert v.shape==(e['length'],) and np.isfinite(v).all();y.append(int((v>old['models'][t]['tau']).sum()))
            rows.append(dict(id=e['id'],eligible=e['length'],repo=e['repo'],failed=y,choices=r['choices'],
                      costs={a:y[i] for a,i in r['choices'].items()}))
        groups={}
        for name,sub in [('full',rows),('large',[r for r in rows if r['eligible']>=1024]),('smaller',[r for r in rows if r['eligible']<1024])]:
            if not sub:continue
            arms={}
            for a in sub[0]['costs']:
                delta=[r['costs'][a]-r['costs']['context_history'] for r in sub]
                arms[a]=dict(history_over=paired(delta),switches=sum(r['choices'][a]!=r['choices']['context_history'] for r in sub),
                        wins=sum(x>0 for x in delta),losses=sum(x<0 for x in delta),oracle=paired([r['costs'][a]-min(r['failed']) for r in sub]))
            groups[name]=dict(repositories=len(sub),arms=arms)
        res[t]=dict(rows=rows,groups=groups)
    c=res['development_median']['groups']['full']['arms']['context']
    out=dict(lock=digest(LOCK),targets=digest(p),results=res,
             timing_eligible=c['history_over']['mean']>=4 and c['history_over']['family_bootstrap_95'][0]>0 and c['wins']+c['losses']>=8)
    keep(OUT/'long-agent-independent-results.json',out);print('external history versus context',c)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('action',choices=['cohort','history','lock','reveal','report']);a=ap.parse_args().action
    if a in {'history','reveal'}:stage(a)
    else:{'cohort':cohort,'lock':lock,'report':report}[a]()
