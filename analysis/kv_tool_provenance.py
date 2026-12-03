"""Recover true observable generation histories and test session- and age-conditioned feedback."""
import argparse,json
from array import array
from collections import defaultdict
from functools import lru_cache
from hashlib import sha256
from itertools import zip_longest
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer
from analysis.kv_cache_residency import BLOCK,Event,digest,read,rank
from analysis.kv_chronological_history import TOKENIZER,ROLES
from analysis.kv_history_report import paired
from analysis.kv_long_agent_external import COHORT as FIRST,data as first_data,keep,observations as first_obs
from analysis.kv_long_agent_policy import COHORT as ORIGINAL,roster,verified
from analysis.kv_long_agent_replication import get_chunks
from analysis.kv_long_agent_screen import Arena
from analysis.kv_natural_decision_loss import COHORT as SECOND,LAYOUT,JOINT,data as second_data
from analysis.kv_online_context_policy import features
from analysis.kv_overnight_screen import OUT,DIRS,atomic_json,fingerprint
from analysis.kv_rag_transfer_eval import fit_model,pred,select
from analysis.kv_selective_work import TAU
from analysis.kv_wrapped_quality_policy import signed_input

PROTO=OUT/'natural-provenance-protocol.md';PUB=OUT/'natural-provenance';FIT=OUT/'natural-provenance-fit.json'


def targets():
    m=defaultdict(list)
    for panel,rows,w in [('225',read(ORIGINAL)['rows'],8),('96',read(FIRST)['selected'],32),('256',read(SECOND)['selected'],32)]:
        for r in rows:
            c=r['row']//256
            m[r['shard'],c,w].append(dict(panel=panel,**r))
    return m


def coordinate_tokens(t):return sha256(array('I',t).tobytes()).hexdigest()


def recover(raw,s,c,w,requests,tok):
    todo={(r['row'],r['pos']):r for r in requests};assert len(todo)==len(requests)
    ordered=sorted(enumerate(raw),key=lambda pair:rank(s,c*256+pair[0]));block_ids={};arena=Arena(65536,False);state=[{},{}];found={};i=0
    @lru_cache(maxsize=512)
    def encode(role,txt):return tok.encode('\n\n['+ROLES.get(role,role)+']\n'+txt,add_special_tokens=False).ids
    def make_stream(row,rec):
        tr=rec['trajectory'];tr=json.loads(tr) if isinstance(tr,str) else tr
        past=[];task=rec['instance_id'];seq=[]
        for pos,msg in enumerate(tr[1:],1):
            role=msg['role'];text=(msg['text'] or '').strip();tokens=encode(role,text);past=(past+tokens[-4096:])[-4096:]
            if pos<2 or role!='user' or not text:continue
            n=len(past);size=len(tokens);u=sha256(array('I',tokens).tobytes()).digest() if 256<=size<=2048 and size+32<=n else None
            buf=array('I',past).tobytes();h=sha256(buf).digest();chain=[];parent=0
            for j in range(0,n-BLOCK+1,BLOCK):
                parent=block_ids.setdefault((parent,buf[j*4:(j+BLOCK)*4]),len(block_ids)+1);chain.append(parent)
            seq.append((row+c*256,pos,Event(task,'background',n,tuple(chain),h,u,size,False)))
        return seq
    for begin in range(0,256,w):
        streams=[make_stream(j,r) for j,r in ordered[begin:begin+w]]
        for lane in zip_longest(*streams):
            for event in lane:
                if event is None:continue
                row,pos,e=event;worker=i%2;u=e.span
                old=arena.origins[worker].cache.get(u);hit=arena.local[worker].match(e);full=hit>0 and hit==e.usable
                admission=old is None;previous=tuple(old) if old else None
                eligible=arena.dispatch(e,i)
                if (row,pos) in todo:
                    req=todo.pop((row,pos));assert eligible and e.task==req['task'] and u.hex()==req['unit'] and e.size-32==req['length']
                    meta=[]
                    for j,rec in enumerate(eligible):
                        v=state[j][u];assert v['origin']==rec[0] and v['latest']==rec[1] and v['updates']>0 and i>v['last']>=v['birth']
                        meta.append(dict(origin=v['origin'].hex(),prior=v['latest'].hex(),generation_age=i-v['birth'],last_age=i-v['last'],updates=v['updates'],
                             origin_session=v['birth_row']==row,prior_session=v['last_row']==row,origin_task=v['birth_task']==e.task,prior_task=v['last_task']==e.task,
                             origin_repo=v['birth_task'].rsplit('-',1)[0]==req['repo'],prior_repo=v['last_task'].rsplit('-',1)[0]==req['repo']))
                    found[req['id']]=dict(panel=req['panel'],ordinal=i,workers=meta,target=e.prompt.hex())
                if u is not None:
                    if admission:
                        state[worker][u]=dict(origin=e.prompt,birth=i,birth_row=row,birth_task=e.task,last=-1,latest=None,updates=0)
                    elif not full:
                        v=state[worker][u];assert v['origin']==previous[0] and v['latest']==previous[1]
                        v.update(latest=e.prompt,last=i,last_row=row,last_task=e.task,updates=v['updates']+1)
                i+=1
                if not todo:return found
    assert not todo
    return found


def shard(s):
    tok=Tokenizer.from_file(str(TOKENIZER));m=targets();p=Path('..')/DIRS[s]/f'shard{s}.parquet';source=digest(p)
    assert source==read(OUT.parent/'chronological_history/shards.json')[s]['sha256']
    PUB.mkdir(exist_ok=True);needed=defaultdict(list)
    for (shard,c,w),rows in m.items():
        if s==shard and not (PUB/f'{s:02}-{c:02}-{w}.json').exists():needed[c].append((w,rows))
    parquet=pq.ParquetFile(p)
    for c,raw in get_chunks(parquet,needed) if needed else []:
        for w,rows in needed[c]:
            found=recover(raw,s,c,w,rows,tok);assert len(found)==len(rows)
            atomic_json(PUB/f'{s:02}-{c:02}-{w}.json',dict(protocol=digest(PROTO),source=source,width=w,shard=s,chunk=c,rows=found))


def loaded(panel,only_complete=True):
    rows={};inputs={}
    for f in sorted(PUB.glob('*.json')):
        d=read(f);assert d['protocol']==digest(PROTO)
        for k,r in d['rows'].items():
            if r['panel']==panel:
                assert k not in rows;rows[k]=r;inputs[f.name]=digest(f)
    if only_complete:assert len(rows)==int(panel)
    return rows,inputs


def xcase(e,r,h):
    assert coordinate_tokens(e['views']['Z']['tokens'])==r['target']
    x=features(e,h,TAU);timing=[];history=[]
    for j,w in enumerate('AB'):
        m=r['workers'][j];assert coordinate_tokens(e['views'][w]['tokens'])==m['origin'] and coordinate_tokens(e['views'][w+'2']['tokens'])==m['prior']
        timing.append([np.log1p(m['generation_age']),np.log1p(m['last_age']),np.log1p(m['updates']),m['origin_task'],m['prior_task'],m['origin_session'],m['prior_session']])
        rate=np.mean(h[e['id']+'/'+w][:,0]>TAU)
        history.append([rate*m['prior_session'],rate/np.sqrt(m['last_age'])])
    time=np.r_[x['context'],np.array(timing[0])-timing[1]]
    return dict(base=x['context'],base_history=x['context_history'],timeline=time,timeline_history=np.r_[time,x['context_history'][-2:],np.array(history[0])-history[1]])


def train():
    from analysis.kv_natural_row_mechanism import training
    es,h,y=training();timing,receipt=loaded('225')
    x=[xcase(e,timing[e['id']],h) for e in es];targets=[np.mean(y[e['id']+'/A']>TAU)-np.mean(y[e['id']+'/B']>TAU) for e in es]
    heads={a:fit_model([v[a] for v in x],targets,False) for a in x[0]}
    keep(FIT,dict(protocol=digest(PROTO),chronology=receipt,past=digest(verified('history')),previous_targets=digest(verified('reveal')),models=heads))


def evaluate(panel):
    if panel=='96':es=first_data();p,h=first_obs('history');q,y=first_obs('reveal')
    else:es=second_data();p,h=first_obs('history',LAYOUT,second_data,JOINT);q,y=first_obs('reveal',LAYOUT,second_data,JOINT)
    timing,receipt=loaded(panel);out=[]
    for e in es:
        v=timing[e['id']];x=xcase(e,v,h);heads=read(FIT)['models'];fb=signed_input(e)[1]
        choices={k:select(float(pred(model,x[k]))*e['length'],fb) for k,model in heads.items()}
        counts=[int((y[e['id']+'/'+w]>TAU).sum()) for w in 'AB']
        row=dict(id=e['id'],workers=v['workers'],choices=choices,cost={a:counts[j] for a,j in choices.items()},oracle=min(counts))
        out.append(row)
    keep(OUT/f'natural-provenance-{panel}-priced.json',dict(fit=digest(FIT),chronology=receipt,past=digest(p),current=digest(q),rows=out))


def groups(rows):
    group=defaultdict(list)
    for r in rows:
        v=r['workers']
        for k in ('all','previous_session/'+str(sum(a['prior_session'] for a in v)),'previous_repo/'+str(sum(a['prior_repo'] for a in v)),
                  'both_age_at_most_32/'+str(all(a['last_age']<=32 for a in v))):group[k].append(r)
    out={}
    for k,rs in group.items():
        delta=[r['cost']['timeline']-r['cost']['timeline_history'] for r in rs]
        out[k]=dict(n=len(rs),history_over_matched=paired(delta),wins=sum(a>0 for a in delta),losses=sum(a<0 for a in delta),
                   oracle_over_matched=paired([r['cost']['timeline']-r['oracle'] for r in rs]),
                   age_metadata_over_original=paired([r['cost']['base']-r['cost']['timeline'] for r in rs]),
                   history_over_original=paired([r['cost']['base']-r['cost']['base_history'] for r in rs]))
    return out


def report():
    parts={p:read(OUT/f'natural-provenance-{p}-priced.json')['rows'] for p in ('96','256')};stats={p:groups(r) for p,r in parts.items()};combined=groups(parts['96']+parts['256'])
    qualifies=[]
    for k,v in combined.items():
        if k=='all' or any(k not in h or h[k]['n']<16 or h[k]['history_over_matched']['mean']<=0 for h in stats.values()):continue
        if v['wins']+v['losses']>=8 and v['history_over_matched']['mean']>=4 and v['history_over_matched']['family_bootstrap_95'][0]>0:qualifies.append(k)
    keep(OUT/'natural-provenance-results.json',dict(protocol=digest(PROTO),fit=digest(FIT),panels=stats,pooled=combined,eligible_new_study=qualifies))
    print('provenance primary',[(p,v['all']) for p,v in stats.items()],'advance',qualifies)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['shard','fit','report','96','256']);p.add_argument('s',type=int,nargs='?');a=p.parse_args()
    if a.action=='shard':shard(a.s)
    elif a.action=='fit':train()
    elif a.action=='report':report()
    else:evaluate(a.action)
