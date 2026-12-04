"""Segment-level causal screening for surviving changed-request donor choices on real SWE trajectories."""
import argparse
from collections import Counter
from functools import lru_cache
from hashlib import sha256
import gzip
import json
from pathlib import Path
import os

import pyarrow.parquet as pq
from tokenizers import Tokenizer

from analysis.kv_cache_residency import digest,make_event,rank,read,replay
from analysis.kv_chronological_history import ROLES,TOKENIZER

OUT=Path('results/kv/overnight_residency')
PRIVATE=Path('../kv-overnight-residency-work')
DIRS=('kv-history-reliability-work','kv-tool-timing-work','kv-tool-timing-work',*(['kv-natural-ambiguity-work']*3),*(['kv-exact-transfer-work']*3),*(['kv-confirm-policy-work']*3))


def atomic_json(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.part')
    if path.suffix=='.gz':
        with tmp.open('wb') as f, gzip.GzipFile(filename='',mode='wb',fileobj=f,mtime=0) as z:
            z.write(json.dumps(data,separators=(',',':')).encode())
    else:
        tmp.write_text(json.dumps(data,indent=2,sort_keys=True)+'\n')
    os.replace(tmp,path)


def fingerprint(*args):
    return sha256(json.dumps(args,separators=(',',':')).encode()).hexdigest()


def plan(shard,rows,panel):
    chunks=sorted(range(rows//256),key=lambda n:fingerprint('cache-series-v1',shard,n))
    return {'A':chunks[:8],'B':chunks[8:16],'C':chunks[16:22]}[panel]


def private_rows(path):
    with gzip.open(path,'rt') as f:
        return json.load(f)


def build_streams(raw,shard,chunk,tok):
    blocks={}
    views={}
    streams=[]
    @lru_cache(maxsize=128)
    def encode(role,text):
        return tok.encode(f'\n\n[{ROLES.get(role,role)}]\n'+text.strip(),add_special_tokens=False).ids
    for j,record in enumerate(raw):
        tr=record['trajectory']
        if isinstance(tr,str):
            tr=json.loads(tr)
        task=record['instance_id']; events=[]; past=[]
        for pos in range(1,len(tr)):
            msg=tr[pos]; text=msg['text'] or ''
            unit=encode(msg['role'],text)
            tokens=(past+unit[-1024:])[-1024:]
            if pos>=2 and msg['role']=='user' and text.strip():
                e=make_event(task,'background',tokens,unit,False,blocks)
                if e.span:
                    views[e.prompt,e.span]=dict(tokens=tokens,start=1024-e.size)
                events.append(e)
            past=tokens
        streams.append((rank(shard,chunk*256+j),events))
        encode.cache_clear()
    streams=[s for _,s in sorted(streams,key=lambda row:row[0])]
    return streams,views


def segment(raw,shard,chunk,panel,tok):
    streams,views=build_streams(raw,shard,chunk,tok)
    candidates={}; per={}
    for placement in ('round_robin','affinity'):
        counts=Counter()
        tasks={k:set() for k in ('0','1','2')}
        def observe(e,resident,distinct,exact,apc,local_hit):
            if not distinct or exact or apc or local_hit:
                return
            history=sum(r[1] is not None for r in resident)
            key=str(history)
            counts[key]+=1
            tasks[key].add(e.task)
            if placement!='round_robin' or not history:
                return
            signature=[r[i].hex() if r[i] else None for r in resident for i in (0,1)]
            ident=fingerprint('episode',e.task,e.span.hex(),e.prompt.hex(),*signature)
            slot=(e.task,key)
            if slot in candidates and candidates[slot]['id']<=ident:
                return
            snapshots={'Z':views[e.prompt,e.span]}
            for side,r in zip('AB',resident):
                snapshots[side]=views[r[0],e.span]
                snapshots[side+'2']=views[r[1],e.span] if r[1] is not None else None
            candidates[slot]=dict(task=e.task,repo=e.task.rsplit('-',1)[0],unit=e.span.hex(),id=ident,
                                  shard=shard,chunk=chunk,panel=panel,length=e.size,prior_count=history,views=snapshots)
        row=replay(streams,16384,8,placement,observe=observe)
        per[placement]=dict(funnel=row['groups']['all'],changed={k:counts[k] for k in tasks},
                             changed_tasks={k:sorted(v) for k,v in tasks.items()})
    candidates=sorted(candidates.values(),key=lambda r:r['id'])
    return per,candidates


def screen(panel,indices,process=segment,protocol='protocol.md'):
    specs=read(OUT.parent/'chronological_history/shards.json')
    assert digest(TOKENIZER)=='aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4'
    tokenizer=Tokenizer.from_file(str(TOKENIZER))
    for shard in indices:
        path=Path('..')/DIRS[shard]/f'shard{shard}.parquet'
        assert digest(path)==specs[shard]['sha256']
        parquet=pq.ParquetFile(path)
        target=plan(shard,parquet.metadata.num_rows,panel)
        pending={n for n in target if not (OUT/'segments'/f'{panel}-{shard:02d}-{n:03d}.json').exists()}
        if not pending:
            continue
        # Row groups need not be aligned to 256 rows.
        buffered=[]; base=0
        for batch in parquet.iter_batches(batch_size=32,columns=['instance_id','trajectory']):
            offset=0
            while offset<len(batch):
                n=base//256
                take=min(len(batch)-offset,256-base%256)
                if n in pending:
                    buffered.extend(batch.slice(offset,take).to_pylist())
                base+=take; offset+=take
                if base%256==0 and n in pending:
                    assert len(buffered)==256
                    scores,rows=process(buffered,shard,n,panel,tokenizer)
                    fname=f'{panel}-{shard:02d}-{n:03d}'
                    raw=PRIVATE/'segments'/(fname+'.json.gz')
                    atomic_json(raw,rows)
                    atomic_json(OUT/'segments'/(fname+'.json'),dict(shard=shard,segment=n,panel=panel,trajectories=256,
                          trace_sha256=specs[shard]['sha256'],private_sha256=digest(raw),protocol=digest(OUT/protocol),
                          arms=scores,families={r['id']:{k:r[k] for k in ('task','repo','unit','prior_count')} for r in rows}))
                    print(fname,scores['round_robin']['funnel']['arrivals'],scores['round_robin'].get('changed',scores['round_robin'].get('counts')),flush=True)
                    buffered=[];pending.remove(n)
            if not pending:
                break
        assert not pending


def panel_report(panel):
    files=sorted((OUT/'segments').glob(f'{panel}-*.json'))
    data=[read(p) for p in files]
    arms={}
    for arm in ('round_robin','affinity'):
        totals=Counter(); strata=Counter(); tasks={k:set() for k in ('0','1','2')}
        for d in data:
            a=d['arms'][arm]
            totals.update(a['funnel']);strata.update(a['changed'])
            for k,v in tasks.items():
                v.update(a['changed_tasks'][k])
        arms[arm]=dict(funnel=totals,changed=strata,task_counts={k:len(v) for k,v in tasks.items()},
                       repo_counts={k:len({t.rsplit('-',1)[0] for t in v}) for k,v in tasks.items()})
    return dict(panel=panel,segments=len(files),trajectories=256*len(files),arms=arms,
                inputs={p.name:digest(p) for p in files})


def roster(panel):
    report=panel_report(panel)
    if report['segments']!=96:
        raise ValueError('full panel required')
    from analysis.kv_natural_ambiguity import train_data
    train,_=train_data()
    excluded={r['task'].rsplit('-',1)[0] for r in train}
    # Claim evaluation on B is restricted to repositories absent across all A strata.
    if panel=='B':
        excluded.update(r['repo'] for r in read(OUT/'roster-A.json')['rows'])
    rows={}
    for name in report['inputs']:
        p=OUT/'segments'/name
        private=PRIVATE/'segments'/p.name.replace('.json','.json.gz')
        assert digest(private)==read(p)['private_sha256']
        for r in private_rows(private):
            if r['repo'] not in excluded:
                rows[r['id']]=r
    chosen=[];tasks=set();units=set()
    for count in (2,1):
        pool=sorted((r for r in rows.values() if r['prior_count']==count),key=lambda r:r['id'])
        group=[];repos=set()
        for unique in (True,False):
            for r in pool:
                if len(group)>=96:break
                if r['task'] in tasks or r['unit'] in units or (unique and r['repo'] in repos):continue
                chosen.append(r);group.append(r);tasks.add(r['task']);units.add(r['unit']);repos.add(r['repo'])
    dest=PRIVATE/f'roster-{panel}.json.gz'
    atomic_json(dest,chosen)
    return dict(protocol=digest(OUT/'protocol.md'),panel=panel,source=report['inputs'],private=digest(dest),
                rows=[{k:v for k,v in r.items() if k!='views'} for r in chosen])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('screen','report','roster'));p.add_argument('panel',choices=('A','B'));p.add_argument('--shards',nargs='+',type=int,default=list(range(12)))
    a=p.parse_args()
    if a.stage=='screen':screen(a.panel,a.shards)
    elif a.stage=='report':
        result=panel_report(a.panel);atomic_json(OUT/f'coverage-{a.panel}.json',result);print(result['arms'])
    else:
        result=roster(a.panel);atomic_json(OUT/f'roster-{a.panel}.json',result);print(Counter(r['prior_count'] for r in result['rows']))
