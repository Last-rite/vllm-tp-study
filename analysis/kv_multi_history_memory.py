"""Measure exact historical reappearance and true multi-observation availability under bounded retention."""
from collections import Counter,defaultdict
import argparse
from pathlib import Path

from analysis.kv_cache_residency import Origins,replay,read,digest
from analysis.kv_overnight_screen import OUT,PRIVATE,build_streams,screen,atomic_json,fingerprint,private_rows

KS=(1,2,4,8,16)


class BoundedHistory(Origins):
    def __init__(self,capacity):
        super().__init__(capacity);self.peak=0

    def admit(self,e):
        super().admit(e)
        rec=self.cache.get(e.span)
        if rec is not None and len(rec)==3:rec.append([])

    def verify(self,e):
        super().verify(e)
        old=self.cache[e.span][3]
        if e.prompt in old:old.remove(e.prompt)
        old.insert(0,e.prompt);del old[16:]
        self.peak=max(self.peak,sum(len(r[3]) for r in self.cache.values()))


def segment(raw,shard,chunk,panel,tok):
    streams,views=build_streams(raw,shard,chunk,tok);arms={};examples={}
    for arm in ('round_robin','affinity'):
        counts=Counter();tasks=defaultdict(set);res=[]
        def make(cap):
            c=BoundedHistory(cap);res.append(c);return c
        def mark(k,task):
            counts[k]+=1;tasks[k].add(task)
        def observe(e,rs,distinct,exact,covered,local):
            if not distinct or covered or local:return
            mark('two_after_prefix',e.task)
            ranks=[r[3].index(e.prompt)+1 if e.prompt in r[3] else 999 for r in rs]
            for k in KS:
                hits=sum(x<=k for x in ranks)
                if hits:mark(f'K{k}-any',e.task);mark(f'K{k}-{hits}',e.task)
            assert exact==(min(ranks)==1)
            kind=None
            if 1<min(ranks)<=4:
                kind='new_exact';mark(kind,e.task)
            elif min(ranks)>4 and all(len(r[3])>=2 for r in rs):
                kind='changed_multi';mark(kind,e.task)
            if not kind or arm!='round_robin':return
            identity=fingerprint('memory-episode-v1',e.task,e.prompt.hex(),e.span.hex(),kind,
                        *[(r[0].hex(),[v.hex() for v in r[3][:4]]) for r in rs])
            slot=(e.task,kind)
            if slot in examples and examples[slot]['id']<=identity:return
            v={'Z':views[e.prompt,e.span]}
            for w,r in zip('AB',rs):
                v[w]=views[r[0],e.span]
                for i,p in enumerate(r[3][:4]):v[w+str(i)]=views[p,e.span]
            examples[slot]=dict(id=identity,kind=kind,prior_count=sum(bool(r[3]) for r in rs),shard=shard,chunk=chunk,panel=panel,
                      task=e.task,repo=e.task.rsplit('-',1)[0],unit=e.span.hex(),length=e.size,ranks=ranks,views=v)
        d=replay(streams,16384,8,arm,observe=observe,origin_factory=make)
        arms[arm]=dict(funnel=d['groups']['all'],counts=counts,tasks={k:sorted(ts) for k,ts in tasks.items()},
                       peak_records_per_worker=[c.peak for c in res])
    return arms,sorted(examples.values(),key=lambda r:r['id'])


def report():
    from analysis.kv_natural_ambiguity import train_data
    files=sorted((OUT/'segments').glob('C-*.json'));items=[read(p) for p in files]
    assert len(files)==72 and all(i['protocol']==digest(OUT/'memory-protocol.md') for i in items)
    results={}
    for arm in ('round_robin','affinity'):
        total=Counter();tasks=defaultdict(set);events=0;peak=0
        for d in items:
            r=d['arms'][arm];events+=r['funnel']['arrivals'];total.update(r['counts']);peak=max(peak,*r['peak_records_per_worker'])
            for k,vs in r['tasks'].items():tasks[k].update(vs)
        assert all(total[f'K{k}-any']==total[f'K{k}-1']+total[f'K{k}-2'] for k in KS)
        assert total['K4-any']-total['K1-any']==total['new_exact']
        results[arm]=dict(arrivals=events,counts=total,tasks={k:len(v) for k,v in tasks.items()},
                       repositories={k:len({s.rsplit('-',1)[0] for s in v}) for k,v in tasks.items()},peak_records_per_worker=peak)
    train,_=train_data();blocked={r['task'].rsplit('-',1)[0] for r in train}
    for p in ('A','B'):blocked.update(r['repo'] for r in read(OUT/f'roster-{p}.json')['rows'])
    candidates=[]
    for path,item in zip(files,items):
        src=PRIVATE/'segments'/path.name.replace('.json','.json.gz')
        assert digest(src)==item['private_sha256'];candidates.extend(private_rows(src))
    chosen=[];unique={}
    for kind in ('new_exact','changed_multi'):
        repos=set();units=set()
        pool=sorted((r for r in candidates if r['kind']==kind and r['repo'] not in blocked),key=lambda r:r['id'])
        for r in pool:
            if r['repo'] in repos or r['unit'] in units:continue
            repos.add(r['repo']);units.add(r['unit']);chosen.append(r)
            if len(repos)==64:break
        unique[kind]=len(repos)
    dst=PRIVATE/'roster-C.json.gz';atomic_json(dst,chosen)
    return dict(protocol=digest(OUT/'memory-protocol.md'),segments=len(files),trajectories=256*len(files),
                runs=results,private=digest(dst),selected=unique,rows=[{k:v for k,v in r.items() if k!='views'} for r in chosen])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=('screen','report'));a=p.parse_args()
    if a.stage=='screen':screen('C',list(range(12)),process=segment,protocol='memory-protocol.md')
    else:
        d=report();atomic_json(OUT/'memory.json',d);print(d['selected'])
