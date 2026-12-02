"""Released RAG component identities and the dense prefix baseline under two SWE renderings."""
import argparse
from array import array
from collections import Counter,defaultdict
from functools import lru_cache
from hashlib import blake2b
from itertools import groupby,zip_longest
from pathlib import Path
import json
import numpy as np

from analysis.kv_cache_residency import BLOCK,PrefixCache,Event,WORK,preferred,read,digest,rank
from analysis.kv_overnight_screen import OUT,atomic_json
from analysis.ragpulse_history_replay import read_records


def quantiles(vals):
    if not vals:return None
    return dict(mean=float(np.mean(vals)),median=float(np.median(vals)),p90=float(np.quantile(vals,.9)))


def rag_compare(rows):
    columns=('sys_prompt','history','web_search','user_input')
    seen=defaultdict(list);subsets=Counter();metrics=Counter();lags=[];sizes=Counter()
    for epoch,group in groupby(rows,key=lambda r:int(r['timestamp'])):
        pending=[]
        for r in group:
            metrics['arrivals']+=1
            x=r['hash_ids'];passages=tuple(x['passages_ids'])
            if not passages:continue
            metrics['with_passages']+=1
            rest=tuple(tuple(x[k]) for k in columns);sid=r['session_id']
            pending.append((passages,(epoch,rest,sid,r['input_length'])))
            earlier=seen.get(passages,())
            if not earlier:continue
            metrics['prior_list']+=1
            observed=set();contexts=[]
            size_group='one' if len(passages)==1 else 'multiple'
            sizes[size_group+'_prior_list']+=1
            for ts,other,session,n in earlier:
                assert ts<epoch
                equal=sum((a==b)<<i for i,(a,b) in enumerate(zip(rest,other)))
                observed.add(equal)
                if equal==7:contexts.append((ts,session))
            for mask in range(16):
                key='+'.join(c for i,c in enumerate(columns) if mask&(1<<i)) or 'passages_only'
                subsets[key]+=any((old & mask)==mask for old in observed)
            if contexts:
                sizes[size_group+'_prior_context_new_question']+=1
                metrics['prior_context_new_question']+=1
                metrics['same_session']+=any(t[1]==sid for t in contexts)
                metrics['different_session']+=any(t[1]!=sid for t in contexts)
                lags.append(epoch-max(t[0] for t in contexts))
            metrics['prior_full_including_length']+=any(other==rest and n==r['input_length'] for _,other,_,n in earlier)
        for passages,state in pending:seen[passages].append(state)
    return dict(metrics=metrics,subsets=subsets,sizes=sizes,released_time_gap=quantiles(lags))


def rag():
    trace=Path('../RAGPulse-kv-study/data/0_trace.jsonl')
    assert digest(trace)==read(OUT.parent/'e0.json')['sha256'][trace.name]
    result=rag_compare(read_records(trace));expected=read(OUT.parent/'cache_residency/rag.json')['counts']
    assert result['metrics']['prior_list']==expected['previous_list']
    assert result['metrics']['prior_full_including_length']==expected['previous_full_with_passages']
    return dict(protocol=digest(OUT/'trace-controls.md'),source=digest(trace),**result)


def add_blocks(tokens,tail,path):
    # Incremental full-prompt hashes avoid re-encoding the entire transcript on each turn.
    parent=path[-1] if path else bytes(16)
    data=tail+tokens
    end=len(data)//BLOCK*BLOCK
    for start in range(0,end,BLOCK):
        parent=blake2b(parent+array('I',data[start:start+BLOCK]).tobytes(),digest_size=16).digest()
        path.append(parent)
    return data[end:]


def cumulative():
    import pyarrow.parquet as pq
    from tokenizers import Tokenizer
    from analysis.kv_chronological_history import ROLES,TOKENIZER
    manifest=read(OUT.parent/'cache_residency/replication.json')['manifest']
    specs=read(OUT.parent/'chronological_history/shards.json')
    assert digest(TOKENIZER)=='aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4'
    tokenizer=Tokenizer.from_file(str(TOKENIZER))
    @lru_cache(maxsize=128)
    def encode(role,text):
        return tokenizer.encode(f'\n\n[{ROLES.get(role,role)}]\n'+text.strip(),add_special_tokens=False).ids
    streams=[]
    for shard in (6,7,8):
        path=Path('../kv-exact-transfer-work')/f'shard{shard}.parquet'
        assert digest(path)==specs[shard]['sha256']
        subset={r['row']:r for r in manifest if r['shard']==shard}
        start=0
        for batch in pq.ParquetFile(path).iter_batches(batch_size=32,columns=['instance_id','trajectory']):
            for idx in sorted(i for i in subset if start<=i<start+len(batch)):
                rec=batch.slice(idx-start,1).to_pylist()[0]
                tr=rec['trajectory'];tr=json.loads(tr) if isinstance(tr,str) else tr
                assert rec['instance_id']==subset[idx]['task']
                full_len=0;full_path=[];tail=[];window=[];track=[]
                for pos in range(1,len(tr)):
                    msg=tr[pos];s=msg['text'] or '';unit=encode(msg['role'],s)
                    full_len+=len(unit)
                    tail=add_blocks(unit,tail,full_path)
                    window=(window+unit[-1024:])[-1024:]
                    if pos>=2 and msg['role']=='user' and s.strip():
                        window_blocks=[];add_blocks(window,[],window_blocks)
                        # Only the shallowest capacity blocks can survive a single request.
                        track.append((len(window),tuple(window_blocks),full_len,tuple(full_path[:16384//BLOCK])))
                assert len(track)==subset[idx]['arrivals']
                streams.append((rank(shard,idx),track))
                encode.cache_clear()
            start+=len(batch)
    streams.sort(key=lambda v:v[0]);cache={m:[PrefixCache(16384) for _ in range(2)] for m in ('sliding','cumulative')}
    totals=defaultdict(lambda:defaultdict(list));counts=Counter();turn=0
    for start in range(0,len(streams),8):
        for times in zip_longest(*(v[1] for v in streams[start:start+8])):
            for step in times:
                if step is None:continue
                n,blocks,size,full=step
                counts['all']+=1;counts['over_capacity']+=size>16384;counts['under_8192']+=size<=8192
                groups=['all']+(['under_8192'] if size<=8192 else [])
                for m,length,keys in (('sliding',n,blocks),('cumulative',size,full)):
                    # An oversized prompt cannot reuse more blocks than the worker owns.
                    visible=min((length-1)//BLOCK,len(keys))
                    view=Event('','',length,keys,b'',None,0,False)
                    hit=[]
                    for c in cache[m]:
                        value=next((i for i,k in enumerate(keys[:visible]) if k not in c.blocks),visible)
                        hit.append(value)
                    w=preferred(hit,turn%2);tokens=hit[w]*BLOCK
                    cache[m][w].dense_completion(view)
                    for group in groups:
                        vals=totals[group,m]
                        vals['length'].append(length);vals['reusable'].append(tokens);vals['new'].append(length-tokens)
                        vals['fraction'].append(tokens/length);vals['near_full'].append(int(tokens>0 and tokens//BLOCK==(length-1)//BLOCK))
                turn+=1
    results={}
    for (grp,mode),vs in totals.items():
        results.setdefault(grp,{})[mode]=dict(n=len(vs['length']),tokens=sum(vs['length']),reusable=sum(vs['reusable']),
            weighted_fraction=sum(vs['reusable'])/sum(vs['length']),near_full=sum(vs['near_full']),
            distributions={k:quantiles(vs[k]) for k in ('length','reusable','fraction','new')})
    base=read(OUT.parent/'cache_residency/replication.json')['runs'][0]['groups']['all']
    assert turn==base['arrivals'] and results['all']['sliding']['near_full']==base['dense_near_full']
    assert results['all']['sliding']['reusable']==base['dense_reusable_tokens']
    return dict(protocol=digest(OUT/'trace-controls.md'),input=digest(OUT.parent/'cache_residency/replication.json'),counts=counts,results=results)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=('rag','cumulative'));a=p.parse_args()
    res=rag() if a.mode=='rag' else cumulative()
    atomic_json(OUT/(a.mode+'-control.json'),res)
    print(res.get('counts',res.get('metrics')))
