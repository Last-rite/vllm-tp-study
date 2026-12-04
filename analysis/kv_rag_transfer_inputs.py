"""Recover actual causal donor provenance and render an auditable long-context proxy corpus."""
from collections import Counter,defaultdict
from functools import lru_cache
from itertools import groupby
from pathlib import Path
import json
from hashlib import sha256

from analysis.kv_cache_residency import read,digest
from analysis.kv_overnight_screen import OUT,PRIVATE,atomic_json,fingerprint
from analysis.kv_rag_resident_changes import SOURCE,FILES,State,request
from analysis.ragpulse_history_replay import read_records

CORPUS=Path('../kv-shape-work/train-v1.1.json')
ENC=Path('../kv-e1-inputs/tokenizer.json')
ROLES=('A','B','A2','B2','Z')


def geometry_inventory(budget):
    keys={};lengths={}
    for role,name in FILES.items():
        records=read_records(PRIVATE/'rag'/(name+'.jsonl'))
        for row in records:
            ident,n=row.values()
            assert ident not in lengths
            lengths[ident]=n;keys[ident]=role
    observed={};candidates=[];inventory=Counter()
    def inspect(r,eligible):
        inventory['qualifying_arrivals']+=1
        available=[]
        for passage,a,b in eligible:
            ids=[a[3],b[3],a[1][0],b[1][0],r.full.prompt]
            data=[observed[i] for i in ids]
            if not (3072<=r.full.length<=6144 and all(d['length']<=6144 for d in data)):continue
            size=r.passages[passage][1]
            if any(d['starts'][passage]+size>d['length']-32 for d in data):continue
            if ids[-1] in ids[:-1]:continue
            available.append((passage,data))
        if not available:return
        inventory['length_anchor_arrivals']+=1
        for passage,data in available:
            key=fingerprint('rag-surrogate-v1',r.session,passage,r.full.prompt.hex())
            candidates.append((key,passage,data,r.session))
    state=State(budget,'round_robin',observe=inspect);turn=0
    for timestamp,group in groupby(read_records(SOURCE),key=lambda r:int(r['timestamp'])):
        pending=[]
        for rec in group:
            r=request(rec,lengths)
            chunk_ids=[k for ids in rec['hash_ids'].values() for k in ids if lengths[k]]
            observed[r.full.prompt]=dict(length=r.full.length,parts=chunk_ids,
                    starts={k:v[0] for k,v in r.passages.items()},question=rec['hash_ids']['user_input'],full_id=r.full.prompt.hex())
            pending.append((r,state.dispatch(r,turn)));turn+=1
        for r,a in pending:state.complete(r,a)
    earlier=read(OUT/'rag-residency.json')['runs']
    control=next(r for r in earlier if r['budget']==budget and r['placement']=='round_robin')
    assert inventory['qualifying_arrivals']==control['counts']['changed_2']
    return candidates,inventory,keys,lengths


def geometry(confirmation=False):
    cap_test=confirmation==3
    candidates,inventory,keys,lengths=geometry_inventory(16384)
    selected=[];used=set();sessions=set();targets=set()
    past=[]
    if confirmation:
        for key,passage,data,session in sorted(candidates,key=lambda x:x[0]):
            z=data[-1]['full_id']
            if passage in used or session in sessions or z in targets:continue
            past.append((key,passage,data,session));used.add(passage);sessions.add(session);targets.add(z)
            if len(past)==(81 if cap_test else 32*int(confirmation)):break
        files=['rag-transfer-cohort.json','transport-cohort.json','row-history-cohort.json'][:int(confirmation)]
        assert [r[0] for r in past]==[r['id'] for f in files for r in read(OUT/f)['rows']]
    old_contexts={d['full_id'] for _,_,ds,_ in past for d in ds}
    blocked_contexts=set(old_contexts)
    if cap_test:
        candidates,inventory,keys,lengths=geometry_inventory(65536)
    for key,passage,data,session in sorted(candidates,key=lambda x:x[0]):
        z=data[-1]['full_id']
        if passage in used or session in sessions or z in targets:continue
        if cap_test:
            contexts={d['full_id'] for d in data}
            if contexts & blocked_contexts:continue
            blocked_contexts.update(contexts)
        selected.append((key,passage,data,session));used.add(passage);sessions.add(session);targets.add(z)
        if len(selected)>=(96 if cap_test else 32):break
    inventory['selected']=len(selected);inventory['distinct_eligible_passages']=len({k for _,k,_,_ in candidates})
    if confirmation:
        oldparts={p for _,_,ds,_ in past for d in ds for p in d['parts']}
        oldcontexts={d['full_id'] for _,_,ds,_ in past for d in ds}
        newparts={p for _,_,ds,_ in selected for d in ds for p in d['parts']}
        newcontexts={d['full_id'] for _,_,ds,_ in selected for d in ds}
        inventory.update(common_component_ids=len(oldparts&newparts),new_component_ids=len(newparts),
                         shared_complete_context_ids=len(oldcontexts&newcontexts),unique_new_contexts=len(newcontexts))
    return selected,inventory,keys,lengths


def prepare(confirmation=False):
    from tokenizers import Tokenizer
    assert digest(ENC)=='aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4'
    tok=Tokenizer.from_file(str(ENC));corpus=read(CORPUS)['data']
    indexed=[(a['title'],p) for a in corpus for p in a['paragraphs']]
    selected,inventory,kinds,lengths=geometry(confirmation)
    assert selected, 'no feasible geometries'
    @lru_cache(maxsize=8192)
    def par(j):return tok.encode(indexed[j][1]['context'],add_special_tokens=False)
    def stream(j,need):
        ids=[]
        while len(ids)<need:
            ids.extend(par(j).ids);ids.extend(tok.encode('\n\n',add_special_tokens=False).ids)
            j=(j+1)%len(indexed)
        return ids[:need]
    special={};gold={};articles=set();question_conflicts=0
    past_files=['rag-transfer-cohort.json','transport-cohort.json','row-history-cohort.json'][:int(confirmation)]
    excluded={r['article_sha256'] for f in past_files for r in read(OUT/f)['rows']}
    for key,p,data,session in selected:
        size=lengths[p];z=data[-1]
        start=int(fingerprint('support',p),16)%len(indexed)
        for i in range(len(indexed)):
            j=(start+i)%len(indexed);a,paragraph=indexed[j]
            if a in articles or fingerprint(a) in excluded:continue
            enc=par(j)
            if len(enc.ids)<size:continue
            cutoff=enc.offsets[size-1][1]
            qs=[q for q in paragraph['qas'] if any(v['answer_start']+len(v['text'])<=cutoff for v in q['answers'])]
            if not qs:continue
            q=qs[0];articles.add(a);special[p]=enc.ids[:size]
            gold[p]=dict(article=a,question_id=q['id'],full_question=False)
            qparts=[k for k in z['question'] if lengths[k]]
            if qparts:
                qt=tok.encode(q['question'],add_special_tokens=False).ids
                cap=sum(lengths[x] for x in qparts)
                if len(qparts)==len(set(qparts)) and not any(x in special for x in qparts) and cap>=len(qt):
                    # Keep the complete genuine question at the end of the user components.
                    combined=stream(j+1 if j+1<len(indexed) else 0,cap-len(qt))+qt
                    off=0
                    for x in qparts:special[x]=combined[off:off+lengths[x]];off+=lengths[x]
                    gold[p]['full_question']=True
                elif any(x in special for x in qparts):question_conflicts+=1
            break
        else:raise ValueError('insufficient distinct support paragraphs')
    @lru_cache(maxsize=None)
    def component(k):
        if k in special:return special[k]
        j=int(fingerprint('rag-chunk-real-text',k),16)%len(indexed)
        if kinds[k]=='user_input':
            q=indexed[j][1]['qas'][0]['question']
            content=tok.encode(q,add_special_tokens=False).ids
            return (content+stream(j,max(0,lengths[k]-len(content))))[:lengths[k]]
        return stream(j,lengths[k])
    rows=[];public=[];seen_chunks=set()
    for i,(key,p,raw,session) in enumerate(selected):
        views={}
        for role,d in zip(ROLES,raw):
            tokens=[t for k in d['parts'] for t in component(k)]
            assert len(tokens)==d['length'];seen_chunks.update(d['parts'])
            offset=d['starts'][p];size=lengths[p]
            assert tokens[offset:offset+size]==special[p] and offset+size<=len(tokens)-32
            views[role]=dict(tokens=tokens,start=offset)
        z=views['Z'];assert all(z!=views[w] for w in ('A','B','A2','B2'))
        assert len({tuple(views[k]['tokens'][:views[k]['start']]) for k in ('A','B','Z')})==3
        split='development' if i<len(selected)//2 else 'holdout'
        if confirmation:split='confirmation'
        base=dict(id=key,passage=p,session_sha256=fingerprint(session),split=split,length=size,
                  article_sha256=fingerprint(gold[p]['article']),question=gold[p]['question_id'],full_assigned_question=gold[p]['full_question'])
        rows.append(dict(base,views=views))
        public.append(dict(base,sizes={k:len(v['tokens']) for k,v in views.items()},
                           offsets={k:v['start'] for k,v in views.items()}))
    dig=Counter(sha256(bytes(str(component(k)),'ascii')).hexdigest() for k in seen_chunks)
    stem={0:'rag',1:'transport',2:'row-history',3:'capacity-transfer'}[int(confirmation)]
    raw=PRIVATE/(stem+'-surrogate.json.gz');atomic_json(raw,rows)
    manifest=dict(protocol=digest(OUT/('rag-transfer-protocol.md' if not confirmation else stem+'-protocol.md')),source=digest(SOURCE),geometry=digest(OUT/'rag-residency.json'),
              tokenizer=digest(ENC),squad=digest(CORPUS),inventory=inventory,private=digest(raw),roles=ROLES,
              unique_support_articles=len(articles),question_conflicts=question_conflicts,rendered_component_ids=len(seen_chunks),
              extra_ids_with_identical_surrogate_tokens=sum(n-1 for n in dig.values()),rows=public)
    atomic_json(OUT/('rag-transfer-cohort.json' if not confirmation else stem+'-cohort.json'),manifest)
    print(inventory,len(articles),'articles',sum(r['full_assigned_question'] for r in rows),'full questions')


if __name__=='__main__':prepare()
