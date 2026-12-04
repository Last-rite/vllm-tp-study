"""Materialize the frozen two-passage composition benchmark without reading verifier targets."""
from functools import lru_cache
from itertools import groupby

from tokenizers import Tokenizer

from analysis.kv_cache_residency import digest, read
from analysis.kv_feedback_lag import source_lengths
from analysis.kv_overnight_screen import OUT, PRIVATE, atomic_json, fingerprint
from analysis.kv_rag_resident_changes import SOURCE, FILES, State, read_records, request
from analysis.kv_rag_transfer_inputs import CORPUS, ENC


ROLES=('A','A2','B','B2','Z')
PROTOCOL=OUT/'multi-passage-cohort-protocol.md'


def recover(selected,lengths):
    roster={r['ordinal']:r for r in selected}
    source={};catalog={};found={};ordinal=0
    def collect(req,pairs):
        if ordinal not in roster:return
        wanted=roster[ordinal];assert wanted['session']==fingerprint(req.session)
        spans={}
        for k,a,b in pairs:
            if k not in wanted['focal']:continue
            views=dict(A=a[3],A2=a[1][0],B=b[3],B2=b[1][0],Z=req.full.prompt)
            n=lengths[k]
            assert all(catalog[v][1][k]+n<=sum(lengths[x] for x in catalog[v][0])-32 for v in views.values())
            spans[k]={role:v.hex() for role,v in views.items()}
            for v in views.values():source[v.hex()]=catalog[v]
        assert set(spans)==set(wanted['focal'])
        found[ordinal]=spans
    state=State(65536,'round_robin',observe=collect)
    for _,batch in groupby(read_records(SOURCE),key=lambda r:int(r['timestamp'])):
        pending=[]
        for rec in batch:
            req=request(rec,lengths);parts=[k for group in rec['hash_ids'].values() for k in group if lengths[k]>0]
            catalog[req.full.prompt]=(parts,{k:o for k,(o,n,c) in req.passages.items()})
            pending.append((req,state.dispatch(req,ordinal)))
            ordinal+=1
        for req,action in pending:state.complete(req,action)
    assert set(found)==set(roster) and state.count['changed_2']==7349
    return found,source


def source_ids_of_old_inputs():
    from analysis.kv_rag_transfer_inputs import geometry_inventory
    # Load only published cohort IDs and trace-derived metadata. No verifier labels are necessary.
    previously_measured={16384:('rag-transfer','transport','row-history'),65536:('capacity-transfer',)}
    all_inputs=set();targets=set();found=set()
    for b,files in previously_measured.items():
        old={e['id'] for stem in files for e in read(OUT/(stem+'-cohort.json'))['rows']}
        candidates,_,_,_=geometry_inventory(b)
        for key,_,views,_ in candidates:
            if key in old:
                found.add(key);targets.add(views[-1]['full_id']);all_inputs.update(v['full_id'] for v in views)
    assert len(found)==177
    return targets,all_inputs


def build():
    geometry=read(OUT/'multi-passage-pair-results.json')
    config=next(c for c in geometry['conditions'] if (c['budget'],c['placement'],c['lag'])==(65536,'round_robin',0))
    roster=config['by_unused_focal_ids']['0']['bounded']['roster']
    assert len(roster)==24
    lengths=source_lengths(read(OUT/'rag-residency.json'))
    raw,by_id=recover(roster,lengths)
    return materialize(roster,lengths,raw,by_id,extra_forbidden=set(),root=PRIVATE/'multi-passage',
                       namespace=None,protocol=PROTOCOL,source=OUT/'multi-passage-pair-results.json')


def materialize(roster,lengths,raw,by_id,*,extra_forbidden,root,namespace,protocol,source):
    source_file=source
    old_targets,old_inputs=source_ids_of_old_inputs()
    old=[e for stem in ('rag-transfer','transport','row-history','capacity-transfer')
         for e in read(OUT/(stem+'-cohort.json'))['rows']]
    forbidden={r['article_sha256'] for r in old}|extra_forbidden;used=set()
    known={r['passage'] for r in old};assert len(known)==177
    focal=[k for r in roster for k in r['focal']]
    assert len(focal)==len(set(focal))==2*len(roster)
    if namespace is None:assert set(focal)<=known
    tok=Tokenizer.from_file(str(ENC))
    public=read(CORPUS)['data'];para=[(a['title'],p) for a in public for p in a['paragraphs']]
    @lru_cache(maxsize=8192)
    def encode(j):return tok.encode(para[j][1]['context'],add_special_tokens=False).ids
    filler_sep=tok.encode('\n\n',add_special_tokens=False).ids
    def stream(j,n):
        result=[]
        while len(result)<n:
            result.extend(encode(j));result.extend(filler_sep);j=(j+1)%len(para)
        return result[:n]
    overrides={};article={};qt={}
    def new_support(j,n):
        seq=list(encode(j))
        while len(seq)<n and j+1<len(para) and para[j+1][0]==para[j][0]:
            j+=1;seq.extend(filler_sep);seq.extend(encode(j))
        return seq[:n]
    order=sorted(focal,key=lambda k:(-lengths[k],k)) if namespace else focal
    for k in order:
        base=int(fingerprint(namespace or 'multipassage-support-v1',k),16)%len(para)
        for step in range(len(para)):
            j=(base+step)%len(para);title=fingerprint(para[j][0])
            if title in forbidden or title in used:continue
            passage=new_support(j,lengths[k]) if namespace else encode(j)[:lengths[k]]
            if len(passage)<lengths[k]:continue
            overrides[k]=passage;article[k]=title;used.add(title);break
        else:raise ValueError('not enough distinct full support passages')
    for x in read_records(PRIVATE/'rag'/(FILES['user_input']+'.jsonl')):
        field=next(k for k in x if k!='token_length');qt[x[field]]=True
    @lru_cache(maxsize=None)
    def component(k):
        if k in overrides:return overrides[k]
        j=int(fingerprint('rag-chunk-real-text',k),16)%len(para)
        if k in qt:
            question=tok.encode(para[j][1]['qas'][0]['question'],add_special_tokens=False).ids
            return (question+stream(j,max(0,lengths[k]-len(question))))[:lengths[k]]
        return stream(j,lengths[k])
    @lru_cache(maxsize=None)
    def rendered(h):
        parts,_=by_id[h];tokens=[t for k in parts for t in component(k)]
        assert len(tokens)==sum(lengths[k] for k in parts)
        return tokens
    tasks=[];manifest=[];aliases=[];used_targets=set();used_prior=set()
    for entry in roster:
        pair=raw[entry['ordinal']];spans=[];visible=[];valid=True
        for k in entry['focal']:
            n=lengths[k];source=pair[k]
            views={r:dict(tokens=rendered(h),start=by_id[h][1][k]) for r,h in source.items()}
            for v in views.values():
                s=v['start'];ts=v['tokens']
                assert s+n<=len(ts)-32 and len(ts)<=6144 and ts[s:s+n]==overrides[k]
            contexts=[tuple(views[w]['tokens'][:views[w]['start']]) for w in 'ABZ']
            if len(set(contexts))!=3:valid=False
            spans.append(dict(id=fingerprint((namespace+'-span') if namespace else 'two-span-v1',entry['ordinal'],k),passage=k,length=n,views=views))
            visible.append(dict(passage=k,length=n,article_sha256=article[k],sources=source,
                                rendered_views={w:fingerprint(v) for w,v in views.items()}))
        if not valid:
            aliases.append(entry['ordinal']);continue
        assert spans[0]['views']['Z']['tokens']==spans[1]['views']['Z']['tokens']
        ordered=sorted((s['views']['Z']['start'],s['length']) for s in spans)
        assert ordered[0][0]+ordered[0][1]<=ordered[1][0]
        ident=fingerprint((namespace+'-req') if namespace else 'two-span-request-v1',entry['session'],entry['ordinal'],entry['focal'])
        target=visible[0]['sources']['Z'];assert target not in used_targets;used_targets.add(target)
        for span in visible:
            assert span['sources']['Z']==target
            used_prior.update(span['sources'][w] for w in ('A','A2','B','B2'))
        tasks.append(dict(id=ident,spans=spans))
        manifest.append(dict(id=ident,ordinal=entry['ordinal'],session=entry['session'],spans=visible))
    xs=read(OUT/'rag-transfer-cohort.json')['rows']+read(OUT/'transport-cohort.json')['rows']
    test_sessions={r['session'] for r in manifest}
    train=[e for e in xs if e['passage'] not in focal and e['session_sha256'] not in test_sessions and e['article_sha256'] not in used]
    assert len(train)>0
    history=[];reveal=[]
    for t in tasks:
        for s in t['spans']:
            base=dict(id=s['id'],length=s['length'])
            history.append(dict(base,views={w:s['views'][w] for w in ('A','A2','B','B2')}))
            reveal.append(dict(base,views={w:s['views'][w] for w in 'ABZ'}))
    p=root;p.mkdir(exist_ok=True);files={}
    for name,content in [('tasks',tasks),('history',history),('reveal',reveal)]:
        path=p/(name+'.json.gz');atomic_json(path,content);files[name]=digest(path)
    return dict(protocol=digest(protocol),roster_source=digest(source_file),
                released_trace=digest(SOURCE),tokenizer=digest(ENC),corpus=digest(CORPUS),private=files,
                initially_selected=len(roster),aliases_removed=aliases,retained=len(tasks),
                new_support_articles=len({s['article_sha256'] for r in manifest for s in r['spans']}),
                test_targets_matching_old_targets=len(used_targets&old_targets),test_targets_in_any_old_role=len(used_targets&old_inputs),
                prior_prompts_in_any_old_role=len(used_prior&old_inputs),unique_prior_prompts=len(used_prior),
                train_ids=[e['id'] for e in train],training_passage_ids=[e['passage'] for e in train],rows=manifest)


if __name__=='__main__':
    d=build();atomic_json(OUT/'multi-passage-cohort.json',d)
    print('selected',d['retained'],'training',len(d['train_ids']),'new articles',d['new_support_articles'],
          'aliases',d['aliases_removed'],'old target overlap',d['test_targets_in_any_old_role'])
