"""Enumerate, sample and render precisely observable opportunities on the released fixed routing path."""
from collections import Counter
from functools import lru_cache
from pathlib import Path
from tokenizers import Tokenizer

from analysis.kv_cache_residency import read,digest
from analysis.kv_feedback_lag import source_lengths
from analysis.kv_joint_opportunity import Online,weights
from analysis.kv_overnight_screen import OUT,PRIVATE,atomic_json,private_rows,fingerprint
from analysis.kv_rag_resident_changes import SOURCE,FILES,request,read_records
from analysis.kv_rag_transfer_inputs import ENC,CORPUS

PROTO=OUT/'trace-census-protocol.md'
COHORT=OUT/'trace-census-cohort.json'
ROOT=PRIVATE/'trace-census'


class Census(Online):
    def __init__(self,*args,lookup):
        super().__init__(*args);self.lookup=lookup;self.total=Counter();self.examples=[]
    def choose_local(self,turn,local,sizes):
        self.i=turn;self.prefix_blocks=local;self.sizes=sizes
        self.routed=super().choose_local(turn,local,sizes)
        return self.routed
    def opportunity(self,r,pairs):
        super().opportunity(r,pairs)
        tt=self.total
        if not self.current_tie or not self.usable:return
        tt['tie_and_two_completed']+=1
        if self.prefix_blocks[0]!=self.prefix_blocks[1] or self.sizes[0]!=self.sizes[1]:return
        tt['equal_coverage']+=1
        if not 3072<=r.full.length<=6144:return
        tt['bounded_target']+=1;valid=[]
        for k,a,b in pairs:
            origins=(a[3],a[1][0],b[3],b[1][0],r.full.prompt)
            n=r.passages[k][1]
            if all(self.lookup[v][0]<=6144 and self.lookup[v][2][k]+n<=self.lookup[v][0]-32 for v in origins):
                valid.append((k,n,origins))
        if not valid:return
        tt['all_inputs_visible']+=1
        k,n,v=min(valid,key=lambda item:(-item[1],item[0]))
        self.examples.append(dict(ordinal=self.i,session=fingerprint(r.session),component=k,length=n,
                                  ref=self.routed,sources=dict(zip(('A','A2','B','B2','Z'),[h.hex() for h in v])),
                                  available=len(valid),local_prefix_blocks=self.prefix_blocks[0],coverage=self.sizes[0]))


def roster():
    source=read(OUT/'rag-residency.json');assert source['trace']==digest(SOURCE)
    refs=read(OUT/'joint-opportunity-results.json')['conditions']
    traces=read_records(SOURCE);lengths=source_lengths(source);work=weights(traces,lengths)['clipped_length']
    ts=[int(r['timestamp']) for r in traces];span=ts[-1]-ts[0];catalog={}
    contexts=[Census(65536,'remaining','clipped_length',p,100*sum(work),2*p*span,lookup=catalog) for p in (25,70,95)]
    for i,rec in enumerate(traces):
        r=request(rec,lengths)
        p=[k for group in rec['hash_ids'].values() for k in group if lengths[k]>0]
        catalog[r.full.prompt]=(r.full.length,p,{k:a for k,(a,n,h) in r.passages.items()})
        for c in contexts:c.arrive(r,i,ts[i]-ts[0],work[i])
    groups={};seen=set()
    for c in contexts:
        proof=c.result(span,len(traces));assert proof==next(r for r in refs if (r['budget'],r['queue'],r['duration_law'],r['load_percent'])==(65536,'remaining','clipped_length',c.offered))
        assert len(c.examples)==c.total['all_inputs_visible'] and c.total['tie_and_two_completed']==proof['totals']['joint']
        examples=sorted(c.examples,key=lambda e:fingerprint('census-sample-v1',c.offered,e['ordinal']))[:128]
        for e in examples:
            e['uid']=fingerprint('census-view-v1',e['component'],e['sources'])
            seen.update(e['sources'].values())
        groups[str(c.offered)]=dict(total=len(traces),path=proof['event_sha256'],counters=dict(c.total),n=len(c.examples),
                                    sample=len(examples),inclusion_probability=len(examples)/len(c.examples) if examples else 1.,rows=examples)
    return groups,{h.hex():v for h,v in catalog.items() if h.hex() in seen},lengths


def renderer(lookup,lengths):
    tok=Tokenizer.from_file(str(ENC));sep=tok.encode('\n\n',add_special_tokens=False).ids
    dev=Path('../kv-e1-inputs/dev-v1.1.json');corpus=read(dev)['data'];titles=[fingerprint(a['title']) for a in corpus]
    query=set()
    for r in read_records(PRIVATE/'rag'/(FILES['user_input']+'.jsonl')):
        query.add(r[next(k for k in r if k!='token_length')])
    @lru_cache(maxsize=None)
    def article(j):
        pars=corpus[j]['paragraphs'];tokens=[]
        for p in pars:tokens.extend(tok.encode(p['context'],add_special_tokens=False).ids+sep)
        return tokens
    n_titles=len(titles)
    def owner(k):return int(fingerprint('census-dev-article-v1',k),16)%n_titles
    @lru_cache(maxsize=None)
    def component(k):
        j=owner(k);source=article(j);size=lengths[k]
        offset=int(fingerprint('census-window-v1',k),16)%len(source)
        tokens=[]
        if k in query:
            ps=corpus[j]['paragraphs'];p=ps[int(fingerprint('census-question-v1',k),16)%len(ps)]
            tokens+=tok.encode(p['qas'][0]['question'],add_special_tokens=False).ids
        while len(tokens)<size:
            step=min(len(source)-offset,size-len(tokens));tokens.extend(source[offset:offset+step]);offset=0
        return tokens[:size]
    @lru_cache(maxsize=None)
    def full(h):
        n,parts,_=lookup[h];v=[x for k in parts for x in component(k)];assert len(v)==n
        return v
    return lambda k:titles[owner(k)],component,full


def render():
    groups,lookup,lengths=roster()
    title,component,full=renderer(lookup,lengths);dev=Path('../kv-e1-inputs/dev-v1.1.json')
    unique={};public={}
    for g in groups.values():
        for r in g['rows']:
            k=r['component'];n=r['length']
            v={role:dict(tokens=full(h),start=lookup[h][2][k]) for role,h in r['sources'].items()}
            assert all(u['tokens'][u['start']:u['start']+n]==component(k) for u in v.values())
            equality=len({tuple(v[w]['tokens'][:v[w]['start']]) for w in 'ABZ'})<3
            e=dict(id=r['uid'],length=n,views=v);assert e==unique.setdefault(r['uid'],e)
            meta=public.setdefault(r['uid'],dict(component=k,article=title(k),sessions=[],alias=equality))
            if r['session'] not in meta['sessions']:meta['sessions'].append(r['session'])
    ROOT.mkdir(exist_ok=True);path=ROOT/'inputs.json.gz';atomic_json(path,list(unique.values()))
    return dict(protocol=digest(PROTO),release=digest(SOURCE),text=digest(dev),tokenizer=digest(ENC),groups=groups,metadata=public,
                private=digest(path),unique=len(unique),alias=sum(r['alias'] for r in public.values()))


if __name__=='__main__':
    d=render();atomic_json(COHORT,d);print({k:(g['n'],g['sample']) for k,g in d['groups'].items()},d['unique'],d['alias'])
