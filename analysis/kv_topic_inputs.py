"""Controlled equal-local-geometry workload with stable or switched early topic."""
from collections import Counter
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer

from analysis.kv_cache_residency import read,digest
from analysis.kv_overnight_screen import OUT,PRIVATE,atomic_json,fingerprint
from analysis.kv_rag_transfer_inputs import CORPUS,ENC


ROOT=PRIVATE/'topic-continuity'
COHORT=OUT/'topic-continuity-cohort.json'
ROLES=('A','B','A2','B2','ZA','ZB')


def make():
    tok=Tokenizer.from_file(str(ENC))
    def enc(text):return tok.encode(text,add_special_tokens=False).ids
    corpus=read(CORPUS)['data'];by={fingerprint(r['title']):r for r in corpus}
    old={r['article_sha256'] for name in ('rag-transfer','transport','row-history','capacity-transfer') for r in read(OUT/(name+'-cohort.json'))['rows']}
    old.update(s['article_sha256'] for r in read(OUT/'multi-passage-cohort.json')['rows'] for s in r['spans'])
    ranked=sorted(set(by)-old,key=lambda h:fingerprint('topic-continuity-titles-v1',h))
    supports=[];topics=[];occupied=set();sep=enc('\n\n')
    for uid in ranked:
        pars=by[uid]['paragraphs']
        inventory=[]
        for p in pars:
            seq=tok.encode(p['context'],add_special_tokens=False)
            if len(seq.ids)<320:continue
            end=seq.offsets[319][1]
            for q in p['qas']:
                note=enc('\nQuestion: '+q['question']+'\nAnswer:')
                if len(note)>32:continue
                if any(a['answer_start']+len(a['text'])<=end and p['context'].startswith(a['text'],a['answer_start']) for a in q['answers']):
                    inventory.append((fingerprint('topic-support-q',q['id']),q['id'],seq.ids[:320],note))
        if inventory:
            _,qid,span,question=min(inventory)
            supports.append((uid,qid,span,question));occupied.add(uid)
            if len(supports)==24:break
    assert len(supports)==24
    for uid in ranked:
        if uid in occupied:continue
        stream=[]
        for p in by[uid]['paragraphs']:
            stream.extend(enc(p['context']));stream.extend(sep)
            if len(stream)>=3320:break
        if len(stream)>=3320:
            topics.append((uid,stream));occupied.add(uid)
            if len(topics)==48:break
    assert len(topics)==48
    filler=[];filler_titles=[]
    for uid in ranked:
        if uid in occupied:continue
        filler_titles.append(uid)
        for p in by[uid]['paragraphs']:
            filler.extend(enc(p['context']));filler.extend(sep)
        if len(filler)>=24000:break
    assert len(filler)>=24000
    def background(salt,n):
        offset=int(fingerprint('topic-background-v1',salt),16)%(len(filler)-n+1)
        return filler[offset:offset+n]
    records=[];public=[];history=[]
    assignments=sorted(range(24),key=lambda i:fingerprint('topic-history-side-v1',i))
    for i,(article,qid,span,question) in enumerate(supports):
        topic=topics[2*i:2*i+2];family=fingerprint('topic-family-v1',article,*[h for h,_ in topic])
        prev=0 if i in assignments[:12] else 1
        role_topic=dict(A=0,B=1,ZA=0,ZB=1,A2=prev,B2=prev)
        blocks={};ends=set();starts=set();nonce={}
        for role,slot in [('A',0),('B',0),('ZA',1),('ZB',1),('A2',2),('B2',3)]:
            stream=topic[role_topic[role]][1]
            for off in range(48):
                pos=816*slot+off;block=stream[pos:pos+768]
                if block[-1] not in ends:break
            else:raise ValueError('no unequal natural end token')
            blocks[role]=block;ends.add(block[-1])
            for off in range(256):
                x=background((family,role,off),32)
                if x[0] not in starts:break
            else:raise ValueError('insufficient distinct openings')
            starts.add(x[0]);nonce[role]=x
        common=background((family,'bridge'),512)
        tail=background((family,'post-passage'),3584-1312-320-len(question))+question
        for width in (128,512):
            hh=fingerprint('topic-past-v1',family,width);views={}
            for role in ROLES:
                ids=nonce[role]+common[:512-width]+blocks[role]+common[-width:]+span+tail
                assert len(ids)==3584 and ids[1312:1632]==span
                views[role]=dict(tokens=ids,start=1312)
            assert len({tuple(v['tokens']) for v in views.values()})==6
            h=dict(id=hh,length=320,views={w:views[w] for w in ('A','B','A2','B2')});history.append(h)
            for g,z in enumerate(('ZA','ZB')):
                uid=fingerprint('topic-eval-v1',family,width,g)
                v={**h['views'],'Z':views[z]}
                for w in ('A','B','A2','B2'):
                    assert v[w]['tokens'][0]!=v['Z']['tokens'][0]
                    assert v[w]['tokens'][1312-width:1312]==v['Z']['tokens'][1312-width:1312]
                    assert v[w]['tokens'][1311-width]!=v['Z']['tokens'][1311-width]
                e=dict(id=uid,length=320,views=v);records.append(e)
                public.append(dict(id=uid,family=family,history=hh,bridge=width,history_topic=prev,current_topic=g,
                                   aligned=prev==g,support=article,topics=[h for h,_ in topic],question=qid,
                                   views={k:fingerprint(view) for k,view in v.items()}))
    ROOT.mkdir(exist_ok=True)
    files={}
    for name,data in [('tasks',records),('history',history),('reveal',[dict(id=r['id'],length=r['length'],views={w:r['views'][w] for w in ('A','B','Z')}) for r in records])]:
        p=ROOT/(name+'.json.gz');atomic_json(p,data);files[name]=digest(p)
    df=Counter();train_titles=sorted(set(by)-occupied);assert not set(train_titles)&occupied
    for uid in train_titles:
        seen=set()
        for p in by[uid]['paragraphs']:seen.update(enc(p['context']))
        df.update(seen)
    terms=np.arange(tok.get_vocab_size())
    idf=1+np.log((1+len(train_titles))/(1+np.array([df[int(t)] for t in terms])))
    np.save(ROOT/'idf.npy',idf);files['idf']=digest(ROOT/'idf.npy')
    assert len(records)==96 and len(history)==48 and len(occupied)==72 and not occupied&old
    return dict(protocol=digest(OUT/'topic-continuity-protocol.md'),corpus=digest(CORPUS),tokenizer=digest(ENC),
                families=24,requests=len(records),stages=files,rows=public,study_titles=sorted(occupied),
                earlier_focal_title_overlap=len(occupied&old),filler_titles=filler_titles,idf_training_titles=len(train_titles))


if __name__=='__main__':
    d=make();atomic_json(COHORT,d);print(d['families'],d['requests'],d['earlier_focal_title_overlap'],d['idf_training_titles'])
