"""Create matched 32-token real-question interventions and score pre-dispatch decisions."""
from pathlib import Path
from statistics import mean
import argparse

import numpy as np
from scipy.special import expit
from tokenizers import Tokenizer

from analysis.kv_cache_residency import read,digest
from analysis.kv_capacity_transfer import cases as capacity_cases
from analysis.kv_history_report import paired
from analysis.kv_overnight_screen import OUT,PRIVATE,atomic_json,private_rows,fingerprint
from analysis.kv_rag_attention_transport import ratios
from analysis.kv_rag_row_history import row_features
from analysis.kv_rag_transfer_eval import meta,pred,select
from analysis.kv_rag_transfer_inputs import CORPUS,ENC


def create():
    xs=capacity_cases();tok=Tokenizer.from_file(str(ENC))
    corpus=read(CORPUS)['data']
    lookup={q['id']:(a['title'],p) for a in corpus for p in a['paragraphs'] for q in p['qas']}
    rows=[];public=[];suffix=tok.encode('\nAnswer:',add_special_tokens=False).ids
    for e in sorted(xs,key=lambda r:fingerprint('paired-question-blocks',r['id'])):
        name,para=lookup[e['question']];base=tok.encode(para['context'],add_special_tokens=False)
        n=e['length'];v=e['views'];z=v['Z'];start=z['start']
        assert z['tokens'][start:start+n]==base.ids[:n]
        cutoff=base.offsets[n-1][1];opts=[];seen=set()
        for q in sorted(para['qas'],key=lambda x:fingerprint('question-assignment-v1',x['id'])):
            text=tok.encode('\nQuestion: '+q['question'],add_special_tokens=False).ids+suffix
            if len(text)>32 or tuple(text) in seen:continue
            if not any(ans['answer_start']+len(ans['text'])<=cutoff for ans in q['answers']):continue
            seen.add(tuple(text));block=z['tokens'][-32:][:32-len(text)]+text
            assert len(block)==32;opts.append((q['id'],block))
            if len(opts)==3:break
        if len(opts)<3:continue
        original={w:v[w] for w in ('A','B','A2','B2','Z')}
        qs={w:q for w,(q,_) in zip('ABC',opts)};blocks={w:block for w,(_,block) in zip('ABC',opts)}
        rows.append(dict(id=e['id'],length=n,article=e['article_sha256'],views=original,blocks=blocks))
        public.append(dict(id=e['id'],length=n,questions=qs,article=e['article_sha256'],block_hash={w:fingerprint(t) for w,t in blocks.items()},
                           sizes={w:len(vv['tokens']) for w,vv in original.items()}))
        if len(rows)==48:break
    assert len(rows)>=24 and len({r['article'] for r in rows})==len(rows)
    p=PRIVATE/'question-intervention.json.gz';atomic_json(p,rows)
    atomic_json(OUT/'question-cohort.json',dict(protocol=digest(OUT/'question-intervention-protocol.md'),source=digest(OUT/'capacity-transfer-cohort.json'),private=digest(p),rows=public))
    print('question families',len(rows),flush=True)


def cases():
    p=PRIVATE/'question-intervention.json.gz';assert digest(p)==read(OUT/'question-cohort.json')['private']
    return private_rows(p)


def swap(view,block):
    assert len(block)==32
    return dict(tokens=view['tokens'][:-32]+block,start=view['start'])


def variants(e):
    old=e['views'];v=dict(old)
    for w in 'AB':v[w+'2']=swap(old[w+'2'],e['blocks'][w])
    for q in 'ABC':
        z=swap(old['Z'],e['blocks'][q])
        assert z['tokens'][:-32]==old['Z']['tokens'][:-32]
        yield q,dict(e,views=dict(v,Z=z))


def decide(e,signals):
    base=read(OUT/'row-history-lock.json');out={}
    for name,trained in base['arms'].items():
        tau=trained['threshold'];arms={}
        for q,t in variants(e):
            v=t['views'];m=np.column_stack([meta(t),np.log(ratios(t))]);fallback=int(m[0,0]<m[1,0])
            estimates={a:[] for a in trained['models']};overlap=[]
            for w in 'AB':
                x=row_features(t,w,signals[w],base['scales'],tau)
                for a,f in trained['models'].items():estimates[a].append(float(expit(pred(f,x[a])).sum()))
                u=set(v['Z']['tokens'][-32:]);h=set(v[w+'2']['tokens'][-32:]);overlap.append(len(u&h)/max(1,len(u|h)))
            gaps={a:u-v for a,(u,v) in estimates.items()}
            gaps['signed_metadata']=float(pred(trained['signed_metadata'],m[0]-m[1]))*e['length']
            picks={a:select(g,fallback) for a,g in gaps.items()}
            picks['follow_question']={'A':0,'B':1}.get(q,select(overlap[1]-overlap[0],fallback))
            arms[q]=picks
        out[name]=dict(tau=tau,variants=arms)
    return out


def summarize(rows):
    if not rows:return {}
    out={}
    for name in rows[0]['outcomes']:
        mechanism=[];both=0;ties=0;contrasts={a:[[],[],[]] for a in ['row_metadata','signed_metadata','follow_question','l1']}
        for evidence in rows:
            d=evidence['outcomes'][name];ca=d['A'];cb=d['B']
            a=ca['failed'][1]-ca['failed'][0];b=cb['failed'][0]-cb['failed'][1]
            mechanism.append((a+b)/2);both+=a>0 and b>0;ties+=a==0 or b==0
            for arm,xs in contrasts.items():
                def g(s):return s['failed'][s['choices'][arm]]-s['failed'][s['choices']['mse']]
                repeat=(g(ca)+g(cb))/2;fresh=g(d['C'])
                for v,arr in zip((repeat,fresh,repeat-fresh),xs):arr.append(v)
        out[name]=dict(n=len(rows),matched_vs_other_rows=paired(mechanism),both_matched_strictly_better=both,
                       tie_in_either_repeat=ties,mse_over={a:{k:paired(v) for k,v in zip(('matched','fresh','within_family_difference'),xs)} for a,xs in contrasts.items()})
    return out


if __name__=='__main__':create()
