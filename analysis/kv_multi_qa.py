"""Build answerable paired questions on the two real support passages in each staged request."""
from collections import defaultdict
from itertools import product
from pathlib import Path
import re
import string

import numpy as np
from scipy.special import expit
from tokenizers import Tokenizer

from analysis.kv_cache_residency import digest, read
from analysis.kv_multiple_policy import COHORT, FIT, open_inputs
from analysis.kv_overnight_screen import OUT, PRIVATE, atomic_json, fingerprint
from analysis.kv_rag_row_history import metadata_rows
from analysis.kv_rag_transfer_eval import pred, select
from analysis.kv_rag_transfer_inputs import CORPUS, ENC
from analysis.kv_wrapped_quality_policy import signed_input


LEAD='<|im_start|>user\nRead the supplied excerpts. Answer the final question with only the shortest correct answer from the text.\n\nExcerpts:\n'
TAIL='\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
PUNCT=str.maketrans('','',string.punctuation)


def words(s):
    return ' '.join(re.sub(r'\b(a|an|the)\b',' ',s.lower().translate(PUNCT)).split())


def contains(text, phrase):
    return bool(phrase) and ' '+phrase+' ' in ' '+text+' '


def candidates(para, boundary, other, encode):
    options=[]
    for question in para['qas']:
        answers=question['answers']
        present=[a for a in answers if 0<=a['answer_start'] and
                 a['answer_start']+len(a['text'])<=boundary and
                 para['context'][a['answer_start']:a['answer_start']+len(a['text'])]==a['text']]
        gold=list(dict.fromkeys(a['text'] for a in answers))
        normalized={words(g) for g in gold}
        if not present or '' in normalized or any(contains(other,g) for g in normalized):
            continue
        suffix=encode('\n\nFinal question: '+question['question']+TAIL)
        options.append(dict(id=question['id'],suffix=suffix,answers=gold,aliases=sorted(normalized)))
    return options


def metadata(spans,model):
    per=[]
    for s in spans:
        x,_=signed_input(s)
        signed=float(pred(model['signed_metadata'],x))*s['length']
        counts=[float(expit(pred(model['row_metadata'],metadata_rows(s,w))).sum()) for w in 'AB']
        per.append((signed,counts[0]-counts[1],float(x[0])))
    signed,row,suffix=np.sum(per,axis=0)
    return dict(signed_metadata=select(signed,int(suffix<0)),row_metadata=select(row,int(suffix<0)),
                signed_gap=float(signed),row_gap=float(row))


def run():
    record,tasks=open_inputs();fit=read(FIT)
    assert fit['cohort']==digest(COHORT) and record['tokenizer']==digest(ENC) and record['corpus']==digest(CORPUS)
    tok=Tokenizer.from_file(str(ENC))
    def encode(s):return tok.encode(s,add_special_tokens=False).ids
    intro=encode(LEAD)
    assert intro[0]==tok.token_to_id('<|im_start|>')
    by_title={fingerprint(a['title']):a['paragraphs'] for a in read(CORPUS)['data']}
    outcomes=[];all_hist={};dispatch=[];key=[];by_threshold=defaultdict(list);excluded=[]
    for source,req in zip(record['rows'],tasks,strict=True):
        spans=req['spans'];assert req['id']==source['id']
        z=spans[0]['views']['Z']['tokens'];parts=[];paragraphs=[];bounds=[]
        for s,ref in zip(spans,source['spans'],strict=True):
            n=s['length'];start=s['views']['Z']['start'];ids=z[start:start+n]
            assert s['views']['Z']['tokens']==z and ref['passage']==s['passage']
            matches=[]
            for para in by_title[ref['article_sha256']]:
                encoded=tok.encode(para['context'],add_special_tokens=False)
                if encoded.ids[:n]==ids:
                    matches.append((para,encoded.offsets[n-1][1]))
            if len(matches)!=1:raise ValueError('support paragraph is not uniquely identifiable')
            para,bound=matches[0];paragraphs.append(para);bounds.append(bound)
            parts.append(words(para['context'][:bound]))
        options=[candidates(p,b,parts[1-i],encode) for i,(p,b) in enumerate(zip(paragraphs,bounds,strict=True))]
        if not all(options):
            excluded.append(dict(id=req['id'],available=list(map(len,options))))
            continue
        pair=min(product(*options),key=lambda u:(abs(len(u[0]['suffix'])-len(u[1]['suffix'])),fingerprint(req['id'],u[0]['id'],u[1]['id'])))
        seq=sorted((s['views']['Z']['start'],s['length']) for s in spans)
        (s0,n0),(s1,n1)=seq
        assert s0+n0<=s1
        outside=[words(tok.decode(part,skip_special_tokens=False)) for part in (z[:s0],z[s0+n0:s1],z[s1+n1:])]
        meta=[];choices=defaultdict(list)
        for j,q in enumerate(pair):
            wrapped=[];ident=fingerprint('multi-qa-v1',req['id'],q['id'])
            for s in spans:
                nested={role:dict(tokens=intro+old['tokens']+(q['suffix'] if role=='Z' else []),
                                  start=len(intro)+old['start']) for role,old in s['views'].items()}
                for role,v in nested.items():
                    start=v['start'];old=s['views'][role];n=s['length']
                    assert v['tokens'][start:start+n]==old['tokens'][old['start']:old['start']+n]
                w=dict(id=s['id'],passage=s['passage'],length=s['length'],views=nested);wrapped.append(w)
                past=dict(id=s['id'],length=s['length'],views={k:nested[k] for k in ('A','A2','B','B2')})
                assert all_hist.setdefault(s['id'],past)==past
            assert wrapped[0]['views']['Z']['tokens']==wrapped[1]['views']['Z']['tokens']
            curr=wrapped[0]['views']['Z']['tokens'];assert curr[:len(intro)+len(z)]==intro+z
            dispatch.append(dict(id=ident,request=req['id'],spans=wrapped))
            key.append(dict(id=ident,answers=q['answers']))
            for t,c in fit['operating_points'].items():choices[t].append(metadata(wrapped,c['models']))
            meta.append(dict(id=ident,question=q['id'],owner_span=spans[j]['id'],target_tokens=len(curr),
                             target_hash=fingerprint(curr),suffix_length=len(q['suffix']),
                             any_alias_outside_both=any(contains(text,a) for text in outside for a in q['aliases']),
                             verified_in_support=True))
        for t,dec in choices.items():
            by_threshold[t].append(dict(id=req['id'],length_matched=meta[0]['target_tokens']==meta[1]['target_tokens'],variants=dec))
        outcomes.append(dict(id=req['id'],options=list(map(len,options)),variants=meta))
    root=PRIVATE/'multi-qa';files={}
    for name,values in [('dispatch',dispatch),('history',list(all_hist.values())),('reference',key)]:
        path=root/(name+'.json.gz');atomic_json(path,values);files[name]=digest(path)
    assert len(dispatch)==len(key)==2*len(outcomes) and len({a['id'] for a in key})==len(key)
    assert {r['id'] for r in key}=={r['id'] for r in dispatch}
    summary={}
    for t,rows in by_threshold.items():
        summary[t]={}
        for tag,subset in [('all',rows),('equal_lengths',[r for r in rows if r['length_matched']])]:
            summary[t][tag]=dict(requests=len(subset),flips={arm:sum(r['variants'][0][arm]!=r['variants'][1][arm] for r in subset)
                                                            for arm in ('signed_metadata','row_metadata')})
    return dict(protocol=digest(OUT/'multi-qa-feasibility-protocol.md'),cohort=digest(COHORT),fit=digest(FIT),
                tokenizer=digest(ENC),corpus=digest(CORPUS),selected=len(outcomes),questions=len(key),excluded=excluded,
                outside_alias_questions=sum(v['any_alias_outside_both'] for r in outcomes for v in r['variants']),
                public_rows=outcomes,metadata=dict(by_threshold),summary=summary,private=files)


if __name__=='__main__':
    d=run();atomic_json(OUT/'multi-qa-feasibility-results.json',d)
    print(d['selected'],d['questions'],d['outside_alias_questions'],d['summary'])
