"""Run dense and two sparse repair thresholds with real decoded answers on a single allocated H100."""
import gzip
import json
import os
from pathlib import Path
import time

import torch

import kv_executor as ref
from kv_paired_run import qa_score
from kv_packed_prefill import FIRST_UPPER,packed_prefill,prepare_reference


def answer(model,tok,logits,cache,eos,acceptable):
    first=int(logits.argmax())
    ids=ref.greedy_after(model,cache,first,24,eos)
    text=tok.decode(ids,skip_special_tokens=True).strip()
    quality=qa_score(text,acceptable)
    return dict(ids=ids,answer=text,em=bool(quality['em']),f1=float(quality['f1']))


@torch.inference_mode()
def main():
    assert os.environ.get('SLURM_JOB_ID') and 'H100' in torch.cuda.get_device_name()
    prepare_reference()
    model,tok=ref.load_hf('model','cuda','bfloat16')
    assert model.config.num_hidden_layers==36
    eos=model.generation_config.eos_token_id
    eos={eos} if isinstance(eos,int) else set(eos)
    recovery=ref.Reference(model,FIRST_UPPER)
    with gzip.open('probe.json.gz','rt') as f:payload=json.load(f)
    assert len(payload['families'])==8 and len(payload['thresholds'])==2
    dest=Path('answers.json')
    if dest.exists():raise FileExistsError(dest)
    result=dict(job=os.environ['SLURM_JOB_ID'],gpu=torch.cuda.get_device_name(),rows=[])
    for index,family in enumerate(payload['families']):
        start=time.monotonic();z=family['views']['Z'];length=family['length']
        matched=list(range(z['start'],z['start']+length));n=len(z['tokens'])
        case=dict(tokens=z['tokens'],matched=matched,anchors=list(range(n-32,n)),donors={})
        for w in 'AB':
            v=family['views'][w]
            assert v['tokens'][v['start']:v['start']+length]==z['tokens'][z['start']:z['start']+length]
            case['donors'][w]=dict(tokens=v['tokens'],map={i:v['start']+j for j,i in enumerate(matched)})
        logits,cache,_=ref.prefill(model,z['tokens'])
        gold=family['answers'];dense=answer(model,tok,logits,cache,eos,gold);del cache
        values=logits.topk(2).values
        row=dict(id=family['id'],n=n,eligible=length,dense=dense,dense_top2_margin=float(values[0]-values[1]),arms={})
        for w in 'AB':
            donor=recovery.donor_kv(case,w)
            if index==0 and w=='A':
                a,c,kept,_,_=packed_prefill(model,case,donor,0.,forced=range(n))
                out=answer(model,tok,a,c,eos,gold)
                row['control']=dict(max_abs=float((a-logits).abs().max()),same_tokens=out['ids']==dense['ids'],
                                    same_first=out['ids'][0]==dense['ids'][0],complete=int(kept.numel())==n)
                del c,a
            previous={}
            for k,tau in sorted(payload['thresholds'].items()):
                a,c,kept,_,scores=packed_prefill(model,case,donor,tau)
                out=answer(model,tok,a,c,eos,gold)
                active=int(kept.numel());assert n-active==int((scores<=tau).sum())
                row['arms'][w+'/'+k]=dict(out,active=active,reused=n-active,same_tokens=out['ids']==dense['ids'],
                        same_first=out['ids'][0]==dense['ids'][0])
                previous[k]=active
                del c,a,kept,scores
            assert previous['development_median']>=previous['fixed']
            del donor
        row['seconds_including_decode']=time.monotonic()-start
        result['rows'].append(row)
        result['peak_allocated_gib']=torch.cuda.max_memory_allocated()/2**30
        tmp=Path('answers.part');tmp.write_text(json.dumps(result,allow_nan=False));tmp.replace(dest)
        print('family',index+1,'dense F1',dense['f1'],'elapsed',round(row['seconds_including_decode'],2),flush=True)
        if 'control' in row and not all(row['control'][k] for k in ('same_first','same_tokens','complete')):
            raise RuntimeError('Forced fresh control differs; partial diagnostic preserved')


if __name__=='__main__':main()
