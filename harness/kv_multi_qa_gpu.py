"""Generate both potential donor answers and dense reference without opening an answer key."""
import gzip
import json
import os
from pathlib import Path

import numpy as np
import torch

import kv_executor as ref
from kv_multi_origin import materialize
from kv_packed_prefill import FIRST_UPPER,packed_prefill,prepare_reference
from kv_paired_run import calibrated,maxerr


def decode(model,tokenizer,logits,cache,eos):
    ids=ref.greedy_after(model,cache,int(logits.argmax()),24,eos)
    return dict(ids=ids,text=tokenizer.decode(ids,skip_special_tokens=True).strip(),
                truncated=len(ids)==24 and ids[-1] not in eos)


def store(path,value):
    tmp=path.with_suffix('.part')
    tmp.write_text(json.dumps(value,allow_nan=False))
    tmp.replace(path)


@torch.inference_mode()
def main():
    assert os.environ.get('SLURM_JOB_ID') and 'H100' in torch.cuda.get_device_name()
    with gzip.open('probe.json.gz','rt') as f:payload=json.load(f)
    assert set(payload)=={'pairs','thresholds','lock','shard'} and len(payload['pairs'])==6
    assert len(payload['lock'])==64 and all(len(pair)==2 for pair in payload['pairs'])
    prepare_reference();model,tok=ref.load_hf('model','cuda','bfloat16')
    assert model.config.num_hidden_layers==36
    stop=model.generation_config.eos_token_id;eos={stop} if isinstance(stop,int) else set(stop)
    reference=ref.Reference(model,FIRST_UPPER);all_scores={}
    dest=Path('output.json')
    if dest.exists():raise FileExistsError(dest)
    result=dict(job=os.environ['SLURM_JOB_ID'],gpu=torch.cuda.get_device_name(),lock=payload['lock'],shard=payload['shard'],rows=[])
    for group,pair in enumerate(payload['pairs']):
        assert pair[0]['request']==pair[1]['request']
        # The wrapped questions are appended after both eligible spans. Precomputed source K/V
        # and rotary offsets remain the same across this pair of targets.
        cases={};donors={}
        for w in 'AB':
            cases[w],donors[w]=materialize(pair[0]['spans'],w,reference)
        for j,task in enumerate(pair):
            spans=task['spans'];z=spans[0]['views']['Z']['tokens'];n=len(z)
            assert z==spans[1]['views']['Z']['tokens']
            active_control=group==0 and j==0
            for s,orig in zip(spans,pair[0]['spans'],strict=True):
                assert s['length']==orig['length'] and s['views']['Z']['start']==orig['views']['Z']['start']
                assert all(s['views'][w]==orig['views'][w] for w in 'AB')
            logits,cache,_=ref.prefill(model,z)
            row=dict(id=task['id'],request=task['request'],n=n,dense=decode(model,tok,logits,cache,eos),arms={})
            del cache
            for w in 'AB':
                case=dict(cases[w],tokens=z,anchors=list(range(n-32,n)));donor=donors[w]
                if active_control and w=='A':
                    baseline,noise=calibrated(model,case)
                    assert maxerr(baseline,logits)<=max(noise)
                    fresh,c,kept,_,_=packed_prefill(model,case,donor,0.,forced=range(n))
                    row['control']=dict(tolerance=max(noise),fresh_error=maxerr(fresh,logits),
                                        fresh_tokens_same=decode(model,tok,fresh,c,eos)['ids']==row['dense']['ids'],
                                        all_rows=int(kept.numel())==n)
                    del c
                previous=None;last_kept=None
                for label in ('development_median','fixed'):
                    tau=payload['thresholds'][label]
                    pred,c,kept,_,score=packed_prefill(model,case,donor,tau)
                    out=decode(model,tok,pred,c,eos);del c
                    points=score.float().cpu().numpy();assert len(points)==len(case['matched'])
                    if previous is None:
                        previous=points.copy();all_scores[task['id']+'/'+w]=previous
                    else:assert np.array_equal(previous,points)
                    failures=int((points>tau).sum());live=int(kept.numel())
                    assert live==n-len(points)+failures
                    assert last_kept is None or last_kept>=live
                    last_kept=live
                    row['arms'][w+'/'+label]=dict(**out,failed=failures,active=live)
                    if active_control and w=='A' and label=='development_median':
                        check=reference.run(case,kept.tolist(),donor[0],record_keys=False)
                        ctrl=row['control'];ctrl['matched_mask_error']=maxerr(check['logits'],pred)
                        ctrl['matched_mask_first_same']=int(check['logits'].argmax())==int(pred.argmax())
                        ctrl['matched_rows_checked']=len(case['matched'])
                        del check
                if active_control and w=='A':
                    c=row['control'];ok=(c['all_rows'] and c['fresh_tokens_same'] and c['fresh_error']<=c['tolerance']
                        and c['matched_mask_first_same'] and c['matched_mask_error']<=c['tolerance'])
                    if not ok:
                        store(Path('control-failure.json'),c);raise RuntimeError(f'Numerical control failed: {c}')
            result['rows'].append(row);store(dest,result)
            print('checked',len(result['rows']),task['id'],n,flush=True)
        del donors
    np.savez_compressed('current.npz',**all_scores)
    result['peak_allocated_gib']=torch.cuda.max_memory_allocated()/2**30
    store(dest,result)


if __name__=='__main__':main()
