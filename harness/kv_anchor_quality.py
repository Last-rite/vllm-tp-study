"""Measure teacher-forced and greedy continuations after reference and fast receiver prefills."""
import gzip,json,os
from pathlib import Path
import numpy as np
import torch
from transformers import DynamicCache

import kv_executor as ref
from kv_anchor_attention import anchor_attention
from kv_long_service import case_and_cache
from kv_natural_output_quality import compare,records
from kv_packed_prefill import FIRST_UPPER,packed_prefill,prepare_reference


def continuation(model,cache,prompt_length,role,gold,eos):
    model.config._attn_implementation='sdpa'
    try:
        logp=records(model,cache,role,gold)
        assert cache.get_seq_length()==prompt_length+len(role)+len(gold)-1
        cache.crop(prompt_length)
        assert cache.get_seq_length()==prompt_length
        src=role
        tokens=[]
        for _ in range(32):
            hidden=model.model(input_ids=torch.tensor([src],device=model.device),past_key_values=cache,use_cache=True).last_hidden_state
            k=int(model.lm_head(hidden[:,-1:]).argmax(-1).item());tokens.append(k)
            if k in eos:break
            src=[k]
        return logp,tokens
    finally:model.config._attn_implementation='eager'


@torch.inference_mode()
def main():
    with gzip.open('probe.json.gz','rt') as f:d=json.load(f)
    prepare_reference();model,_=ref.load_hf('model','cuda','bfloat16')
    reference=ref.Reference(model,FIRST_UPPER)
    ids=model.generation_config.eos_token_id
    eos=set(ids if isinstance(ids,(list,tuple)) else [ids])
    out=dict(design=d['design'],job=os.environ['SLURM_JOB_ID'],device=torch.cuda.get_device_name(),rows=[])
    assert 'H100' in out['device']
    for e in d['cases']:
        case,donors=case_and_cache(model,reference,e);gold=e['gold'];n=len(case['tokens'])
        model.config._attn_implementation='sdpa'
        cache=DynamicCache(config=model.config)
        model.model(input_ids=torch.tensor([case['tokens']],device=model.device),past_key_values=cache,use_cache=True)
        dense,base=continuation(model,cache,n,d['role'],gold,eos)
        del cache
        row=dict(id=e['id'],arms={},dense_greedy_length=len(base))
        for name in (['A','B','fresh'] if e['control'] else ['A','B']):
            with anchor_attention(model):
                _,cache,selected,_,sc=packed_prefill(model,case,donors['A' if name=='fresh' else name],d['tau'],forced=range(n) if name=='fresh' else None)
            z,gen=continuation(model,cache,n,d['role'],gold,eos)
            common=next((i for i,(x,y) in enumerate(zip(base,gen)) if x!=y),min(len(base),len(gen)))
            info=dict(compare(dense,z,gold),common_prefix=common,greedy_equal=gen==base,greedy_length=len(gen))
            if sc is not None:
                flag=(sc>d['tau']).cpu().numpy()
                info.update(n=len(flag),failed=int(flag.sum()),flags_hex=np.packbits(flag,bitorder='little').tobytes().hex())
                assert len(selected)==n-len(flag)+int(flag.sum())
            row['arms'][name]=info
            del cache,z
        out['rows'].append(row);p=Path('quality.json');tmp=p.with_suffix('.part');tmp.write_text(json.dumps(out,allow_nan=False));tmp.replace(p)
        print('completed',len(out['rows']),e['id'][:10],flush=True)
        del dense,donors
if __name__=='__main__':main()
