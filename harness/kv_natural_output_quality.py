"""Teacher-force eight real response tokens after matching dense and two routed prefills."""
import gzip,json,os
from hashlib import sha256
from pathlib import Path
import numpy as np
import torch
import kv_executor as ref
from kv_long_service import case_and_cache
from kv_packed_prefill import FIRST_UPPER,packed_prefill,prepare_reference


def records(model,cache,role,gold):
    append=role+gold[:-1]
    out=model(input_ids=torch.tensor([append],device=model.device),past_key_values=cache,use_cache=True).logits[0]
    return torch.log_softmax(out[len(role)-1:].float(),dim=-1)


def compare(a,b,gold):
    j=torch.arange(len(gold),device=a.device);g=torch.tensor(gold,device=a.device)
    a_gold=a[j,g];b_gold=b[j,g]
    return dict(nll_dense=float(-a_gold.mean()),nll=float(-b_gold.mean()),extra_nll=float((a_gold-b_gold).mean()),
                sum_kl=float((a.exp()*(a-b)).sum(1).sum()),equal_argmax=int((a.argmax(1)==b.argmax(1)).sum()),
                correct=int((b.argmax(1)==g).sum()),dense_correct=int((a.argmax(1)==g).sum()),tokens=len(gold))


@torch.inference_mode()
def main():
    with gzip.open('probe.json.gz','rt') as f:packet=json.load(f)
    assert 'H100' in torch.cuda.get_device_name() and os.environ['SLURM_JOB_ID']
    prepare_reference();model,_=ref.load_hf('model','cuda','bfloat16');reference=ref.Reference(model,FIRST_UPPER)
    out=dict(job=os.environ['SLURM_JOB_ID'],design=packet['design'],device=torch.cuda.get_device_name(),rows=[])
    tau=packet['tau'];role=packet['role']
    for e in packet['cases']:
        case,donors=case_and_cache(model,reference,e);gold=e['gold'];n=len(case['tokens'])
        dense,cache,_=ref.prefill(model,case['tokens']);reference_logits=records(model,cache,role,gold);del cache
        r=dict(id=e['id'],arms={},prefill_len=n)
        if e['control']:
            d,c,_=ref.prefill(model,case['tokens']);z=records(model,c,role,gold);del c
            all_l,c,kept,_,_=packed_prefill(model,case,donors['A'],tau,forced=range(n));full=records(model,c,role,gold);del c
            r['control']=dict(dense_repeat_max=float((z-reference_logits).abs().max()),all_fresh_rows=int(kept.numel()),
                 next_dense_repeat=float((dense-d).abs().max()),next_fresh_top1=bool(int(all_l.argmax())==int(dense.argmax())),
                 all_fresh_output=compare(reference_logits,full,gold))
            assert r['control']['all_fresh_rows']==n
        for w in 'AB':
            lg,c,kept,_,score=packed_prefill(model,case,donors[w],tau)
            mask=(score>tau).cpu().numpy().astype(np.uint8);flags=np.packbits(mask,bitorder='little').tobytes()
            test=records(model,c,role,gold);del c
            eff=compare(reference_logits,test,gold)
            assert int(kept.numel())==n-e['length']+int(mask.sum()) and len(mask)==e['length']
            r['arms'][w]=dict(eff,failed=int(mask.sum()),flags_sha256=sha256(flags).hexdigest(),
                            next_top1_dense=bool(int(lg.argmax())==int(dense.argmax())))
        out['rows'].append(r);out['peak_gib']=torch.cuda.max_memory_allocated()/2**30
        dest=Path('quality.json');temp=dest.with_suffix('.part');temp.write_text(json.dumps(out,allow_nan=False));temp.replace(dest)
        print('completed',len(out['rows']),r['id'][:10],flush=True)
        del donors,case
if __name__=='__main__':main()
