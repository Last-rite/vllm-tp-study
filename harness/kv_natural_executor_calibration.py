"""Measure the actual zero-prefix fresh versus local-donor service decision on a single H100."""
import gzip,json,os,time
from pathlib import Path
from hashlib import sha256
import numpy as np
import torch
from transformers import DynamicCache
import kv_executor as ref
from kv_packed_prefill import FIRST_UPPER,packed_prefill,prepare_reference

@torch.inference_mode()
def main():
    with gzip.open('probe.json.gz','rt') as f:pack=json.load(f)
    assert 'H100' in torch.cuda.get_device_name() and os.environ['SLURM_JOB_ID']
    prepare_reference();model,_=ref.load_hf('model','cuda','bfloat16');helper=ref.Reference(model,FIRST_UPPER)
    assert model.config._attn_implementation=='eager' and float(model.model.rotary_emb.attention_scaling)==1
    arms=('dense_eager','dense_sdpa','packed_aligned','packed_shifted','packed_max_reuse')
    out=dict(job=os.environ['SLURM_JOB_ID'],design=pack['design'],device=torch.cuda.get_device_name(),arms=arms,rows=[])
    begin=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True);begin.record();end.record();torch.cuda.synchronize()
    for slot,e in enumerate(pack['cases']):
        z=e['target'];origin=e['origin'];n=e['length'];a=origin['start'];b=z['start'];N=len(z['tokens']);tau=pack['tau']
        iz=list(range(b,b+n));io=list(range(a,a+n));assert z['tokens'][b:b+n]==origin['tokens'][a:a+n]
        raw,probe=helper.donor_kv(dict(matched=io,donors={'D':dict(tokens=origin['tokens'],map={i:i for i in io})}),'D')
        def realign():
            shift=torch.full((n,),b-a,dtype=torch.long,device=model.device)
            return {layer:(ref.rerotate(model,k,shift),v) for layer,(k,v) in raw.items()}
        aligned=realign();case=dict(tokens=z['tokens'],anchors=list(range(N-32,N)),matched=iz)
        minimum=list(range(b))+list(range(b+n,N))
        def call(arm):
            if arm.startswith('dense'):
                cache=DynamicCache(config=model.config)
                h=model.model(input_ids=torch.tensor([case['tokens']],device=model.device),past_key_values=cache,use_cache=True).last_hidden_state
                logit=model.lm_head(h[:,-1:])[0,0].float()
                return logit,cache,None
            cache_kv=realign() if arm=='packed_shifted' else aligned
            lg,cache,_,_,score=packed_prefill(model,case,(cache_kv,probe),tau,forced=minimum if arm=='packed_max_reuse' else None)
            return lg,cache,score
        samples={k:[] for k in arms};tokens={};flag={};dense_logit={}
        for rep in range(-1,10):
            # The forward order and its reverse each rotate through all five positions.
            turn=(rep%5+slot)%5;number=list(range(5)) if (rep//5)%2==0 else list(reversed(range(5)))
            for step in number:
                arm=arms[(step+turn)%5];impl='sdpa' if arm=='dense_sdpa' else 'eager'
                model.config._attn_implementation=impl
                assert model.model.layers[0].self_attn.config._attn_implementation==impl
                torch.cuda.synchronize();start=time.perf_counter_ns();begin.record()
                lg,cache,sc=call(arm);next_token=lg.argmax();end.record();torch.cuda.synchronize();wall=(time.perf_counter_ns()-start)*1e-6
                cuda=begin.elapsed_time(end);next_token=int(next_token)
                if rep==-1:
                    tokens[arm]=next_token
                    if sc is not None:
                        bits=(sc>tau).cpu().numpy()
                        flag[arm]=dict(failed=int(bits.sum()),flags=sha256(np.packbits(bits,bitorder='little').tobytes()).hexdigest())
                    if arm.startswith('dense'):dense_logit[arm]=lg.detach().clone()
                else:
                    assert tokens[arm]==next_token
                    samples[arm].append([wall,cuda])
                assert cache.get_seq_length()==N
                del cache,lg,sc,next_token
            model.config._attn_implementation='eager'
        r=dict(id=e['id'],N=N,n=n,samples=samples,flags=flag,eager_sdpa_first_equal=tokens['dense_eager']==tokens['dense_sdpa'],
               max_dense_logit_error=float((dense_logit['dense_sdpa']-dense_logit['dense_eager']).abs().max()))
        out['rows'].append(r);out['peak_gib']=torch.cuda.max_memory_allocated()/2**30
        dest=Path('timings.json');tmp=dest.with_suffix('.part');tmp.write_text(json.dumps(out,allow_nan=False));tmp.replace(dest)
        print('timed',slot+1,e['id'][:10],N,flush=True)
        del raw,probe,aligned,dense_logit
if __name__=='__main__':main()
