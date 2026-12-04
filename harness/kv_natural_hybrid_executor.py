"""Matched H100 comparisons of sparse queries with eager versus SDPA upper attention."""
import gzip,json,os,sys,time
from hashlib import sha256
from pathlib import Path
import numpy as np
import torch
from transformers import DynamicCache
import kv_executor as ref
from kv_packed_prefill import FIRST_UPPER,packed_prefill,prepare_reference
from kv_sdpa_upper import sdpa_upper


@torch.inference_mode()
def main():
    with gzip.open('probe.json.gz','rt') as f:d=json.load(f)
    assert 'H100' in torch.cuda.get_device_name() and os.environ['SLURM_JOB_ID']
    prepare_reference();model,_=ref.load_hf('model','cuda','bfloat16');helper=ref.Reference(model,FIRST_UPPER)
    tracing='--trace' in sys.argv
    arms=['dense_sdpa','eager_selective','sdpa_selective','sdpa_maximum','sdpa_fresh']
    result=dict(design=d['design'],job=os.environ['SLURM_JOB_ID'],arms=arms,device=torch.cuda.get_device_name(),rows=[])
    start=torch.cuda.Event(enable_timing=True);stop=torch.cuda.Event(enable_timing=True);start.record();stop.record();torch.cuda.synchronize()
    if tracing:
        assert len(d['cases'])==1
        for number,layer in enumerate(model.model.layers):
            def push(_mod,_arg,n=number):torch.cuda.nvtx.range_push('kv_layer/'+str(n))
            def pop(_mod,_arg,_out):torch.cuda.nvtx.range_pop()
            layer.register_forward_pre_hook(push);layer.register_forward_hook(pop)
    for i,e in enumerate(d['cases']):
        z=e['target'];o=e['origin'];a=o['start'];b=z['start'];n=e['length'];N=len(z['tokens']);io=list(range(a,a+n))
        assert o['tokens'][a:a+n]==z['tokens'][b:b+n]
        raw,probe=helper.donor_kv(dict(matched=io,donors={'D':dict(tokens=o['tokens'],map={x:x for x in io})}),'D')
        case=dict(tokens=z['tokens'],anchors=list(range(N-32,N)),matched=list(range(b,b+n)))
        select_all=list(range(b))+list(range(b+n,N))
        def evaluate(arm):
            if arm=='dense_sdpa':
                model.config._attn_implementation='sdpa'
                try:
                    c=DynamicCache(config=model.config)
                    h=model.model(input_ids=torch.tensor([z['tokens']],device=model.device),past_key_values=c,use_cache=True).last_hidden_state
                    return model.lm_head(h[:,-1:])[0,0].float(),c,None
                finally:model.config._attn_implementation='eager'
            if tracing:torch.cuda.nvtx.range_push('kv_phase/rotary')
            shift=torch.full((n,),b-a,dtype=torch.long,device=model.device)
            adjusted={layer:(ref.rerotate(model,k,shift),v) for layer,(k,v) in raw.items()}
            if tracing:torch.cuda.nvtx.range_pop()
            forced=range(N) if arm=='sdpa_fresh' else select_all if arm=='sdpa_maximum' else None
            if arm=='eager_selective':
                v,c,_,_,g=packed_prefill(model,case,(adjusted,probe),d['tau'])
            else:
                with sdpa_upper(model):v,c,_,_,g=packed_prefill(model,case,(adjusted,probe),d['tau'],forced=forced)
            return v,c,g
        times={k:[] for k in arms};flags={};scores={};tokens={}
        for rep in range(-1,2 if tracing else 10):
            if tracing and rep==0:torch.cuda.profiler.start()
            base=(rep%5+i)%5;arr=range(5) if (rep//5)%2==0 else reversed(range(5))
            for j in arr:
                arm=arms[(j+base)%5]
                if tracing:torch.cuda.nvtx.range_push('kv_arm/'+arm+'/'+str(rep))
                torch.cuda.synchronize();t=time.perf_counter_ns();start.record();v,c,g=evaluate(arm);token=v.argmax()
                stop.record();torch.cuda.synchronize();wall=(time.perf_counter_ns()-t)*1e-6;device=start.elapsed_time(stop)
                if tracing:torch.cuda.nvtx.range_pop()
                assert c.get_seq_length()==N
                if rep==-1:
                    scores[arm]=v.detach().clone();tokens[arm]=int(token)
                    if g is not None:
                        flag=(g>d['tau']).cpu().numpy();flags[arm]=sha256(np.packbits(flag,bitorder='little').tobytes()).hexdigest()
                else:
                    assert tokens[arm]==int(token);times[arm].append([wall,device])
                del c,v,g,token
        if tracing:torch.cuda.profiler.stop()
        assert flags['eager_selective']==flags['sdpa_selective']
        def numerics(a,b):
            x=scores[a].log_softmax(-1);y=scores[b].log_softmax(-1)
            return dict(same_top=tokens[a]==tokens[b],kl=float((x.exp()*(x-y)).sum()),max_logit_error=float((scores[a]-scores[b]).abs().max()))
        result['rows'].append(dict(id=e['id'],samples=times,flags=flags,
            selective=numerics('eager_selective','sdpa_selective'),fresh=numerics('dense_sdpa','sdpa_fresh'),vs_dense=numerics('dense_sdpa','sdpa_selective')))
        result['peak_gib']=torch.cuda.max_memory_allocated()/2**30;dest=Path('hybrid.json');tmp=dest.with_suffix('.part')
        tmp.write_text(json.dumps(result,allow_nan=False));tmp.replace(dest);print('checked',i+1,e['id'][:12],flush=True)
        del raw,probe,scores
if __name__=='__main__':main()
