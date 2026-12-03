"""Price both donor directions for each naturally recurring tool; excludes all scheduler decisions."""
import gzip,json,os,time
import numpy as np
import torch
from kv_long_context_labels import load_model
from kv_path_census import forward


@torch.inference_mode()
def main():
    assert 'H100' in torch.cuda.get_device_name() and os.environ['SLURM_JOB_ID']
    from transformers import __version__
    assert __version__=='5.19.0' and torch.__version__=='2.13.0+cu129'
    with gzip.open('population.json.gz','rt') as f:spec=json.load(f)
    assert len(spec['design'])==64
    model=load_model();tau=spec['tau'];out={};begin=time.monotonic();counts={}
    for chunk in spec['chunks']:
        num=0;forwards=0
        for u,ids in chunk['units'].items():
            values=[];attention=[];focal=None
            for h in ids:
                q=chunk['views'][h];start=q['start'];n=len(q['tokens'])-32-start
                assert n>=224 and n<=2016
                t=q['tokens'][start:start+n]
                if focal is None:focal=t
                else:assert focal==t
                v,a=forward(model,np.asarray(q['tokens']),True);kv=v.shape[0];heads=a.shape[0]
                values.append(v[:,start:start+n].clone(memory_format=torch.contiguous_format))
                attention.append(a[:,start:start+n].reshape(kv,heads//kv,n).sum(1).contiguous())
                del v,a;forwards+=1
            if len(ids)<2:raise ValueError('redundant source group')
            outmask=np.zeros((len(ids),len(ids),(n+7)//8),np.uint8)
            for j in range(len(ids)):
                v=values[j].float()
                for i in range(0,len(ids),8):
                    old=torch.stack(values[i:i+8]).float()
                    score=((old-v).abs().sum(-1)*attention[j]).sum(1)/heads
                    assert torch.isfinite(score).all()
                    outmask[j,i:i+len(old)]=np.packbits((score<=tau).cpu().numpy(),axis=1,bitorder='little')
                assert np.unpackbits(outmask[j,j],bitorder='little',count=n).all()
            out[chunk['segment']+'/'+u]=outmask;num+=len(ids)*(len(ids)-1)
        counts[chunk['segment']]=dict(ordered_distinct_pairs=num,forwarded_prompts=forwards)
    np.savez_compressed('scores.npz',**out)
    result=dict(job=os.environ['SLURM_JOB_ID'],selection=spec['design'],device=torch.cuda.get_device_name(),
                peak_cuda_bytes=torch.cuda.max_memory_allocated(),elapsed_s=time.monotonic()-begin,segments=counts)
    with open('metrics.json','w') as f:json.dump(result,f)
    print(result,flush=True)


if __name__=='__main__':main()
