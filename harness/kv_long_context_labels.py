"""Bounded-query eager Qwen verifier for target/source views longer than the dense score runner permits."""
import gzip
import json
import os
from pathlib import Path
import numpy as np
import torch
import transformers
from safetensors import safe_open
from transformers.models.qwen3.modeling_qwen3 import Qwen3Config, Qwen3Model, Qwen3RotaryEmbedding

from kv_packed_prefill import FIRST_UPPER, prepare_reference
import kv_executor as ref


def load_model():
    prepare_reference()
    config=Qwen3Config.from_pretrained('model',local_files_only=True)
    config.layer_types=config.layer_types[:FIRST_UPPER]
    config.num_hidden_layers=FIRST_UPPER
    config._attn_implementation='eager'
    with torch.device('meta'):
        model=Qwen3Model(config)
    model.rotary_emb=Qwen3RotaryEmbedding(config)
    model.norm=torch.nn.Identity()
    with safe_open('model/model-00001-of-00005.safetensors',framework='pt',device='cpu') as src:
        weights={k:src.get_tensor('model.'+k) for k in model.state_dict()}
    assert all(t.dtype==torch.bfloat16 for t in weights.values())
    model.load_state_dict(weights,strict=True,assign=True)
    return model.eval().to('cuda')


def signature(model,view,n,chunk,anchors):
    start=view['start']
    tokens=view['tokens']
    assert 0<=start and start+n<=len(tokens)<=32768 and len(tokens)>32
    stop=len(tokens)-32 if anchors else start+n
    input_ids=torch.tensor([tokens],device=model.device)
    cache=None
    ref.H.capture_layer=None
    for i in range(0,stop,chunk):
        out=model(input_ids=input_ids[:,i:min(i+chunk,stop)],past_key_values=cache,use_cache=True)
        cache=out.past_key_values
        del out
    assert cache.get_seq_length()==stop
    span=slice(start,start+n)
    past=cache.layers[FIRST_UPPER-1].values[0,:,span,:].float().contiguous()
    if not anchors:
        return past,None
    ref.H.capture_layer=FIRST_UPPER-1
    ref.H.anchors=list(range(32))
    model(input_ids=input_ids[:,stop:],past_key_values=cache,use_cache=True)
    cap=ref.H.captured
    ref.H.captured={}
    ref.H.capture_layer=None
    fresh=cap['v'][:,span,:].contiguous()
    assert fresh.shape[1]==n and torch.equal(fresh[:,:past.shape[1],:],past)
    return fresh,cap['att'][:,span].contiguous()


def score(model,case,chunk):
    n=case['length'];v=case['views']
    assert v['A']==v['B']
    old,_=signature(model,v['A'],n,chunk,False)
    fresh,attention=signature(model,v['Z'],n,chunk,True)
    kv=fresh.shape[0];heads=attention.shape[0]
    left=attention.reshape(kv,heads//kv,n).sum(1)
    result=(left*(fresh-old).abs().sum(-1)).sum(0)/heads
    assert result.shape==(n,) and torch.isfinite(result).all()
    return result.cpu().numpy()


@torch.inference_mode()
def run():
    assert os.environ['SLURM_JOB_ID'] and 'H100' in torch.cuda.get_device_name()
    assert torch.__version__=='2.13.0+cu129' and transformers.__version__=='5.19.0'
    with gzip.open('probe.json.gz','rt') as f:
        spec=json.load(f)
    assert spec['stage']=='reveal' and len(spec['decision_sha256'])==64 and not Path('scores.npz').exists()
    model=load_model();arrays={}
    for e in spec['cases']:
        k=e['id'];assert k+'/A' not in arrays
        arrays[k+'/A']=score(model,e,512)
        if e.get('repeat'):
            arrays[k+'/alt']=score(model,e,384)
    np.savez_compressed('scores.npz',**arrays)
    print('job',os.environ['SLURM_JOB_ID'],'cases',len(spec['cases']),'vectors',len(arrays),'peak_cuda_bytes',torch.cuda.max_memory_allocated(),flush=True)


if __name__=='__main__':run()
