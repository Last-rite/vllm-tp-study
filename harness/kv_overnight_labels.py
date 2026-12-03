"""Collect actual H100 verifier vectors, with disjoint schemas for history and reveal."""
import gzip
import json
import os
from pathlib import Path

import numpy as np
import torch
import transformers
from safetensors import safe_open
from transformers.models.qwen3.modeling_qwen3 import Qwen3Config,Qwen3Model,Qwen3RotaryEmbedding

import kv_executor as ref
from kv_packed_prefill import FIRST_UPPER,prepare_reference


@torch.inference_mode()
def main():
    assert os.environ['SLURM_JOB_ID'] and 'H100' in torch.cuda.get_device_name()
    assert torch.__version__=='2.13.0+cu129' and transformers.__version__=='5.19.0'
    prepare_reference()
    cfg=Qwen3Config.from_pretrained('model',local_files_only=True)
    cfg.layer_types=cfg.layer_types[:FIRST_UPPER];cfg.num_hidden_layers=FIRST_UPPER;cfg._attn_implementation='eager'
    with torch.device('meta'):model=Qwen3Model(cfg)
    model.rotary_emb=Qwen3RotaryEmbedding(cfg);model.norm=torch.nn.Identity()
    with safe_open('model/model-00001-of-00005.safetensors',framework='pt',device='cpu') as src:
        data={key:src.get_tensor('model.'+key) for key in model.state_dict()}
    assert all(v.dtype==torch.bfloat16 for v in data.values())
    model.load_state_dict(data,strict=True,assign=True);model.eval().to('cuda')
    with gzip.open('probe.json.gz','rt') as f:spec=json.load(f)
    stage=spec['stage'];assert stage in ('history','reveal')
    layout=spec.get('layout','swe');assert layout in ('swe','rag','row-history','question','whole-component')
    assert (stage=='reveal')==(len(spec.get('decision_sha256',''))==64)
    assert not Path('scores.npz').exists()
    stored={}
    first_value=None
    first_article=None
    for e in spec['cases']:
        views=e['views'];n=e['length'];cache={}
        assert set(views)==({'A','B','A2','B2'} if stage=='history' else {'A','B','Z'})
        def forward(view):
            key=(view['start'],tuple(view['tokens']))
            if key not in cache:
                length=len(key[1])
                if layout=='swe':
                    assert length==1024 and view['start']+n==992
                else:
                    last=length if layout=='whole-component' else length-32
                    assert 32<length<=6144 and 0<=view['start'] and view['start']+n<=last
                ref.H.capture_layer=FIRST_UPPER-1;ref.H.anchors=list(range(length-32,length))
                model(input_ids=torch.tensor([view['tokens']],device='cuda'),use_cache=True)
                cap=ref.H.captured;ref.H.captured={}
                sl=slice(view['start'],view['start']+n)
                cache[key]=(cap['v'][:,sl].contiguous(),cap['att'][:,sl].contiguous())
            return cache[key]
        for w in 'AB':
            view=views[w+'2'] if stage=='history' else views['Z']
            if view is None:continue
            donor,_=forward(views[w]);fresh,att=forward(view)
            if layout=='question' and stage=='reveal' and w=='A':
                article,variant=e['id'].rsplit('/',1)
                if variant=='A':
                    assert article!=first_article
                    first_value=fresh.clone()
                    first_article=article
                assert first_article==article
                difference=(first_value-fresh).abs().max().item()
                assert difference==0., (article,variant,difference)
                stored[e['id']+'/v_drift']=np.array(difference)
            heads,kv=att.shape[0],fresh.shape[0]
            grouped=att.reshape(kv,heads//kv,-1).sum(1)
            vec=(grouped*(fresh-donor).abs().sum(-1)).sum(0)/heads
            assert vec.shape==(n,) and torch.isfinite(vec).all()
            k=e['id']+'/'+w
            if layout in ('row-history','question') and stage=='history':
                delta=fresh-donor
                vec=torch.stack([vec,delta.square().mean((0,2)),delta.abs().mean((0,2))],dim=1)
            assert k not in stored;stored[k]=vec.cpu().numpy()
    np.savez_compressed('scores.npz',**stored)
    print('job',os.environ['SLURM_JOB_ID'],stage,'cases',len(spec['cases']),'vectors',len(stored),flush=True)


if __name__=='__main__':main()
