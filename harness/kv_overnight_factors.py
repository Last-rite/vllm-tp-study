"""H100 measurement of historical/current score factors and a downstream length control."""
import gzip,json,os
from pathlib import Path

import numpy as np
from safetensors import safe_open
import torch
import transformers
from transformers.models.qwen3.modeling_qwen3 import Qwen3Config,Qwen3Model,Qwen3RotaryEmbedding
import kv_executor as ref
from kv_packed_prefill import FIRST_UPPER,prepare_reference


def weighted(drift,att):
    heads,n=att.shape;kv=drift.shape[0]
    return (att.reshape(kv,heads//kv,n).sum(1)*drift).sum(0)/heads


def prompts(e):
    views=e['views'];prefix=min(384,*(views[w]['start'] for w in ('A','B','Z')))
    n=e['length'];target=views['Z'];anchors=target['tokens'][-32:]
    bank=target['tokens'][target['start']+n:-32] or target['tokens'][:target['start']]
    assert bank
    # Use one stressor sequence across all donors and modes.
    needed=1024-prefix-n-32
    filler=(bank*((needed+4096)//len(bank)+1))
    base=filler[:needed];extra=filler[needed:needed+4096]
    out={}
    for w in ('A','B','Z'):
        v=views[w];pre=v['tokens'][v['start']-prefix:v['start']]
        piece=v['tokens'][v['start']:v['start']+n]
        short=pre+piece+base+anchors
        out[w]=[(short,prefix,992),(pre+piece+base+extra+anchors,prefix,5088),(short+extra,prefix,992)]
        assert [len(t) for t,_,_ in out[w]]==[1024,5120,5120]
    return out


@torch.inference_mode()
def run():
    assert os.environ['SLURM_JOB_ID'] and 'H100' in torch.cuda.get_device_name()
    assert torch.__version__=='2.13.0+cu129' and transformers.__version__=='5.19.0'
    prepare_reference()
    cfg=Qwen3Config.from_pretrained('model',local_files_only=True)
    cfg.layer_types=cfg.layer_types[:FIRST_UPPER];cfg.num_hidden_layers=FIRST_UPPER;cfg._attn_implementation='eager'
    with torch.device('meta'):model=Qwen3Model(cfg)
    model.rotary_emb=Qwen3RotaryEmbedding(cfg);model.norm=torch.nn.Identity()
    with safe_open('model/model-00001-of-00005.safetensors',framework='pt',device='cpu') as src:
        state={k:src.get_tensor('model.'+k) for k in model.state_dict()}
    model.load_state_dict(state,strict=True,assign=True);model.eval().to('cuda')
    def sig(tokens,start,anc,n):
        assert 0<=start and start+n<=anc and anc+32<=len(tokens)
        ref.H.capture_layer=FIRST_UPPER-1;ref.H.anchors=list(range(anc,anc+32))
        model(input_ids=torch.tensor([tokens],device='cuda'),use_cache=True)
        cap=ref.H.captured;ref.H.captured={};sl=slice(start,start+n)
        return cap['v'][:,sl].contiguous(),cap['att'][:,sl].contiguous()
    with gzip.open('probe.json.gz','rt') as f:spec=json.load(f)
    assert not Path('scores.npz').exists() and len(spec['cases'])==16
    arrays={}
    for i,e in enumerate(spec['cases']):
        n=e['length'];views=e['views'];k=e['id']
        observed={w:sig(v['tokens'],v['start'],len(v['tokens'])-32,n) for w,v in views.items()}
        current,at=observed['Z']
        for w in 'AB':
            origin,_=observed[w];old,ap=observed[w+'2']
            ds={'p':(old-origin).abs().sum(-1),'t':(current-origin).abs().sum(-1)}
            for v in ('p','t'):
                for a,att in [('p',ap),('t',at)]:
                    arr=weighted(ds[v],att)
                    assert arr.shape==(n,) and torch.isfinite(arr).all()
                    arrays[k+'/'+w+'/'+v+a]=arr.cpu().numpy()
        if i<8:
            catalog=prompts(e)
            signatures={w:[sig(*v,n) for v in presets] for w,presets in catalog.items()}
            for w,values in signatures.items():
                refv,_=values[0]
                arrays[k+'/'+w+'/v_delta']=np.asarray([float((v-refv).abs().max()) for v,_ in values])
            arrays[k+'/attention_mass']=np.asarray([float(att.sum(1).mean()) for _,att in signatures['Z']])
            for w in 'AB':
                for mode,((src,_),(target,att)) in enumerate(zip(signatures[w],signatures['Z'])):
                    arrays[k+'/'+w+'/mode'+str(mode)]=weighted((target-src).abs().sum(-1),att).cpu().numpy()
        print('family',i+1,flush=True)
    np.savez_compressed('scores.npz',**arrays)


if __name__=='__main__':run()
