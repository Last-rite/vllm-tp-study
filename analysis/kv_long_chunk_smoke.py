"""Exercise local Qwen causal masking and the exact layer index before using an H100."""
import sys
from pathlib import Path
import torch
from transformers.models.qwen3.modeling_qwen3 import Qwen3Config,Qwen3Model
from analysis.kv_overnight_screen import OUT,atomic_json
sys.path.insert(0,str(Path('../kv-sparse-timing-work').resolve()))
sys.path.insert(0,str(Path('harness').resolve()))
from kv_long_context_labels import score
from kv_packed_prefill import FIRST_UPPER,prepare_reference
import kv_executor as ref


@torch.inference_mode()
def run():
    torch.set_num_threads(1);torch.manual_seed(9025);prepare_reference()
    cfg=Qwen3Config(vocab_size=128,hidden_size=64,intermediate_size=128,num_hidden_layers=FIRST_UPPER,
          num_attention_heads=4,num_key_value_heads=2,head_dim=16,max_position_embeddings=256)
    cfg._attn_implementation='eager'
    net=Qwen3Model(cfg).eval()
    assert FIRST_UPPER==5
    n=56;source=torch.randint(0,128,(138,)).tolist();target=torch.randint(0,128,(166,)).tolist()
    target[75:75+n]=source[45:45+n]
    a=dict(tokens=source,start=45);z=dict(tokens=target,start=75)
    c=dict(views={'A':a,'B':a,'Z':z},length=n)
    def dense(v):
        ref.H.capture_layer=FIRST_UPPER-1;ref.H.anchors=list(range(len(v['tokens'])-32,len(v['tokens'])))
        net(input_ids=torch.tensor([v['tokens']]),use_cache=True)
        r=ref.H.captured;ref.H.captured={};span=slice(v['start'],v['start']+n)
        return r['v'][:,span],r['att'][:,span]
    results={}
    for name,sp,tp in (('before_anchors',45,75),('crosses_final_anchors',79,106),('ends_at_last_anchor',82,110)):
        a['start']=sp;z['start']=tp
        a0,_=dense(a);z0,t0=dense(z);h=t0.shape[0];kv=z0.shape[0]
        refscore=(t0.reshape(kv,h//kv,n).sum(1)*(z0-a0).abs().sum(-1)).sum(0)/h
        errs={str(k):float(abs(torch.from_numpy(score(net,c,k))-refscore).max()) for k in (11,32,64)}
        assert max(errs.values())<1e-6
        results[name]=errs
    return dict(rows_per_case=n,layers=FIRST_UPPER,precision='float32',max_score_differences=results)


if __name__=='__main__':
    result=run();print(result);atomic_json(OUT/'long-chunk-cpu-smoke.json',result)
