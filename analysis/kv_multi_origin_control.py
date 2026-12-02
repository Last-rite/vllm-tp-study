"""Real CPU packed-vs-dense forward control for two separately sourced spans."""
from pathlib import Path
import sys

import torch
from transformers import Qwen3Config,Qwen3ForCausalLM

from analysis.kv_cache_residency import digest
from analysis.kv_overnight_screen import OUT,atomic_json
from harness.kv_multi_origin import layout,materialize


def fixture(common):
    rng=torch.Generator().manual_seed(704971)
    def sequence(n):return torch.randint(10,400,(n,),generator=rng).tolist()
    target=sequence(100)
    rows=[]
    for i,(p,n) in enumerate(((13,12),(47,16))):
        rows.append(dict(id=str(i),length=n,views={'Z':dict(tokens=target,start=p)}))
    for w,offsets in [('A',(26,6)),('B',(4,57))]:
        source=sequence(118) if common else None
        for r,o in zip(rows,offsets,strict=True):
            ids=source if common else sequence(117 if r['id']=='0' else 123)
            start=r['views']['Z']['start'];n=r['length']
            ids[o:o+n]=target[start:start+n]
            r['views'][w]=dict(tokens=ids,start=o)
    return rows[::-1]


def independent(model,source,spans,worker,case):
    # Construct the reference in target-row order, directly from dense source caches.
    row_map={}
    caches=[]
    for s in spans:
        z=s['views']['Z'];src=s['views'][worker]
        _,cache,_=source.prefill(model,src['tokens'])
        caches.append(cache)
        for i in range(s['length']):row_map[z['start']+i]=(len(caches)-1,src['start']+i)
    assert sorted(row_map)==case['matched']
    kv={}
    pieces=[]
    for target in case['matched']:
        c,idx=row_map[target];_,v=source.layer_kv(caches[c],4);pieces.append(v[0,:,idx:idx+1,:].float())
    for layer in range(5,model.config.num_hidden_layers):
        keys=[];values=[]
        for target in case['matched']:
            c,idx=row_map[target];k,v=source.layer_kv(caches[c],layer)
            keys.append(source.rerotate(model,k[0,:,idx:idx+1,:],torch.tensor([target-idx])))
            values.append(v[0,:,idx:idx+1,:])
        kv[layer]=(torch.cat(keys,dim=1),torch.cat(values,dim=1))
    return kv,torch.cat(pieces,dim=1)


@torch.inference_mode()
def run():
    sys.path.insert(0,str(Path('../kv-sparse-timing-work').resolve()))
    sys.path.insert(0,str(Path('harness').resolve()))
    import kv_executor as ref
    from kv_packed_prefill import prepare_reference,packed_prefill
    from kv_paired_run import greedy
    prepare_reference();torch.set_num_threads(1);rows=[]
    for layers in (7,36):
        torch.manual_seed(889001+layers)
        config=Qwen3Config(vocab_size=512,hidden_size=64,intermediate_size=96,num_hidden_layers=layers,
            num_attention_heads=4,num_key_value_heads=2,head_dim=16,max_position_embeddings=512,attention_dropout=0.)
        config._attn_implementation='eager'
        model=Qwen3ForCausalLM(config).float().eval();reference=ref.Reference(model,5)
        for common in (False,True):
            spans=fixture(common)
            for worker in 'AB':
                case,packed=materialize(spans,worker,reference)
                mapping=[x for x in case['matched']];n=len(case['tokens'])
                independent_kv,probe=independent(model,ref,spans,worker,case)
                kv_error=max(float((a-b).abs().max()) for layer in independent_kv for a,b in zip(independent_kv[layer],packed[0][layer]))
                assert kv_error<1e-6 and torch.equal(probe,packed[1])
                ids=case['matched'];parts=[]
                for s in sorted(spans,key=lambda x:x['views']['Z']['start']):
                    z=s['views']['Z'];matched=list(range(z['start'],z['start']+s['length']));sub={**case,'matched':matched}
                    ix=[ids.index(v) for v in matched]
                    single,_,_=reference.gate(sub,probe[:,ix]);parts.extend(single)
                expected_scores=torch.tensor(parts);tau=float(expected_scores.median())
                natural=[i for i in range(n) if i not in ids or float(expected_scores[ids.index(i)])>tau]
                assert n-len(ids)<len(natural)<n
                masks={'fresh':list(range(n)),'only_first':sorted(set(range(n))-set(ids[:12])),
                       'alternating':sorted(set(range(n))-set(ids[::2])),'natural':None}
                for label,forced in masks.items():
                    expected=natural if forced is None else forced
                    logits,cache,alive,shape,scores=packed_prefill(model,case,packed,tau,forced=forced,inspect=True)
                    dense=reference.run(case,expected,independent_kv,record_keys=True)
                    assert alive.tolist()==expected
                    err=float((logits-dense['logits']).abs().max())
                    assert err<=1e-4 and dense['causal_ok'] and all(x['future_max']==0 for x in shape['key_checks'].values())
                    assert all(shape[f'{i}/{k}']==(n if i<5 else len(expected)) for i in range(layers) for k in ('q','mlp'))
                    score_err=None
                    if scores is not None:
                        score_err=float((scores-expected_scores).abs().max())
                        assert torch.equal(scores>tau,expected_scores>tau) and score_err<1e-6
                    a=greedy(model,logits,cache,set(),3);b=greedy(model,dense['logits'],dense['cache'],set(),3)
                    assert len(a)==3 and a==b
                    rows.append(dict(layers=layers,common_origin=common,worker=worker,mask=label,active=len(expected),
                                     validated_shapes=2*layers,kv_error=kv_error,logit_error=err,gate_error=score_err,
                                     equal_decode_tokens=len(a)))
    return dict(protocol=digest(OUT/'multi-origin-control-protocol.md'),runners={p:digest(Path(p)) for p in
               ('harness/kv_multi_origin.py','harness/kv_packed_prefill.py','../kv-sparse-timing-work/kv_executor.py')},
                torch=torch.__version__,rows=rows,cases=len(rows),max_logit_error=max(r['logit_error'] for r in rows))


if __name__=='__main__':
    d=run();atomic_json(OUT/'multi-origin-control-results.json',d);print(d['cases'],d['max_logit_error'])
