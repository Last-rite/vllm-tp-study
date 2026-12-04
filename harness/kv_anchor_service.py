"""Measure the fast receiver on fixed real origins and independent target inputs."""
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
from transformers import DynamicCache

import kv_executor as ref
from kv_anchor_attention import anchor_attention
from kv_packed_prefill import FIRST_UPPER, packed_prefill, prepare_reference
from kv_sdpa_upper import sdpa_upper


@torch.inference_mode()
def main():
    with gzip.open('probe.json.gz', 'rt') as f:
        d = json.load(f)
    prepare_reference()
    model, _ = ref.load_hf('model', 'cuda', 'bfloat16')
    helper = ref.Reference(model, FIRST_UPPER)
    job = os.environ['SLURM_JOB_ID']
    assert 'H100' in torch.cuda.get_device_name()
    arms = ['dense','upper','anchor','anchor_fresh']
    result = dict(job=job, design=d['design'], device=torch.cuda.get_device_name(), rows=[])
    for i,e in enumerate(d['cases']):
        origin, target, n = e['origin'], e['target'], e['length']
        a, b = origin['start'], target['start']
        ids = target['tokens']
        N = len(ids)
        assert origin['tokens'][a:a+n] == ids[b:b+n]
        matched = list(range(a,a+n))
        raw, vp = helper.donor_kv(dict(matched=matched, donors={'D':dict(tokens=origin['tokens'],map={p:p for p in matched})}), 'D')
        case = dict(tokens=ids, matched=list(range(b,b+n)), anchors=list(range(N-32,N)))
        def execute(arm):
            if arm == 'dense':
                model.config._attn_implementation = 'sdpa'
                try:
                    c = DynamicCache(config=model.config)
                    h = model.model(input_ids=torch.tensor([ids],device=model.device),past_key_values=c,use_cache=True).last_hidden_state
                    return model.lm_head(h[:,-1:])[0,0].float(), c, None
                finally:
                    model.config._attn_implementation = 'eager'
            delta = torch.full((n,), b-a, dtype=torch.long, device=model.device)
            adjusted = {k:(ref.rerotate(model,x,delta),v) for k,(x,v) in raw.items()}
            with (sdpa_upper(model) if arm == 'upper' else anchor_attention(model)):
                v,c,_,_,g = packed_prefill(model,case,(adjusted,vp),d['tau'],
                                            forced=range(N) if arm=='anchor_fresh' else None)
            return v,c,g
        timings = {s:[] for s in arms}
        logits, scores = {}, {}
        for k in range(-1,8):
            order = [(j+k+i)%4 for j in (range(4) if (k//4)%2==0 else reversed(range(4)))]
            for j in order:
                arm = arms[j]
                torch.cuda.synchronize()
                t = time.perf_counter_ns()
                v,c,g = execute(arm)
                tok = v.argmax()
                torch.cuda.synchronize()
                dt = (time.perf_counter_ns()-t)*1e-6
                assert c.get_seq_length() == N
                if k < 0:
                    logits[arm] = v.clone()
                    if g is not None:
                        scores[arm] = g.cpu().numpy()
                else:
                    assert int(tok) == int(logits[arm].argmax())
                    timings[arm].append(dt)
                del c,v,g,tok
        flags = {s:v>d['tau'] for s,v in scores.items()}
        ref_log = logits['dense'].double().log_softmax(-1)
        quality = {}
        for s,v in logits.items():
            x = v.double().log_softmax(-1)
            quality[s] = dict(same_top=int(v.argmax())==int(logits['dense'].argmax()),
                              kl=float((ref_log.exp()*(ref_log-x)).sum()), max_abs=float((v-logits['dense']).abs().max()))
        result['rows'].append(dict(id=e['id'], timing=timings, n=n, N=N, quality=quality,
            hash={s:sha256(np.packbits(v,bitorder='little').tobytes()).hexdigest() for s,v in flags.items()},
            failed={s:int(v.sum()) for s,v in flags.items()}, flip=int(np.count_nonzero(flags['upper']!=flags['anchor'])),
            max_score_drift=float(np.abs(scores['upper']-scores['anchor']).max()),
            mean_score_drift=float(np.abs(scores['upper']-scores['anchor']).mean())))
        out=Path('anchor.json')
        temp=out.with_suffix('.part')
        temp.write_text(json.dumps(result,allow_nan=False))
        temp.replace(out)
        print(i+1,e['id'][:12],result['rows'][-1]['flip'],flush=True)
        del raw,vp,logits
if __name__=='__main__':
    main()
