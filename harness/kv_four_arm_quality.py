"""Greedy tool-action fidelity for one frozen snapshot. Generated commands are never executed."""
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
import re

def tool_action(text):
    """Accept the recorded tool_calls payload or Qwen's XML-wrapped JSON tool syntax."""
    for m in re.finditer(r'\{\s*"tool_calls"\s*:|<tool_call>\s*',text):
        start = m.end() if text.startswith("<",m.start()) else m.start()
        try:
            obj, _ = json.JSONDecoder().raw_decode(text[start:])
            calls = obj.get("tool_calls", [obj])
            if not isinstance(calls,list) or not calls:
                continue
            found = []
            for item in calls:
                f = item.get("function", item)
                args = f["arguments"]
                if isinstance(args,str):
                    args = json.loads(args)
                if not isinstance(f["name"],str) or not f["name"] or not isinstance(args,dict):
                    raise ValueError("malformed call")
                found.append([f["name"],args])
            return found
        except (ValueError,TypeError,KeyError,AttributeError):
            pass
    return None

def identity(obj):
    return sha256(json.dumps(obj,sort_keys=True,separators=(",",":")).encode()).hexdigest()


def run():
    import torch
    from kv_executor import load_hf, rerotate
    from kv_cumulative_prefix import forward, donor_state, fork_cache
    from kv_full_prefix_precision import packed_attention
    from kv_packed_prefill import packed_prefill
    from torch.nn.attention import sdpa_kernel, SDPBackend
    with gzip.open("inputs.json.gz","rt") as f:
        packet=json.load(f)
    model,tok=load_hf("model","cuda","bfloat16")
    stop={tok.eos_token_id,tok.convert_tokens_to_ids("<|im_end|>")}
    rows=[]
    with torch.inference_mode():
        for entry in packet["cases"]:
            ids=entry["tokens"]
            hot=entry["rank"]
            for w in (0,1):
                p=entry["prefixes"][w]
                _,prefix=forward(model,ids[:p])
                for mode in (["prefix","verify"] if w==hot else ["prefix"]):
                    if mode=="prefix":
                        logits,cache=forward(model,ids[p:],prefix)
                    else:
                        n,lo=entry["length"],entry["start"]
                        donor,probe=donor_state(model,entry["origin"],n)
                        delta=torch.full((n,),lo-entry["origin"]["start"],device=model.device,dtype=torch.long)
                        adjusted={i:(rerotate(model,k,delta),v) for i,(k,v) in donor.items()}
                        case=dict(tokens=ids,matched=list(range(lo,lo+n)),anchors=list(range(len(ids)-32,len(ids))))
                        with packed_attention(model):
                            logits,cache,_,_,_=packed_prefill(model,case,(adjusted,probe),packet["tau"],
                                                            prefix_cache=fork_cache(prefix))
                        del donor,adjusted,probe
                    emitted=[]
                    action=None
                    reason="cap"
                    with sdpa_kernel(SDPBackend.MATH):
                        for j in range(256):
                            new=int(logits.argmax())
                            emitted.append(new)
                            if new in stop:
                                reason="eos"
                                break
                            text=tok.decode(emitted,skip_special_tokens=False,clean_up_tokenization_spaces=False)
                            action=tool_action(text)
                            if action is not None:
                                reason="action"
                                break
                            if j<255:
                                logits,cache=forward(model,[new],cache)
                    row=dict(issue=entry["id"],worker=w,mode=mode,stop=reason,tokens=len(emitted),
                             ids=emitted,action=action,action_hash=identity(action) if action else None)
                    rows.append(row)
                    print(row["issue"],w,mode,reason,len(emitted),flush=True)
                    del logits,cache
                del prefix
    Path("quality.json").write_text(json.dumps(dict(job=os.environ["SLURM_JOB_ID"],design=packet["design"],
        gpu=torch.cuda.get_device_name(),rows=rows),allow_nan=False))

if __name__=="__main__":
    run()
