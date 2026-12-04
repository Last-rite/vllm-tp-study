"""Qwen3-8B five-block verifier for the chronological pilot. Requires torch and safetensors."""
import argparse
import gzip
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open

SHARD="model-00001-of-00005.safetensors"


def saved(path, data):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data,allow_nan=False,sort_keys=True))
    tmp.replace(path)


def norm(x,w):
    fp=x.float()
    return (fp*torch.rsqrt(fp.square().mean(-1,keepdim=True)+1e-6)).to(x.dtype)*w


class Probe:
    def __init__(self,path,device):
        self.device=device
        self.w={}
        with safe_open(path,framework="pt",device="cpu") as f:
            for key in f.keys():
                if key=="model.embed_tokens.weight" or (key.startswith("model.layers.") and int(key.split(".")[2])<=4):
                    self.w[key]=f.get_tensor(key).to(device)
        self.inv=1/(1000000**(torch.arange(0,128,2,device=device,dtype=torch.float32)/128))

    @torch.inference_mode()
    def signature(self,p,length):
        ids=torch.tensor(p["tokens"],device=self.device)
        h=F.embedding(ids,self.w["model.embed_tokens.weight"])
        phase=torch.arange(len(ids),device=self.device,dtype=torch.float32)[:,None]*self.inv
        phase=torch.cat((phase,phase),dim=-1)
        cos,sin=phase.cos().to(h.dtype),phase.sin().to(h.dtype)
        def rotate(t):
            a,b=t.chunk(2,dim=-1)
            return t*cos+torch.cat((-b,a),dim=-1)*sin
        for i in range(5):
            prefix=f"model.layers.{i}."
            def w(name):
                return self.w[prefix+name+".weight"]
            x=norm(h,w("input_layernorm"))
            def project(name,heads):
                return F.linear(x,w("self_attn."+name+"_proj")).view(len(ids),heads,128).transpose(0,1)
            v=project("v",8)
            sl=slice(p["start"],p["start"]+length)
            if i==4 and not p["question"]:
                return v[:,sl].float(),None
            q=rotate(norm(project("q",32),w("self_attn.q_norm")))
            k=rotate(norm(project("k",8),w("self_attn.k_norm")))
            if i==4:
                anc=torch.tensor(p["question"][-32:],device=self.device)
                logits=(q[:,anc].float() @ k.repeat_interleave(4,dim=0).float().transpose(1,2))*(128**-0.5)
                mask=torch.arange(len(ids),device=self.device)[None,:]>anc[:,None]
                att=logits.masked_fill(mask[None],float("-inf")).softmax(-1).mean(1)
                return v[:,sl].float(),att[:,sl].contiguous()
            out=F.scaled_dot_product_attention(q[None],k[None],v[None],is_causal=True,enable_gqa=True)
            h=h+F.linear(out[0].transpose(0,1).reshape(len(ids),-1),w("self_attn.o_proj"))
            x=norm(h,w("post_attention_layernorm"))
            h=h+F.linear(F.silu(F.linear(x,w("mlp.gate_proj")))*F.linear(x,w("mlp.up_proj")),w("mlp.down_proj"))


def scores(sig,donor):
    values,att=sig
    grouped=att.reshape(8,4,-1).sum(1)
    return ((values-donor).abs().sum(-1)*grouped).sum(0).div(32).cpu().numpy()


def meta_features(target,source):
    def prefix(p):
        return p["tokens"][max(0,p["start"]-512):p["start"]]
    a,b=prefix(target),prefix(source)
    suffix=0
    for x,y in zip(reversed(a),reversed(b)):
        if x!=y:
            break
        suffix+=1
    union=set(a)|set(b)
    return np.array([abs(target["start"]-source["start"]), len(set(a)&set(b))/len(union) if union else 1.,suffix/512])


def decide(views,fit,fractions):
    x=np.concatenate([meta_features(views["Z"],views[a])-meta_features(views["Z"],views[b])
                      for a,b in (("A","B"),("A2","B2"))])
    gap=float(x @ fit["metadata"])
    metadata=int(gap>0)
    close=abs(gap)<=fit["cut"]
    first=fractions["A1"]-fractions["B1"]
    last=fractions["A2"]-fractions["B2"]
    agree=bool(first*last>0)
    def choose(diff):
        return int(np.r_[x,diff] @ fit["failed"]>0) if close else metadata
    latest=choose(last)
    mean=choose((first+last)/2)
    return dict(close=close,agreement=agree,metadata=metadata,latest=latest,
                averaged=mean,reliable=mean if agree else metadata,fractions=fractions)


def run(root, probe_class=Probe):
    assert os.environ.get("SLURM_JOB_ID") and torch.cuda.is_available()
    gpu=torch.cuda.get_device_name()
    assert "H100" in gpu
    cfg=json.loads((root/"pilot-config.json").read_text())
    path=root/"pilot-inputs.json.gz"
    assert hashlib.sha256(path.read_bytes()).hexdigest()==cfg["inputs"]
    with gzip.open(path,"rt") as f:
        dataset=json.load(f)
    archives=root/"out"
    archives.mkdir(exist_ok=False)
    probe=probe_class(str(root/SHARD),"cuda")
    fit=cfg["fit"]
    def donors(e):
        return {w:probe.signature(e["views"][w],e["length"])[0] for w in ("A","B")}
    checks=[]
    for i,e in enumerate(dataset["controls"]):
        d=donors(e)
        for j,(v,w) in enumerate((("A2","A"),("B2","B"),("Z","A"),("Z","B"))):
            s=scores(probe.signature(e["views"][v],e["length"]),d[w])
            assert np.isfinite(s).all()
            actual=s>fit["tau"]
            expected=np.array(cfg["expected"][4*i+j],dtype=bool)
            assert actual.shape==expected.shape
            checks.append(dict(length=len(s),changed=int((actual!=expected).sum()),
                               count_error=abs(int(actual.sum())-int(expected.sum()))))
    agreement=1-sum(c["changed"] for c in checks)/sum(c["length"] for c in checks)
    ok=agreement>=0.99 and all(c["count_error"]<=max(1,math.ceil(.01*c["length"])) for c in checks)
    saved(archives/"controls.json",dict(agreement=agreement,passed=ok,pairs=checks,gpu=gpu,
                                        torch=str(torch.__version__),job=os.environ["SLURM_JOB_ID"]))
    print("anchor controls",agreement,ok,flush=True)
    if not ok:
        raise RuntimeError("historical verifier compatibility cutoff missed")
    choices=[]
    outcomes=[]
    history_scores={}
    for i,e in enumerate(dataset["episodes"]):
        d=donors(e)
        history={}
        for v in ("A1","B1","A2","B2"):
            s=scores(probe.signature(e["views"][v],e["length"]),d[v[0]])
            assert np.isfinite(s).all()
            history_scores[f"{i}_{v}"]=s
            history[v]=float(np.mean(s>fit["tau"]))
        choices.append(dict(task=e["task"],**decide(e["views"],fit,history)))
    np.savez_compressed(archives/"historical-scores.npz",**history_scores)
    saved(archives/"choices.json",choices)
    print("sealed",len(choices),"placements per policy",flush=True)
    paired_scores={}
    for i,e in enumerate(dataset["episodes"]):
        d=donors(e)
        z=probe.signature(e["views"]["Z"],e["length"])
        costs=[]
        for w in ("A","B"):
            s=scores(z,d[w])
            assert np.isfinite(s).all()
            paired_scores[f"{i}_{w}"]=s
            costs.append(int((s>fit["tau"]).sum()))
        outcomes.append(dict(task=e["task"],cost=costs))
    np.savez_compressed(archives/"target-scores.npz",**paired_scores)
    saved(archives/"outcomes.json",outcomes)
    print("scored",len(outcomes),"paired targets",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    run(parser.parse_args().root)
