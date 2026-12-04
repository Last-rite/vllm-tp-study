"""Local, chunked causal verifier with hash-sealed historical and target checkpoints."""
import argparse
from datetime import datetime
from hashlib import sha256
from pathlib import Path
import time

import numpy as np
import torch

from analysis.kv_cache_residency import digest,read
from analysis.kv_e1_probe import Probe,measure
from analysis.kv_fixed_question import cases,decide,summarize
from analysis.kv_overnight_screen import OUT,atomic_json

ROOT=OUT/'cpu-question'


class Chunked:
    def __init__(self,probe,deadline,chunk=256):
        self.probe=probe;self.deadline=deadline;self.chunk=chunk

    def check_time(self):
        if time.time()>=self.deadline:raise TimeoutError('local research deadline')

    @torch.inference_mode()
    def prefix(self,view,end,n):
        cache=None;ts=view['tokens'];start=view['start'];assert start+n<=end<=len(ts)
        for i in range(0,end,self.chunk):
            self.check_time()
            out=self.probe.model(torch.tensor([ts[i:min(end,i+self.chunk)]]),past_key_values=cache,use_cache=True,output_attentions=False)
            cache=out.past_key_values;del out
        assert cache.get_seq_length()==end
        values=cache.layers[4].values[0,:,start:start+n].transpose(0,1).float().contiguous()
        return cache,values

    @torch.inference_mode()
    def anchors(self,cache,start,n,tokens,refv):
        self.check_time();length=cache.get_seq_length();assert len(tokens)==32 and start+n<=length
        out=self.probe.model(torch.tensor([tokens]),past_key_values=cache,use_cache=True,output_attentions=True)
        att=out.attentions[4][0].float()
        assert att.shape[1:]==(32,length+32) and float((att.sum(-1)-1).abs().max())<.005
        for i in range(31):assert not torch.count_nonzero(att[:,i,length+i+1:]).item()
        weights=att.mean(1)[:,start:start+n].T.contiguous()
        after=out.past_key_values.layers[4].values[0,:,start:start+n].transpose(0,1).float()
        error=float((after-refv).abs().max())
        cache.crop(length);assert cache.get_seq_length()==length
        return weights,error


def control(model,runner,example):
    view=example['views']['Z'];probe=view['tokens'][view['start']:view['start']+64]
    q=example['blocks']['A']
    src=dict(tokens=view['tokens'][:32]+probe+q,start=32,question=list(range(96,128)))
    tgt=dict(tokens=view['tokens'][32:64]+probe+q,start=32,question=list(range(96,128)))
    a,att0=model.signature(tgt,64);b,_=model.signature(src,64)
    k,bb=runner.prefix(src,96,64);del k
    k,aa=runner.prefix(tgt,96,64);at1,err=runner.anchors(k,32,64,q,aa);del k
    old=measure(a,b,att0)[:,0];new=measure(aa,bb,at1)[:,0]
    methods=read(OUT/'rag-fit-lock.json')['arms']
    flips={k:int(np.count_nonzero((old>m['threshold'])!=(new>m['threshold']))) for k,m in methods.items()}
    res=dict(rows=64,value_mae=float((aa-a).abs().mean()),attention_mae=float((at1-att0).abs().mean()),
             score_mae=float(abs(old-new).mean()),flag_flips=flips,after_anchor_value_change=err)
    assert res['value_mae']<.002 and res['attention_mae']<.0003 and max(flips.values())<=2 and err==0,res
    return res


def save_arrays(path,arrays):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.part')
    with tmp.open('wb') as f:np.savez_compressed(f,**arrays)
    tmp.replace(path)


def original_control(e,original):
    prefix='capacity-transfer-device-';res={}
    with np.load(OUT/(prefix+'history-scores.npz')) as h,np.load(OUT/(prefix+'reveal-scores.npz')) as t:
        for name,m in read(OUT/'rag-fit-lock.json')['arms'].items():
            tau=m['threshold'];r={}
            for role,vals in original.items():
                w=role[-1];k=e['id']+'/'+w
                ref=h[k][:,0] if role[0]=='H' else t[k]
                new=vals[:,0]
                r[role]=dict(rows=len(ref),cpu_count=int((new>tau).sum()),h100_count=int((ref>tau).sum()),
                             flag_disagreements=int(np.count_nonzero((new>tau)!=(ref>tau))),score_mae=float(abs(new-ref).mean()))
            res[name]=r
    return res


def one(e,index,runner):
    v=e['views'];n=e['length'];root=ROOT/f'case-{index:03d}';root.mkdir(exist_ok=True)
    old={};origins={};historical={};block=e['blocks'];id=e['id']
    for w in 'AB':
        d=v[w];cache,ref=runner.prefix(d,d['start']+n,n);del cache;origins[w]=ref
        h=v[w+'2'];cache,values=runner.prefix(h,len(h['tokens'])-32,n)
        a,err=runner.anchors(cache,h['start'],n,block[w],values);assert err==0
        historical[w]=measure(values,ref,a)
        if index==0:
            a,err=runner.anchors(cache,h['start'],n,h['tokens'][-32:],values);assert err==0
            old['H'+w]=measure(values,ref,a)
        del cache
        print(index,w,'historical ready',datetime.now().isoformat(timespec='seconds'),flush=True)
    pred=decide(e,historical);hpath=root/'past.npz';save_arrays(hpath,historical)
    key=root/'decision.json';atomic_json(key,dict(id=id,thresholds=pred,raw_history=digest(hpath),protocol=digest(OUT/'cpu-question-protocol.md')))
    z=v['Z'];cache,values=runner.prefix(z,len(z['tokens'])-32,n);targets={}
    for q in 'ABC':
        att,err=runner.anchors(cache,z['start'],n,block[q],values);assert err==0
        for w in 'AB':targets[q+w]=measure(values,origins[w],att)[:,0]
    if index==0:
        att,err=runner.anchors(cache,z['start'],n,z['tokens'][-32:],values);assert err==0
        for w in 'AB':old['Z'+w]=measure(values,origins[w],att)
        atomic_json(ROOT/'original-h100-control.json',original_control(e,old))
    del cache
    path=root/'current.npz';save_arrays(path,targets);out={}
    for method,locked in pred.items():
        tau=locked['tau']
        out[method]={q:dict(choices=a,failed=[int((targets[q+w]>tau).sum()) for w in 'AB']) for q,a in locked['variants'].items()}
    atomic_json(root/'result.json',dict(id=id,decision=digest(key),target=digest(path),after_anchor_value_change=0.,outcomes=out))


def report():
    rows=[]
    for p in sorted(ROOT.glob('case-*/result.json')):
        d=read(p);assert d['decision']==digest(p.parent/'decision.json') and d['target']==digest(p.parent/'current.npz')
        rows.append(d)
    assert len({d['id'] for d in rows})==len(rows)
    d=dict(frozen_families=len(cases()),completed=len(rows),groups=summarize(rows),
        control=digest(ROOT/'chunk-control.json') if (ROOT/'chunk-control.json').exists() else None)
    atomic_json(ROOT/'summary.json',d)
    return d


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=('run','report'));p.add_argument('--deadline',default='2026-12-03T08:00:31+08:00');p.add_argument('--threads',type=int,default=3);a=p.parse_args()
    if a.stage=='report':print(report())
    else:
        torch.set_num_threads(a.threads);xs=cases();deadline=datetime.fromisoformat(a.deadline).timestamp()
        model=Probe(Path('../kv-e1-inputs'));runner=Chunked(model,deadline,chunk=32)
        try:
            atomic_json(ROOT/'chunk-control.json',control(model,runner,xs[0]));runner.chunk=256
            for i,e in enumerate(xs):
                if (ROOT/f'case-{i:03d}'/'result.json').exists():continue
                runner.check_time();one(e,i,runner);d=report()
                print(datetime.now().isoformat(timespec='seconds'),'completed',d['completed'],flush=True)
        except TimeoutError:print('deadline reached',flush=True)
        finally:report()
