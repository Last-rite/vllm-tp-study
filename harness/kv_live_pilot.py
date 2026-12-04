"""Bounded local-IPC client and two authentic single-GPU selective-prefill workers."""
import gzip
import json
import multiprocessing as mp
import os
from pathlib import Path
from queue import Empty
import time
import traceback

import numpy as np

from kv_long_dispatch import coefficients,prepare_worker,score


def load(name):
    with gzip.open(name,'rt') as f:return json.load(f)


def save(result):
    p=Path('live-result.json');tmp=p.with_suffix('.part');tmp.write_text(json.dumps(result,allow_nan=False));tmp.replace(p)


def worker(rank,requests,replies):
    try:
        import torch
        import kv_executor as ref
        from kv_packed_prefill import FIRST_UPPER,packed_prefill,prepare_reference
        torch.set_num_threads(2);torch.cuda.set_device(rank)
        prepare_reference();model,_=ref.load_hf('model','cuda','bfloat16')
        assert model.device.index==rank and 'H100' in torch.cuda.get_device_name(rank)
        assert float(model.model.rotary_emb.attention_scaling)==1
        helper=ref.Reference(model,FIRST_UPPER)
        cache={};source=load(f'worker-{rank}.json.gz');tau=source['tau']
        for f,entry in enumerate(source['donors']):
            s=entry['start'];n=entry['length'];ids=entry['tokens']
            ix=list(range(s,s+n))
            case={'matched':ix,'donors':{'origin':{'tokens':ids,'map':{t:t for t in ix}}}}
            raw=helper.donor_kv(case,'origin')
            cache[f]=(raw,s,ids[s:s+n])
            if f==0:
                warm={'tokens':ids,'matched':ix,'anchors':list(range(len(ids)-32,len(ids)))}
                out=packed_prefill(model,warm,raw,tau);del out
        del source
        torch.cuda.synchronize()
        replies.put(dict(type='ready',rank=rank,uuid=str(torch.cuda.get_device_properties(rank).uuid),objects=len(cache)))
        while True:
            item=requests.get()
            if item is None:break
            block,ix,f,tokens,tstart,n=item
            begin=time.perf_counter_ns()
            (rawkv,probe),origin,passage=cache[f]
            assert tokens[tstart:tstart+n]==passage
            delta=torch.full((n,),tstart-origin,dtype=torch.long,device=model.device)
            current_kv={layer:(ref.rerotate(model,k,delta),v) for layer,(k,v) in rawkv.items()}
            target=dict(tokens=tokens,matched=list(range(tstart,tstart+n)),anchors=list(range(len(tokens)-32,len(tokens))))
            lg,dec_cache,kept,_,_=packed_prefill(model,target,(current_kv,probe),tau)
            token=int(lg.argmax());torch.cuda.synchronize()
            end=time.perf_counter_ns()
            replies.put(dict(type='finish',block=block,ix=ix,f=f,rank=rank,start=begin,end=end,token=token,active=len(kept)))
            del lg,dec_cache,kept,current_kv
    except BaseException:
        replies.put(dict(type='error',rank=rank,detail=traceback.format_exc()))
        raise


def run_block(block,arm,families,trace,mapping,fit,queues,replies):
    counts=[0,0];pending={};completed={};start=time.perf_counter_ns()
    def consume(msg):
        received=time.perf_counter_ns()
        if msg['type']=='error':raise RuntimeError(msg['detail'])
        assert msg['type']=='finish' and msg['block']==block and msg['ix'] in pending
        rec=pending.pop(msg['ix']);rank=msg['rank'];assert rec['rank']==rank and rec['f']==msg['f']
        counts[rank]-=1;assert counts[rank]>=0
        rec.update(worker_start=msg['start']-start,worker_end=msg['end']-start,
                   received=received-start,first_token=msg['token'],active=msg['active'])
        completed[msg['ix']]=rec
    for i,(f,offset) in enumerate(zip(trace['families'],trace['arrival_ns'])):
        due=start+offset
        while True:
            left=(due-time.perf_counter_ns())*1.e-9
            if left<=0:break
            try:consume(replies.get(timeout=left))
            except Empty:break
        while True:
            try:consume(replies.get_nowait())
            except Empty:break
        now=time.perf_counter_ns();z,sides=families[f];before=counts.copy()
        pick=None
        if before[0]==before[1]:
            pick,_=score(arm,z,sides,fit)
            rank=pick^mapping[f]
        else:rank=int(before[0]>before[1])
        chosen=time.perf_counter_ns()
        rec=dict(ix=i,f=f,scheduled=offset,decision_start=now-start,decided=chosen-start,rank=rank,
                 logical=rank^mapping[f],tie_choice=pick,depths=before)
        pending[i]=rec;counts[rank]+=1
        queues[rank].put((block,i,f,z['tokens'],z['start'],z['length']))
    while pending:consume(replies.get(timeout=40))
    assert counts==[0,0] and len(completed)==len(trace['families'])
    return dict(block=block,arm=arm,seed=trace['seed'],rows=[completed[i] for i in range(len(completed))])


def main():
    assert os.environ.get('SLURM_JOB_ID') and not Path('live-result.json').exists()
    router=load('router.json.gz');tau=router['tau'];fit=coefficients(router['fit']);families=[]
    for e in router['cases']:
        z=e['Z'];ws=[prepare_worker(e[w],e[w+'2'],np.array(e[w+'history'],dtype=np.float32),router['scale'],tau) for w in 'AB']
        families.append((z,ws))
    ctx=mp.get_context('spawn');rq=[ctx.Queue() for _ in range(2)];done=ctx.Queue()
    procs=[ctx.Process(target=worker,args=(i,rq[i],done)) for i in range(2)]
    for proc in procs:proc.start()
    result=dict(job=os.environ['SLURM_JOB_ID'],workers=[],blocks=[])
    try:
        for _ in range(2):
            msg=done.get(timeout=100)
            if msg.get('type')!='ready':raise RuntimeError(msg)
            result['workers'].append(msg)
        assert len({m['uuid'] for m in result['workers']})==2
        for trace in router['traces']:
            for arm in trace['order']:
                number=len(result['blocks']);r=run_block(number,arm,families,trace,router['mapping'],fit,rq,done)
                result['blocks'].append(r);save(result);print('block',number,'seed',trace['seed'],arm,len(r['rows']),flush=True)
    finally:
        for q in rq:q.put(None)
        for p in procs:
            p.join(timeout=8)
            if p.is_alive():p.terminate();p.join()
    assert all(p.exitcode==0 for p in procs) and len(result['blocks'])==6


if __name__=='__main__':main()
