"""Run the progress-aware live dispatcher locally against two token-integrity workers."""
from collections import deque
import gzip
from hashlib import sha256
import json
import multiprocessing as mp
from time import perf_counter_ns
import traceback
import numpy as np
from harness.kv_progress_queue import AnnounceStart,run_block
from harness.kv_long_dispatch import coefficients,prepare_worker,score
from analysis.kv_cache_residency import digest,read
from analysis.kv_overnight_screen import OUT,PRIVATE,atomic_json


def load(path):
    with gzip.open(path,'rt') as f:return json.load(f)


def token_hash(tokens):return sha256(np.asarray(tokens,dtype='<u4').tobytes()).hexdigest()


def worker(rank,receive,reply,source):
    try:
        origins=load(source)['donors'];incoming=AnnounceStart(receive,reply,rank)
        reply.put(dict(type='ready',rank=rank))
        while True:
            req=incoming.get()
            if req is None:break
            start=perf_counter_ns();block,ix,f,tokens,offset,n=req;prior=origins[f];ps=prior['start']
            if tokens[offset:offset+n]!=prior['tokens'][ps:ps+n]:raise ValueError('worker lacks assigned passage')
            signature=token_hash(tokens);end=perf_counter_ns()
            reply.put(dict(type='finish',rank=rank,ix=ix,f=f,block=block,start=start,end=end,signature=signature))
    except BaseException:
        reply.put(dict(type='error',detail=traceback.format_exc(),rank=rank));raise


def audit(report,choices,expected_signatures=None):
    rows=report['rows'];pending=[deque(),deque()];begins={};spent=[0,0];counts={'start':0,'finish':0,'dispatch':0}
    for event in report['events']:
        kind=event['kind'];w=event['w'];i=event['ix'];r=rows[i];t=event['at'];counts[kind]+=1
        if kind=='dispatch':
            left=[]
            for q in pending:
                work=0
                for j in q:
                    duration=rows[j]['estimated_ns']
                    work+=max(0,duration-(t-begins[j])) if j in begins else duration
                left.append(work)
            if report.get('queue_rule')=='count':left=[len(q) for q in pending]
            observed=r['queue_comparison'] if 'queue_comparison' in r else r['remaining_ns']
            assert left==observed
            idle=[idx for idx,q in enumerate(pending) if not q]
            if len(idle)==1:expected=idle[0];tied=False
            elif left[0]!=left[1]:expected=int(left[0]>left[1]);tied=False
            else:expected=choices[r['f']];tied=True
            assert w==expected and r['tie']==tied and i not in begins
            pending[w].append(i);spent[w]+=1
        elif kind=='start':
            assert pending[w][0]==i and i not in begins and t<=event['received'];begins[i]=t
        else:
            assert pending[w].popleft()==i and begins.pop(i)<=t<=event['received']
    assert counts=={k:len(rows) for k in counts} and not begins and not any(pending) and min(spent)>0
    for r in rows:
        assert r['scheduled']<=r['decision']<=r['dispatched']<=r['observed_start']<=r['worker_start']<=r['worker_end']<=r['received']
        if expected_signatures is not None:assert r['result']['signature']==expected_signatures[r['f']]
    return dict(counts=counts,per_worker=spent,decisions_verified=len(rows),digest_checks=(len(rows) if expected_signatures is not None else 0),
                ties=sum(r['tie'] for r in rows),non_ties=sum(not r['tie'] for r in rows),
                median_dispatch_us=float(np.median([(r['dispatched']-r['decision'])*1e-3 for r in rows])),
                max_start_message_delay_us=max((e['received']-e['at'])*.001 for e in report['events'] if e['kind']=='start'))


def run():
    root=PRIVATE/'live-pilot-0';router=load(root/'router.json.gz');fit=coefficients(router['fit']);mapping=router['mapping'];families=[]
    for e in router['cases']:
        wh=[prepare_worker(e[w],e[w+'2'],np.asarray(e[w+'history'],dtype=np.float32),router['scale'],router['tau']) for w in 'AB']
        families.append((e['Z'],wh))
    signatures=[token_hash(z['tokens']) for z,_ in families];expected=read(OUT/'row-history-lock.json')['arms']['development_median']['rows']
    ctx=mp.get_context('spawn');inboxes=[ctx.Queue() for _ in range(2)];out=ctx.Queue()
    children=[ctx.Process(target=worker,args=(rank,inboxes[rank],out,root/f'worker-{rank}.json.gz')) for rank in (0,1)]
    for p in children:p.start()
    blocks=[];audit_records={};rng=np.random.default_rng(83312);n=192;ids=rng.integers(0,len(families),n).tolist();offsets=(np.arange(n)//8*100_000_000+np.tile(np.arange(8)*135_000,n//8)).tolist()
    def task(block,ix,f):
        z=families[f][0];return block,ix,f,z['tokens'],z['start'],z['length']
    try:
        ready=[out.get(timeout=30) for _ in children];assert {r['rank'] for r in ready}=={0,1} and all(r['type']=='ready' for r in ready)
        for b,arm in enumerate(('signed_metadata','mse')):
            def tie(f):
                z,wh=families[f];return int(score(arm,z,wh,fit)[0])^mapping[f]
            choices=[tie(f) for f in range(len(families))]
            assert choices==[e['choices'][arm]^m for e,m in zip(expected,mapping,strict=True)]
            # The magnitudes here describe only the local token-scanning fixture.
            block=run_block(b,ids,offsets,lambda f:40*len(families[f][0]['tokens']),tie,task,inboxes,out)
            audit_records[arm]=audit(block,choices,signatures);blocks.append(block)
            assert min(audit_records[arm]['ties'],audit_records[arm]['non_ties'])>=8
    finally:
        for q in inboxes:q.put(None)
        for p in children:
            p.join(timeout=8)
            if p.is_alive():p.terminate();p.join()
        for q in [*inboxes,out]:q.close();q.join_thread()
    assert all(p.exitcode==0 for p in children)
    log=OUT/'progress-local-events.json';atomic_json(log,dict(blocks=blocks))
    return dict(protocol=digest(OUT/'progress-dispatch-protocol.md'),events=digest(log),runtime='two local CPU token-integrity workers',
                frozen_router=digest(root/'router.json.gz'),same_arrivals=True,arms=audit_records)


if __name__=='__main__':
    d=run();atomic_json(OUT/'progress-local-result.json',d);print(d['arms'])
