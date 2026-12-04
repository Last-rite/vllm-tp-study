"""Execute frozen three-arm schedules on two offline workers via received progress events."""
import gzip
import json
import multiprocessing as mp
import os
from pathlib import Path
import numpy as np

if __package__:
    from .kv_long_dispatch import coefficients,prepare_worker,score
    from .kv_progress_queue import AnnounceStart,run_block
else:
    from kv_long_dispatch import coefficients,prepare_worker,score
    from kv_progress_queue import AnnounceStart,run_block


def gpu_worker(rank,requests,replies,root):
    # In the staged Slurm directory the earlier executor imports its sibling harness modules.
    from kv_live_pilot import worker
    worker(rank,AnnounceStart(requests,replies,rank),replies)


def execute(plan,router,worker_fn,root,output):
    fit=coefficients(router['fit']);mapping=router['mapping'];cases=[]
    for e in router['cases']:
        z=e['Z'];records=[prepare_worker(e[w],e[w+'2'],np.asarray(e[w+'history'],dtype=np.float32),router['scale'],router['tau']) for w in 'AB']
        cases.append((z,records))
    names=[e['id'] for e in router['cases']];assert names==plan['families']
    ctx=mp.get_context('spawn');inboxes=[ctx.Queue() for _ in range(2)];replies=ctx.Queue()
    workers=[ctx.Process(target=worker_fn,args=(r,inboxes[r],replies,root)) for r in (0,1)]
    result=dict(kind=plan['kind'],job=os.environ.get('SLURM_JOB_ID'),workers=[],blocks=[])
    for p in workers:p.start()
    try:
        for _ in workers:
            msg=replies.get(timeout=105)
            if msg['type']!='ready':raise RuntimeError(msg)
            result['workers'].append(msg)
        assert {w['rank'] for w in result['workers']}=={0,1}
        if plan['kind']=='H100':assert len({w['uuid'] for w in result['workers']})==2
        for trial in plan['trials']:
            a,b=trial['quadratic_ms'];durations=[]
            for z,_ in cases:
                k=len(z['tokens'])/1000.;durations.append(max(1,round(max(1.,a*k+b*k*k)*plan['ns_per_ms'])))
            for label in trial['order']:
                arm='mse' if label=='remaining_history' else 'signed_metadata';rule='count' if label=='count_metadata' else 'remaining'
                def tiebreak(f):
                    z,ws=cases[f];return int(score(arm,z,ws,fit)[0])^mapping[f]
                def payload(block,index,f):
                    z=cases[f][0];return block,index,f,z['tokens'],z['start'],z['length']
                block=run_block(len(result['blocks']),trial['stream'],trial['offsets_ns'],durations.__getitem__,tiebreak,payload,inboxes,replies,rule)
                block.update(seed=trial['seed'],fold=trial['fold'],arm=label);result['blocks'].append(block)
                tmp=output.with_suffix('.part');tmp.write_text(json.dumps(result,allow_nan=False));tmp.replace(output)
    finally:
        for q in inboxes:q.put(None)
        for p in workers:
            p.join(timeout=8)
            if p.is_alive():p.terminate();p.join()
        # If a worker died with undelivered payloads, a parent-side feeder can
        # otherwise wait forever while flushing to its closed reader.
        for q in [*inboxes,replies]:
            q.cancel_join_thread()
            q.close()
    assert all(p.exitcode==0 for p in workers) and len(result['blocks'])==12
    return result


if __name__=='__main__':
    if not os.environ.get('SLURM_JOB_ID'):raise SystemExit('GPU execution requires a Slurm allocation')
    root=Path.cwd();output=root/'progress-live-result.json'
    if output.exists():raise SystemExit('result already exists in this directory')
    plan=json.loads((root/'progress-plan.json').read_text());assert plan['kind']=='H100'
    with gzip.open(root/'router.json.gz','rt') as f:router=json.load(f)
    execute(plan,router,gpu_worker,root,output)
