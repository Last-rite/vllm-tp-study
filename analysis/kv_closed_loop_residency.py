"""Closed-loop session replay with real completion ordering and dimensionless service units."""
import heapq
from collections import Counter
from hashlib import sha256
from math import log
from statistics import mean

from analysis.kv_cache_residency import PrefixCache,Origins,preferred,load_swe,digest
from analysis.kv_overnight_screen import OUT,atomic_json
from analysis.kv_overnight_trace_controls import quantiles


def delay(session,index):
    h=sha256(f'kv-queue-v1/{session}/{index}'.encode()).digest()
    u=(int.from_bytes(h[:7],'big')+0.5)/2**56
    return -log(u)


def choose(arm,score,busy,now,tie):
    best=preferred(score,tie)
    short=preferred([(-max(0,t-now),s) for t,s in zip(busy,score)],tie)
    if arm=='round_robin':return tie
    if arm=='affinity':return best
    if arm=='shortest':return short
    if arm=='slack_one':return best if max(0,busy[best]-now)<=max(0,busy[short]-now)+1 else short
    if arm=='single_worker':return 0
    raise ValueError(arm)


def run(streams,think,arm,width=8):
    dense=[PrefixCache(16384) for _ in range(2)]
    hybrid=[PrefixCache(8192) for _ in range(2)]
    origins=[Origins(8192) for _ in range(2)]
    counts=Counter();waits=[];dense_waits=[];families=set();single_families=set();seq=0
    for start in range(0,len(streams),width):
        queue=[];dense_done=[]
        busy=[0.,0.];d_busy=[0.,0.]
        for session in range(start,min(start+width,len(streams))):
            if streams[session]:
                heapq.heappush(queue,(0.,1,session,0,None))
        while queue:
            now,kind,s,k,action=heapq.heappop(queue)
            e=streams[s][k]
            if kind==0:
                worker,selected=action
                if selected is not None and origins[worker].cache.get(e.span) is selected:
                    origins[worker].verify(e);counts['sparse']+=1
                else:
                    counts['stale_generation']+=selected is not None
                    hybrid[worker].dense_completion(e);origins[worker].admit(e)
                if k+1<len(streams[s]):
                    arrival=now+think*delay(s,k+1)
                    heapq.heappush(queue,(arrival,1,s,k+1,None))
                continue
            while dense_done and dense_done[0][0]<=now:
                _,_,dw,old=heapq.heappop(dense_done);dense[dw].dense_completion(old)
            tie=seq%2;seq+=1
            resident=[o.cache.get(e.span) for o in origins]
            p=[c.match(e) for c in dense];h=[c.match(e) for c in hybrid]
            dworker=choose(arm,p,d_busy,now,tie)
            worker=choose(arm,[(x,int(r is not None)) for x,r in zip(h,resident)],busy,now,tie)
            distinct=all(resident) and len({e.prompt,resident[0][0],resident[1][0]})==3
            max_block=max(*p,*h)
            miss=max_block==0 or max_block<e.usable
            eligible=bool(distinct and miss and all(r[1]!=e.prompt for r in resident))
            histories=sum(r is not None and r[1] is not None for r in resident)
            if eligible and histories==2:families.add(e.task)
            if eligible and histories==1:single_families.add(e.task)
            counts.update(dict(arrivals=1,eligible_spans=e.span is not None,origins_both=all(resident),distinct=distinct,
                               changed_both=eligible and histories==2,changed_one=eligible and histories==1,
                               rr_diff=worker!=tie,affinity_diff=worker!=preferred([(x,int(r is not None)) for x,r in zip(h,resident)],tie),
                               dense_near_full=max(p)>0 and max(p)==e.usable))
            wait=max(0,busy[worker]-now);dw=max(0,d_busy[dworker]-now)
            waits.append(wait);dense_waits.append(dw)
            busy[worker]=now+wait+1;d_busy[dworker]=now+dw+1
            heapq.heappush(dense_done,(d_busy[dworker],seq,dworker,e))
            origin=resident[worker] if h[worker]==0 or h[worker]<e.usable else None
            heapq.heappush(queue,(busy[worker],0,s,k,(worker,origin)))
        while dense_done:
            _,_,dw,e=heapq.heappop(dense_done);dense[dw].dense_completion(e)
    return dict(think=think,arm=arm,width=width,counts=counts,tasks_both=len(families),tasks_one=len(single_families),
                selective_wait=dict(quantiles(waits),p95=float(__import__('numpy').quantile(waits,.95))),
                dense_wait=dict(quantiles(dense_waits),p95=float(__import__('numpy').quantile(dense_waits,.95))))


if __name__=='__main__':
    streams,_=load_swe(True)
    runs=[run(streams,t,arm) for t in (.5,4,16) for arm in ('round_robin','affinity','shortest','slack_one')]
    control=run(streams,4,'single_worker',width=1)
    assert control['counts']['changed_both']==0 and control['selective_wait']['p95']==0 and control['counts']['distinct']==0
    assert len({r['counts']['arrivals'] for r in runs+[control]})==1
    atomic_json(OUT/'queues.json',dict(protocol=digest(OUT/'queues-protocol.md'),runs=runs,control=control))
    for r in runs:print(r['think'],r['arm'],r['counts']['changed_both'],r['selective_wait']['p95'])
