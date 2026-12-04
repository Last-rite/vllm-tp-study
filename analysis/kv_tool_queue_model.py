"""Causal two-server FIFO model with completion-driven agent arrivals and H100 verifier masks."""
from collections import Counter,deque
from dataclasses import dataclass
from functools import lru_cache
from heapq import heappop,heappush
import numpy as np
from analysis.kv_cache_residency import BLOCK,Event,Origins,PrefixCache,preferred
from analysis.kv_online_context_policy import fraction_features
from analysis.kv_rag_transfer_eval import pred,select
from analysis.kv_wrapped_quality_policy import signed_input


@dataclass
class Ticket:
    event: int
    arrival: float
    predicted: float
    at_dispatch: object
    worker: int
    start: float=0.
    prefix: int=0
    source: object=None
    seen: int=0
    accepted: int=0
    hit: bool=False


class Replica:
    def __init__(self):
        self.prefix=PrefixCache(32768);self.origin=Origins(32768);self.observation={}
        self.queue=deque();self.running=None;self.pending_forecast=0.;self.busy=0.

    def debt(self,time):
        remaining=max(0.,self.running.predicted-(time-self.running.start)) if self.running else 0.
        return self.pending_forecast+remaining


class Model:
    def __init__(self,events,views,fit,excluded,lookup,streams,think,initial,active,gamma,policy,forecast_cost=None):
        self.events=events;self.views=views;self.fit=fit;self.excluded=excluded;self.lookup=lookup;self.streams=[s for s in streams if s]
        self.think=think;self.initial=initial;self.active=active;self.gamma=gamma;self.policy=policy
        self.server=[Replica(),Replica()];self.timeline=[];self.next_stream=0;self.forecast_cost=forecast_cost;self.forecast_error=[];self.issued={};self.cursors={};self.last_finish={}
        self.sums=Counter();self.decision_count=0;self.measure=[];self.origin_ids=[];self.scheduled=[]
        self.latencies=np.zeros(len(events));self.wait=np.zeros(len(events));self.routes=np.full(len(events),-1,dtype=np.int8)
        self.forecast_used=np.zeros(len(events),dtype=bool);self.start_times=np.zeros(len(events));self.end_times=np.zeros(len(events));self.arrivals=np.zeros(len(events))

    def admit(self,t):
        if self.next_stream==len(self.streams):return
        lane=self.next_stream;self.next_stream+=1;self.cursors[lane]=0
        j=self.streams[lane][0];heappush(self.timeline,(t+self.initial[j],1,j,lane))

    def choose(self,e,time):
        # The event queue and actual service length play no role in this method.
        pre=[s.prefix.match(e)*BLOCK for s in self.server];old=[s.origin.cache.get(e.span) for s in self.server]
        base=[s.debt(time)+64+e.length-p for s,p in zip(self.server,pre,strict=True)]
        tie=self.decision_count%2
        default=preferred([(-v,int(o is not None)) for v,o in zip(base,old,strict=True)],tie)
        w=default;gap=base[0]-base[1]
        n=e.size-32
        if (abs(gap)<=128 and e.length>=2048 and e.task.rsplit('-',1)[0] not in self.excluded and e.span is not None and
            all(old) and max(pre)<=e.length-e.size and len({old[0][0],old[1][0],e.prompt})==3 and
            all(o[1] is not None and o[1]!=e.prompt for o in old)):
            o=[s.observation[e.span] for s in self.server]
            assert all(rec[0]==orig[0] and rec[1]==orig[1] and rec[2]<=time for rec,orig in zip(o,old,strict=True))
            if all(rec[3]==n for rec in o):
                self.sums['eligible']+=1
                if self.gamma:
                    ids=[old[0][0],old[0][1],old[1][0],old[1][1],e.prompt]
                    v=dict(zip(('A','A2','B','B2','Z'),[self.views[k] for k in ids],strict=True))
                    item=dict(length=n,views=v)
                    rates=[rec[4]/n for rec in o] if self.policy=='history' else [0.,0.]
                    key='context_history' if self.policy=='history' else 'context'
                    features=fraction_features(item,rates)[key]
                    _,fallback=signed_input(item)
                    w=select(gap+self.gamma*n*float(pred(self.fit[key],features)),fallback)
                    self.sums['overrides']+=int(w!=default)
        return w,64+e.length-pre[w],old[w][0] if old[w] else None

    def start(self,w,time):
        s=self.server[w]
        if s.running or not s.queue:return
        tick=s.queue.popleft();s.pending_forecast-=tick.predicted;assert s.pending_forecast>=-1e-6
        e=self.events[tick.event];p=s.prefix.match(e);start=e.length-e.size;old=s.origin.cache.get(e.span)
        tick.start=time;tick.prefix=p*BLOCK;tick.hit=p>0 and p==e.usable
        if old is not None and not tick.hit:
            tick.source=old[0];n=e.size-32;tick.seen=max(0,n-max(0,tick.prefix-start))
            if tick.seen:tick.accepted=self.lookup(e.span,tick.source,e.prompt,n,tick.seen)
        self.sums['rechecked_changed_source']+=int((old[0] if old else None)!=tick.at_dispatch)
        self.sums['prefix_tokens']+=tick.prefix;self.sums['selectively_accepted']+=tick.accepted
        cost=64+e.length-tick.prefix-self.gamma*tick.accepted
        assert cost>=64 and self.arrivals[tick.event]<=time and (e.span is not None or not tick.seen)
        self.forecast_error.append((self.forecast_used[tick.event],abs(tick.predicted-cost)))
        s.busy+=cost;s.running=tick
        heappush(self.timeline,(time+cost,0,tick.event,w))

    def complete(self,j,w,t):
        s=self.server[w];tick=s.running;e=self.events[j];assert tick and tick.event==j
        if tick.source is not None:
            assert s.origin.cache[e.span][0]==tick.source
            s.origin.verify(e);s.observation[e.span]=(tick.source,e.prompt,t,tick.seen,tick.seen-tick.accepted)
        else:
            s.prefix.dense_completion(e);s.origin.admit(e)
        lane=self.issued.pop(j);self.last_finish[lane]=t
        self.latencies[j]=t-tick.arrival;self.wait[j]=tick.start-tick.arrival;self.start_times[j]=tick.start;self.end_times[j]=t
        self.sums['completed']+=1
        self.cursors[lane]+=1
        if self.cursors[lane]<len(self.streams[lane]):
            nxt=self.streams[lane][self.cursors[lane]]
            heappush(self.timeline,(t+self.think[nxt],1,nxt,lane))
        else:self.admit(t)
        s.running=None;self.start(w,t)

    def run(self):
        for _ in range(min(self.active,len(self.streams))):self.admit(0.)
        t=0.
        while self.timeline:
            now,kind,j,param=heappop(self.timeline);assert now>=t;t=now
            if kind==0:self.complete(j,param,t);continue
            lane=param;assert self.routes[j]<0 and j not in self.issued and self.streams[lane][self.cursors[lane]]==j
            if self.cursors[lane]:assert self.last_finish[lane]<=t
            self.issued[j]=lane;self.arrivals[j]=t
            e=self.events[j];w,forecast,source=self.choose(e,t);self.routes[j]=w;self.decision_count+=1
            server=self.server[w]
            if self.forecast_cost is not None and self.gamma and source is not None:
                n=e.size-32;prefix=64+e.length-forecast;observed=server.observation.get(e.span);origin=server.origin.cache.get(e.span)
                if (e.length>=2048 and e.task.rsplit('-',1)[0] not in self.excluded and 0<=prefix<=e.length-e.size and
                    origin and observed and origin[1] is not None and observed[0]==source and observed[1]==origin[1] and observed[3]==n):
                    assert observed[2]<=t
                    if source==e.prompt:rate=0.
                    else:rate=self.forecast_cost(source,origin[1],e.prompt,n,observed[4])
                    forecast-=self.gamma*n*(1-rate);self.forecast_used[j]=True
            ticket=Ticket(j,t,forecast,source,w)
            server.queue.append(ticket);server.pending_forecast+=forecast;self.start(w,t)
        n=len(self.events)
        assert not self.issued and self.sums['completed']==n and np.all(self.latencies>0) and np.all(self.wait>=0)
        assert all(not s.queue and not s.running for s in self.server)
        return dict(arrivals=n,eligible=self.sums['eligible'],overrides=self.sums['overrides'],source_changes_at_start=self.sums['rechecked_changed_source'],
                    p95=float(np.quantile(self.latencies,.95)),mean_latency=float(self.latencies.mean()),mean_wait=float(self.wait.mean()),
                    makespan=t,throughput=n/t,realized_utilization=sum(s.busy for s in self.server)/(2*t),
                    forecast_cases=int(self.forecast_used.sum()),all_forecast_mae=float(np.mean([v for _,v in self.forecast_error])),
                    eligible_forecast_mae=float(np.mean([v for use,v in self.forecast_error if use])) if np.any(self.forecast_used) else None,
                    prefix_tokens=self.sums['prefix_tokens'],accepted=self.sums['selectively_accepted'])
