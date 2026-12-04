"""A causal full-trace queue/cache intersection using explicitly hypothetical service units."""
from collections import Counter, defaultdict
from hashlib import sha256
from heapq import heappop, heappush

from analysis.kv_cache_residency import digest, preferred, read
from analysis.kv_feedback_lag import source_lengths
from analysis.kv_overnight_screen import OUT, atomic_json
from analysis.kv_rag_resident_changes import SOURCE, State, read_records, request


def weights(records,lengths):
    clipped=[]
    for row in records:
        n=sum(lengths[k] for seq in row['hash_ids'].values() for k in seq)
        clipped.append(min(6144,max(3072,n)))
    return dict(unit=[1]*len(records),clipped_length=clipped)


class Online(State):
    def __init__(self,budget,rule,law,offered,time_scale,work_scale):
        super().__init__(budget,'affinity',self.opportunity)
        self.rule=rule;self.law=law;self.offered=offered
        self.time_scale=time_scale;self.work_scale=work_scale
        self.events=[];self.released=[0,0];self.outstanding=[0,0]
        self.projected=[0,0];self.actual_end=[0,0]
        self.window=defaultdict(Counter);self.hash=sha256();self.now=0
        self.current_tie=False;self.current_idle=False;self.usable=0

    def opportunity(self,r,pairs):
        self.usable=sum(r.passages[k][0]<r.full.length-32 for k,_,_ in pairs)

    def choose_local(self,turn,local,sizes):
        idle=not any(self.outstanding)
        if self.rule=='count':
            debt=self.outstanding.copy()
        else:
            debt=[max(0,t-self.now) for t in self.projected]
            assert all((v==0)==(n==0) for n,v in zip(self.outstanding,debt))
        self.current_idle=idle;self.current_tie=debt[0]==debt[1]
        if self.rule=='remaining' and self.law=='unit' and self.current_tie:
            assert self.outstanding[0]==self.outstanding[1]
        # A tie uses only pre-existing placement metadata.
        return preferred(list(zip(local,sizes)),turn%2) if self.current_tie else int(debt[0]>debt[1])

    def release(self,t):
        while self.events and self.events[0][0]<=t:
            stop,ordinal,worker,req,action=heappop(self.events)
            assert self.outstanding[worker]>0
            self.outstanding[worker]-=1
            self.released[worker]+=1
            self.complete(req,action)
            self.on_completion(stop,ordinal,worker)
            self.hash.update(f'F {stop} {ordinal} {worker}\n'.encode())

    def on_completion(self,stop,ordinal,worker):
        pass

    def arrive(self,r,i,t,weight):
        self.now=t*self.time_scale;self.release(self.now);self.usable=0
        action=self.dispatch(r,i);worker=action[1]
        duration=weight*self.work_scale
        observed_debt=max(0,self.projected[worker]-self.now)
        self.projected[worker]=self.now+observed_debt+duration
        # The separate FIFO event engine charges the foreknown constructed duration.
        end=max(self.now,self.actual_end[worker])+duration
        assert self.projected[worker]==end and duration>0
        current=self.window[i//1152]
        eligible=bool(self.usable);tie=self.current_tie;idle=self.current_idle
        current.update(dict(arrivals=1,eligible=int(eligible),tie=int(tie),joint=int(eligible and tie),
                            joint_idle=int(eligible and idle),joint_busy=int(eligible and tie and not idle),
                            multiple=int(self.usable>=2),joint_multiple=int(self.usable>=2 and tie),
                            both_idle=int(idle),chosen_worker_one=worker,work=weight))
        self.hash.update(f'D {i} {self.now} {worker} {self.outstanding[0]} {self.outstanding[1]} {int(tie)} {self.usable} {end}\n'.encode())
        self.actual_end[worker]=end;self.outstanding[worker]+=1
        heappush(self.events,(end,i,worker,r,action))

    def result(self,span,n):
        self.release(max(self.actual_end))
        assert self.outstanding==[0,0] and sum(self.released)==n and not self.events
        z=sum(self.window.values(),Counter())
        assert z['arrivals']==n and z['joint']==z['joint_idle']+z['joint_busy']
        assert z['joint']<=min(z['eligible'],z['tie']) and z['joint_multiple']<=z['joint']
        assert 100*z['work']*self.work_scale==2*self.offered*span*self.time_scale
        counters={key:z[key] for key in next(iter(self.window.values()))}
        return dict(budget=self.budget,queue=self.rule,duration_law=self.law,load_percent=self.offered,
                    totals=counters,joint_fraction=z['joint']/n,product_of_marginals=z['eligible']*z['tie']/n**2,
                    tie_given_eligible=z['joint']/z['eligible'] if z['eligible'] else None,
                    eligible_given_tie=z['joint']/z['tie'] if z['tie'] else None,
                    dual_history_before_anchor_clipping=self.count['changed_2'],
                    stale_generation_completions=self.count['stale_completion'],completed_requests_by_worker=self.released,
                    windows=[self.window[k] for k in sorted(self.window)],event_sha256=self.hash.hexdigest())


def run(state_class=Online):
    source=read(OUT/'rag-residency.json')
    assert digest(SOURCE)==source['trace']
    records=read_records(SOURCE);lengths=source_lengths(source);work=weights(records,lengths)
    n=len(records);ts=[int(r['timestamp']) for r in records];span=ts[-1]-ts[0]
    assert n==34987 and ts==sorted(ts) and span>0
    states=[state_class(b,rule,law,load,100*sum(w),2*load*span) for b in (16384,65536)
            for rule in ('count','remaining') for law,w in work.items() for load in (25,70,95)]
    for i,row in enumerate(records):
        r=request(row,lengths)
        for s in states:s.arrive(r,i,ts[i]-ts[0],work[s.law][i])
    out=[s.result(span,n) for s in states]
    return dict(protocol=digest(OUT/'joint-opportunity-protocol.md'),source=digest(SOURCE),
                reference=digest(OUT/'rag-residency.json'),arrivals=n,conditions=out)


if __name__=='__main__':
    d=run();atomic_json(OUT/'joint-opportunity-results.json',d)
    for s in d['conditions']:
        if s['load_percent']==70:print(s['budget'],s['queue'],s['duration_law'],s['totals']['eligible'],
                    s['totals']['tie'],s['totals']['joint'],round(s['product_of_marginals']*d['arrivals'],1))
