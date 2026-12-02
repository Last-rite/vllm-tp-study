"""Audit whether a dispatch-visible KV generation survives to the chosen worker's FIFO start."""
from collections import Counter
from heapq import heappop, heappush

from analysis.kv_cache_residency import digest,read
from analysis.kv_joint_opportunity import Online,run as replay
from analysis.kv_overnight_screen import OUT,atomic_json


def inspect_generations(checks,cache):
    out=Counter()
    for key,generation,prior,rows in checks:
        assert rows>0
        out['spans']+=1;out['rows']+=rows
        if cache.get(key) is generation:
            out['retained']+=1;out['retained_rows']+=rows
            if generation[1]!=prior:out['newer_feedback']+=1
    return out


class StartObserver(Online):
    def __init__(self,*args):
        super().__init__(*args)
        self.starts=[];self.checks=[];self.lifetime={k:Counter() for k in ('all','tie','waited','immediate')}

    def opportunity(self,r,pairs):
        super().opportunity(r,pairs)
        bound=r.full.length-32
        self.checks=[]
        for key,a,b in pairs:
            start,n,_=r.passages[key]
            length=max(0,min(n,bound-start))
            if length:self.checks.append((key,a,b,length))
        assert self.usable==len(self.checks)

    def dispatch(self,r,i):
        self.checks=[];action=super().dispatch(r,i)
        if self.checks:
            w=action[1];at=max(self.now,self.actual_end[w])
            spans=[]
            for key,a,b,n in self.checks:
                generation=b if w else a
                assert self.origins[w].get(key) is generation and generation[1] is not None
                spans.append((key,generation,generation[1],n))
            event=(at,i,w,self.current_tie,spans)
            if at==self.now:self.inspect(event,False)
            else:heappush(self.starts,event)
        return action

    def inspect(self,event,waited):
        _,i,w,tie,spans=event
        counts=inspect_generations(spans,self.origins[w])
        if not waited:assert counts['retained']==len(spans) and counts['newer_feedback']==0
        groups=['all','waited' if waited else 'immediate']
        if tie:groups.append('tie')
        for label in groups:
            measured=self.lifetime[label];measured.update(counts)
            measured.update(requests=1,all_survive=int(counts['retained']==len(spans)),
                            none_survive=int(counts['retained']==0),partial=int(0<counts['retained']<len(spans)),
                            changed_feedback_requests=int(counts['newer_feedback']>0),waited=int(waited))

    def release(self,t):
        while self.starts and self.starts[0][0]<=t:
            at=self.starts[0][0];super().release(at)
            while self.starts and self.starts[0][0]==at:self.inspect(heappop(self.starts),True)
        super().release(t)

    def result(self,span,n):
        base=super().result(span,n)
        assert not self.starts
        assert self.lifetime['all']['requests']==base['totals']['eligible']
        assert self.lifetime['tie']['requests']==base['totals']['joint']
        for counts in self.lifetime.values():
            assert counts['all_survive']+counts['none_survive']+counts['partial']==counts['requests']
            assert counts['retained_rows']<=counts['rows']
        return {**base,'start_observations':self.lifetime}


def run():
    source=OUT/'joint-opportunity-results.json';baseline=read(source)
    checked=replay(StartObserver)
    assert {k:v for k,v in checked.items() if k!='conditions'}=={k:v for k,v in baseline.items() if k!='conditions'}
    compact=[]
    for first,second in zip(baseline['conditions'],checked['conditions'],strict=True):
        assert first=={k:v for k,v in second.items() if k!='start_observations'}
        compact.append({k:second[k] for k in ('budget','queue','duration_law','load_percent','start_observations','event_sha256')})
    return dict(protocol=digest(OUT/'start-survival-protocol.md'),whole_stream=digest(source),
                arrivals=checked['arrivals'],identical_controlled_histories=len(compact),conditions=compact)


if __name__=='__main__':
    d=run();atomic_json(OUT/'start-survival-results.json',d)
    for s in d['conditions']:
        if s['load_percent']==70 and s['duration_law']=='clipped_length':
            q=s['start_observations']['tie'];print(s['budget'],s['queue'],q['requests'],q['all_survive'],q['none_survive'])
