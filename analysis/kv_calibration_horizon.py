"""Count future eligible requests within actual lifetimes of two jointly resident origins."""
from bisect import bisect_right
from collections import Counter, defaultdict
from itertools import groupby
from statistics import mean,median
import numpy as np
from analysis.kv_cache_residency import read,digest
from analysis.kv_overnight_screen import OUT,PRIVATE,atomic_json
from analysis.kv_rag_resident_changes import FILES,SOURCE,State,request
from analysis.ragpulse_history_replay import read_records


class PairLifetime(State):
    def __init__(self,budget,place):
        self.serial=0;self.primary=defaultdict(list);self.any_pair=defaultdict(list);super().__init__(budget,place,self.note)

    def complete(self,r,action):
        super().complete(r,action);worker=action[1]
        for k in r.passages:
            gen=self.origins[worker].get(k)
            if gen is not None and len(gen)==4:
                self.serial+=1;gen.append(self.serial)

    def note(self,r,eligible):
        longest=min(eligible,key=lambda t:(-r.passages[t[0]][1],t[0]))[0]
        for k,a,b in eligible:
            key=(k,a[4],b[4]);assert a[4]!=b[4]
            self.any_pair[key].append(self.now)
            if k==longest:self.primary[key].append(self.now)


def horizon(streams,trigger):
    counts=[]
    for times in streams.values():
        assert times==sorted(times)
        if len(times)>=trigger:
            counts.append(len(times)-bisect_right(times,times[trigger-1]))
    return dict(calibrations=len(counts),future_uses=sum(counts),mean=mean(counts) if counts else None,
                median=median(counts) if counts else None,p95=float(np.quantile(counts,.95)) if counts else None,
                maximum=max(counts,default=0),at_least={str(k):sum(n>=k for n in counts) for k in (1,4,16,64,256,1024)},
                histogram=dict(sorted(Counter(counts).items())))


def run():
    lengths={}
    for f in FILES.values():
        records=read_records(PRIVATE/'rag'/(f+'.jsonl'));key=next(k for k in records[0] if k!='token_length')
        lengths.update({r[key]:r['token_length'] for r in records})
    states=[PairLifetime(b,p) for b in (16384,65536) for p in ('round_robin','affinity')];n=0
    for tick,rows in groupby(read_records(SOURCE),key=lambda r:int(r['timestamp'])):
        for s in states:s.now=tick
        queued=[]
        for row in rows:
            r=request(row,lengths);queued.append((r,[s.dispatch(r,n) for s in states]));n+=1
        for r,actions in queued:
            for s,a in zip(states,actions):s.complete(r,a)
    out=[];controls=read(OUT/'rag-residency.json')['runs']
    for s in states:
        baseline=next(x for x in controls if x['budget']==s.budget and x['placement']==s.place)
        assert sum(map(len,s.primary.values()))==baseline['counts']['changed_2']
        item=dict(budget=s.budget,placement=s.place)
        for name,collection in [('longest',s.primary),('all_passages',s.any_pair)]:
            item[name]=dict(eligible_occurrences=sum(map(len,collection.values())),triggers={str(j):horizon(collection,j) for j in (1,2,4)})
        out.append(item)
    return dict(protocol=digest(OUT/'calibration-horizon-protocol.md'),source=digest(SOURCE),arrivals=n,studies=out)


if __name__=='__main__':
    d=run();atomic_json(OUT/'calibration-horizon-results.json',d)
    for s in d['studies']:
        print(s['budget'],s['placement'],[(k,v['calibrations'],v['mean'],v['p95'],v['maximum']) for k,v in s['longest']['triggers'].items()])
