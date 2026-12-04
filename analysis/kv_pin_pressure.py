"""Exact observer-only storage for retaining displaced, already promised cache generations."""
from pathlib import Path

from analysis.kv_cache_residency import digest, read
from analysis.kv_feedback_lag import source_lengths
from analysis.kv_joint_opportunity import Online,weights
from analysis.kv_overnight_screen import OUT,atomic_json
from analysis.kv_rag_resident_changes import SOURCE,read_records,request


class Ledger:
    def __init__(self):
        self.held=[{},{}];self.jobs={};self.refs=0;self.t=0
        self.extra=[0,0];self.area=[0,0];self.peak=[0,0];self.pair_peak=0
        self.busy_time=0;self.arrival_overflow=0;self.max_live_refs=0

    def reserve(self,i,w,entries):
        assert i not in self.jobs
        ids=[]
        for key,generation in entries:
            h=id(generation)
            item=self.held[w].setdefault(h,[key,generation,0])
            assert item[1] is generation and item[0]==key and h not in ids
            item[2]+=1;self.refs+=1;ids.append(h)
        self.jobs[i]=(w,ids)
        self.max_live_refs=max(self.max_live_refs,self.refs)

    def finish(self,i,w):
        if i not in self.jobs:return
        rank,ids=self.jobs.pop(i);assert w==rank
        for h in ids:
            value=self.held[w][h];value[2]-=1;self.refs-=1
            if value[2]==0:del self.held[w][h]

    def sample(self,t,cache,arrival):
        assert t>=self.t
        delta=t-self.t
        for w in (0,1):self.area[w]+=delta*self.extra[w]
        self.busy_time+=delta*int(any(self.extra));self.t=t
        self.extra=[sum(g[2] for key,g,refcount in self.held[w].values() if cache[w].get(key) is not g) for w in (0,1)]
        for w in (0,1):self.peak[w]=max(self.peak[w],self.extra[w])
        self.pair_peak=max(self.pair_peak,sum(self.extra))
        self.arrival_overflow+=int(arrival and any(self.extra))

    def stats(self,bytes_per_row):
        assert not self.jobs and not any(self.held) and self.refs==0 and not any(self.extra) and self.t>0
        return dict(peak_extra_rows_by_worker=self.peak,peak_extra_mib_by_worker=[n*bytes_per_row/2**20 for n in self.peak],
                    peak_simultaneous_pair_rows=self.pair_peak,peak_simultaneous_pair_mib=self.pair_peak*bytes_per_row/2**20,
                    time_average_extra_rows_by_worker=[a/self.t for a in self.area],time_any_extra_fraction=self.busy_time/self.t,
                    arrivals_with_extra_storage=self.arrival_overflow,peak_reference_count=self.max_live_refs)


class Reservation(Online):
    def __init__(self,*args):
        super().__init__(*args);self.books=[Ledger(),Ledger()];self.generations=[]

    def opportunity(self,r,pairs):
        super().opportunity(r,pairs)
        self.generations=[(k,a,b) for k,a,b in pairs if r.passages[k][0]<r.full.length-32]

    def sample(self,t,arrival=False):
        for b in self.books:b.sample(t,self.origins,arrival)
        assert all(a>=b for a,b in zip(self.books[0].extra,self.books[1].extra))

    def dispatch(self,r,i):
        self.generations=[];action=super().dispatch(r,i);w=action[1]
        if self.generations:
            entries=[(key,b if w else a) for key,a,b in self.generations]
            self.books[0].reserve(i,w,entries)
            if self.current_tie:self.books[1].reserve(i,w,entries)
        self.sample(self.now,arrival=True)
        return action

    def on_completion(self,stop,ordinal,worker):
        for b in self.books:b.finish(ordinal,worker)
        self.sample(stop)


def run():
    reference=read(OUT/'joint-opportunity-results.json')
    traces=read_records(SOURCE);lengths=source_lengths(read(OUT/'rag-residency.json'))
    workloads=weights(traces,lengths)['clipped_length']
    timestamps=[int(r['timestamp']) for r in traces];span=timestamps[-1]-timestamps[0]
    states=[Reservation(b,q,'clipped_length',70,100*sum(workloads),140*span)
            for b in (16384,65536) for q in ('count','remaining')]
    for i,raw in enumerate(traces):
        r=request(raw,lengths)
        for s in states:s.arrive(r,i,timestamps[i]-timestamps[0],workloads[i])
    cfg=Path('../kv-e1-inputs/config.json');config=read(cfg)
    assert config['model_type']=='qwen3' and config['torch_dtype']=='bfloat16'
    bytes_per_row=(2*2*(config['num_hidden_layers']-5)+4)*config['num_key_value_heads']*config['head_dim']
    out=[]
    for s in states:
        proof=s.result(span,len(traces))
        prev=next(c for c in reference['conditions'] if all(proof[k]==c[k] for k in ('budget','duration_law','load_percent','queue')))
        assert proof==prev
        out.append(dict(budget=s.budget,queue=s.rule,event_sha256=proof['event_sha256'],
                        all_eligible=s.books[0].stats(bytes_per_row),tie_only=s.books[1].stats(bytes_per_row)))
    return dict(protocol=digest(OUT/'pin-pressure-protocol.md'),reference=digest(OUT/'joint-opportunity-results.json'),
                config=digest(cfg),bytes_per_extra_row=bytes_per_row,arrivals=len(traces),conditions=out)


if __name__=='__main__':
    d=run();atomic_json(OUT/'pin-pressure-results.json',d)
    for r in d['conditions']:
        print(r['budget'],r['queue'],[(k,r[k]['peak_simultaneous_pair_rows'],round(r[k]['time_any_extra_fraction'],3))
                                     for k in ('all_eligible','tie_only')])
