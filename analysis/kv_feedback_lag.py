"""Replay natural admissions with delayed, generation-checked verifier feedback."""
from collections import Counter, deque
from itertools import groupby

from analysis.kv_cache_residency import digest, read
from analysis.kv_overnight_screen import OUT, PRIVATE, atomic_json
from analysis.kv_rag_resident_changes import FILES, SOURCE, State, read_records, request


MODES = ('history_only', 'full_completion')
LAGS = (0, 2, 8, 32)


class LaggedState(State):
    def __init__(self, budget, placement, lag, mode):
        super().__init__(budget, placement, self.qualify)
        self.lag = lag
        self.mode = mode
        self.pending = deque()
        self.eligible = set()
        self.progress = Counter()
        self.ordinal = -1

    def qualify(self, req, pairs):
        assert pairs and self.ordinal not in self.eligible
        self.eligible.add(self.ordinal)

    def enqueue(self, item):
        self.pending.append((self.ordinal + 1 + self.lag, self.ordinal, item))
        self.progress['enqueued'] += 1

    def publish_observation(self, worker, key, generation, observation):
        if self.mode == 'history_only':
            self.enqueue((worker, key, generation, observation))
        else:
            super().publish_observation(worker, key, generation, observation)

    def submit_completion(self, req, action, ordinal):
        self.ordinal = ordinal
        if self.mode == 'full_completion':
            self.enqueue((req, action))
        else:
            self.complete(req, action)

    def release(self, dispatched):
        while self.pending and self.pending[0][0] <= dispatched:
            ready, source, item = self.pending.popleft()
            assert source < dispatched and ready == source + 1 + self.lag
            if self.mode == 'full_completion':
                self.complete(*item)
                self.progress['published'] += 1
            else:
                worker, key, generation, observation = item
                if self.origins[worker].get(key) is generation:
                    super().publish_observation(worker,key,generation,observation)
                    self.progress['published'] += 1
                else:
                    self.progress['generation_expired'] += 1


def source_lengths(source):
    lengths={}
    for name in FILES.values():
        path=PRIVATE/'rag'/(name+'.jsonl')
        assert source['dictionaries'][path.name] == digest(path)
        records=read_records(path)
        field=next(k for k in records[0] if k!='token_length')
        for record in records:
            key=record[field]
            assert key not in lengths
            lengths[key]=record['token_length']
    return lengths


def replay_states(states, lengths):
    arrival=0
    for _,group in groupby(read_records(SOURCE),key=lambda record:int(record['timestamp'])):
        for s in states:
            s.release(arrival)
        batch=[]
        for record in group:
            req=request(record,lengths)
            actions=[]
            for s in states:
                s.ordinal=arrival
                actions.append(s.dispatch(req,arrival))
            batch.append((arrival,req,actions))
            arrival+=1
        for i,req,actions in batch:
            for s,action in zip(states,actions,strict=True):
                s.submit_completion(req,action,i)
    return arrival


def run():
    source = read(OUT/'rag-residency.json')
    assert source['trace'] == digest(SOURCE)
    lengths=source_lengths(source)
    states = [LaggedState(b,place,lag,mode) for b in (16384,65536) for place in ('round_robin','affinity')
              for lag in LAGS for mode in MODES]
    arrival=replay_states(states,lengths)
    assert arrival==34987
    baseline={}
    for b in (16384,65536):
        for placement in ('round_robin','affinity'):
            matches=[s for s in states if (s.budget,s.place,s.lag)==(b,placement,0)]
            a,c=matches
            recorded=next(r for r in source['runs'] if (r['budget'],r['placement'])==(b,placement))
            assert a.eligible==c.eligible and len(a.eligible)==recorded['counts']['changed_2']
            baseline[b,placement]=a.eligible
    runs=[]
    for s in states:
        before=baseline[s.budget,s.place]
        pending=len(s.pending)
        s.release(arrival+max(LAGS)+1)
        assert not s.pending and s.progress['enqueued']==s.progress['published']+s.progress['generation_expired']
        assert len(s.eligible)==s.count['changed_2']
        runs.append(dict(mode=s.mode, budget=s.budget, placement=s.place, lag=s.lag,
                         both=len(s.eligible & before), baseline_only=len(before-s.eligible),
                         delayed_only=len(s.eligible-before), eligible=len(s.eligible),
                         fraction=len(s.eligible)/arrival, passages=len(s.chunks),
                         pending_at_end=pending, publication=dict(s.progress),
                         stale_on_completion=s.count['stale_completion'],
                         qualified_ordinals=sorted(s.eligible)))
    return dict(protocol=digest(OUT/'feedback-lag-protocol.md'),reference=digest(OUT/'rag-residency.json'),
                trace=source['trace'],arrivals=arrival,conditions=runs)


if __name__=='__main__':
    result=run()
    atomic_json(OUT/'feedback-lag-results.json',result)
    for r in result['conditions']:
        print(r['budget'],r['placement'],r['mode'],r['lag'],r['eligible'],r['baseline_only'],r['delayed_only'])
