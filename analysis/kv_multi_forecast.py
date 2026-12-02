"""Sensitivity of dynamically reachable multi-passage inputs to uncertain job durations."""
from collections import Counter, deque
import numpy as np

from analysis.kv_cache_residency import digest, preferred, read
from analysis.kv_feedback_lag import source_lengths
from analysis.kv_joint_opportunity import weights
from analysis.kv_measured_queue import inputs
from analysis.kv_multi_online import Audit
from analysis.kv_overnight_screen import OUT, atomic_json, fingerprint
from analysis.kv_rag_resident_changes import SOURCE, read_records, request
from analysis.kv_remaining_queue import remaining


def residuals():
    ids, measured, _ = inputs()
    lengths = np.array([r['n'] for r in read(OUT/'physical-swap-device-0.json')['rows']]) / 1000.
    ratios = {}
    for fold in read(OUT/'queued-repair-results.json')['folds']:
        linear, quadratic = fold['coefficients']['shape']
        for uid in fold['heldout']:
            i = ids.index(uid)
            predicted = max(1., linear * lengths[i] + quadratic * lengths[i]**2)
            assert uid not in ratios
            ratios[uid] = float(measured[i].mean() / predicted)
    assert set(ratios) == set(ids)
    return [ratios[k] for k in sorted(ratios)]


class Progress(Audit):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.running_from = [0,0]
        self.forecasts = [deque(),deque()]
        self.last_worker = None

    def choose_local(self, turn, local, sizes):
        self.i, self.coverage, self.captured = turn, sizes, {}
        idle = [not q for q in self.forecasts]
        assert idle == [n == 0 for n in self.outstanding]
        self.current_idle = all(idle)
        if idle[0] != idle[1]:
            self.current_tie = False
            self.last_worker = int(idle[1])
        else:
            debt = [remaining(q, begin, self.now, 'tokens') for q,begin in zip(self.forecasts,self.running_from)]
            self.current_tie = debt[0] == debt[1]
            self.last_worker = preferred(list(zip(local,sizes)),turn%2) if self.current_tie else int(debt[0]>debt[1])
        return self.last_worker

    def on_completion(self, stop, ordinal, worker):
        self.forecasts[worker].popleft()
        self.running_from[worker] = stop

    def arrive_forecast(self, req, ordinal, timestamp, duration, forecast):
        super().arrive(req,ordinal,timestamp,duration)
        w=self.last_worker
        if not self.forecasts[w]:
            self.running_from[w]=self.now
        self.forecasts[w].append(forecast*self.work_scale)
        assert list(map(len,self.forecasts)) == self.outstanding


def run():
    published=read(OUT/'multi-passage-cohort.json')
    staged={r['ordinal']:r for r in published['rows']}
    seen={r['session'] for r in published['rows']}
    for src in ('rag-transfer','transport','row-history','capacity-transfer'):
        seen.update(r['session_sha256'] for r in read(OUT/(src+'-cohort.json'))['rows'])
    base_refs={(c['budget'],c['load_percent']):c for c in read(OUT/'joint-opportunity-results.json')['conditions']
               if c['duration_law']=='clipped_length' and c['queue']=='remaining'}
    ratios=residuals()
    raw=read_records(SOURCE);lengths=source_lengths(read(OUT/'rag-residency.json'))
    base=weights(raw,lengths)['clipped_length']
    ts=[int(r['timestamp']) for r in raw];span=ts[-1]-ts[0]
    # The future changes in cache contents cannot affect these constructed request durations.
    markers=[fingerprint(row['hash_ids']) for row in raw]
    runs=[(0,'identity',base)]
    for seed in (735103,735109):
        actual=[round(n*ratios[int(fingerprint('forecast-residual-v1',seed,h),16)%len(ratios)]) for n,h in zip(base,markers,strict=True)]
        for policy in ('known','length_only'):
            runs.append((seed,policy,actual))
    catalog={};states=[]
    for seed,policy,actual in runs:
        for load in (25,70,95):
            state=Progress(65536,'remaining','clipped_length',load,100*sum(actual),2*load*span,
                           catalog=catalog,staged=staged,old_sessions=seen)
            states.append((seed,policy,state,actual))
    for i,row in enumerate(raw):
        req=request(row,lengths)
        v=(req.full.length,{k:s for k,(s,_,_) in req.passages.items()})
        assert catalog.setdefault(req.full.prompt,v)==v
        for _,policy,state,actual in states:
            state.arrive_forecast(req,i,ts[i]-ts[0],actual[i],base[i] if policy=='length_only' else actual[i])
    records=[]
    for seed,policy,state,actual in states:
        ref=base_refs[(65536,state.offered)] if policy=='identity' else None
        summary=state.report(span,len(raw),ref)
        totals=sum(state.window.values(),Counter())
        assert not any(state.forecasts)
        summary.update(seed=seed,forecast=policy,units=sum(actual),joint=totals['joint'],
                       joint_busy=totals['joint_busy'],joint_idle=totals['joint_idle'])
        records.append(summary)
    return dict(protocol=digest(OUT/'multi-passage-forecast-error-protocol.md'),
                physical=digest(OUT/'physical-swap-result.json'),fits=digest(OUT/'queued-repair-results.json'),
                replay=digest(OUT/'multi-passage-online-results.json'),ratios=ratios,conditions=records)


if __name__=='__main__':
    d=run();atomic_json(OUT/'multi-passage-forecast-error-results.json',d)
    print('physical service-to-forecast ratios',min(d['ratios']),max(d['ratios']))
    for r in d['conditions']:
        print(r['load_percent'],r['seed'],r['forecast'],r['joint'],r['joint_busy'],r['window']['bounded_full_event'],len(r['greedy_roster']))
