"""Audit source identities and prospective multi-passage coverage on stateful queue paths."""
from collections import Counter
from itertools import combinations
from analysis.kv_cache_residency import digest, read
from analysis.kv_feedback_lag import source_lengths
from analysis.kv_joint_opportunity import Online, weights
from analysis.kv_overnight_screen import OUT, atomic_json, fingerprint
from analysis.kv_rag_resident_changes import SOURCE, read_records, request


def same_sources(actual, locked):
    if set(actual) != set(locked):
        return False
    for perm in (('A','A2','B','B2'), ('B','B2','A','A2')):
        if all(tuple(locked[k][role] for role in perm) == a for k,a in actual.items()):
            return True
    return False


def independent_roster(candidates):
    used_sessions, used_passages, chosen = set(), set(), []
    for _, ordinal, sid, p, q in sorted(candidates):
        if sid in used_sessions or p in used_passages or q in used_passages:
            continue
        used_sessions.add(sid)
        used_passages.update((p,q))
        chosen.append(dict(ordinal=ordinal,session=sid,focal=[p,q]))
    return chosen


class Audit(Online):
    def __init__(self, *common, catalog, staged, old_sessions):
        super().__init__(*common)
        self.catalog = catalog
        self.staged = staged
        self.old_sessions = old_sessions
        self.audit = Counter()
        self.examples = []
        self.trace = []

    def choose_local(self, turn, local, sizes):
        self.i, self.coverage = turn, sizes
        self.captured = {}
        return super().choose_local(turn, local, sizes)

    def opportunity(self, req, pairs):
        super().opportunity(req,pairs)
        for k,a,b in pairs:
            sources = (a[3],a[1][0],b[3],b[1][0])
            views = (req.full.prompt,*sources)
            n = req.passages[k][1]
            if req.passages[k][0] < req.full.length-32:
                self.captured[k] = (sources, all(self.catalog[v][1][k]+n <= self.catalog[v][0]-32 for v in views),
                                    all(self.catalog[v][0] <= 6144 for v in views))

    def dispatch(self, req, ordinal):
        action = super().dispatch(req,ordinal)
        d = self.captured
        if ordinal in self.staged:
            s = self.staged[ordinal]
            assert s['session'] == fingerprint(req.session)
            locked = {r['passage']:r['sources'] for r in s['spans']}
            assert all(v['Z'] == req.full.prompt.hex() for v in locked.values())
            focal = set(locked) <= set(d)
            full = focal and all(d[k][1] for k in locked)
            exact = full and same_sources({k:tuple(v.hex() for v in d[k][0]) for k in locked}, locked)
            self.trace.append(dict(ordinal=ordinal, tied=self.current_tie, focal=focal, full=full, exact=exact,
                                   tied_full=full and self.current_tie, tied_exact=exact and self.current_tie))
        if self.current_tie and len(d)>=2:
            self.audit['multiple_at_tie'] += 1
            if self.coverage[0] == self.coverage[1]:
                self.audit['equal_raw_coverage'] += 1
                eligible = [k for k,(_,full,bounded) in d.items() if full and bounded]
                if 3072<=req.full.length<=6144 and len(eligible)>=2:
                    self.audit['bounded_full_event'] += 1
                    sid = fingerprint(req.session)
                    if sid not in self.old_sessions:
                        self.audit['new_session_event'] += 1
                        for p,q in combinations(sorted(eligible),2):
                            self.examples.append((fingerprint('online-disjoint-v1',ordinal,p,q),ordinal,sid,p,q))
        return action

    def report(self, span, n, reference):
        proof = super().result(span,n)
        assert len(self.trace) == 24
        if reference is not None:
            assert proof == reference
        assert self.audit['multiple_at_tie'] == proof['totals']['joint_multiple']
        roster = independent_roster(self.examples)
        assert len({r['ordinal'] for r in roster}) == len(roster)
        return dict(budget=self.budget,queue=self.rule,load_percent=self.offered,event_sha256=proof['event_sha256'],
                    all_arrivals=n,staged_overlap={k:sum(r[k] for r in self.trace) for k in self.trace[0] if k!='ordinal'},
                    staged=self.trace,window={k:self.audit[k] for k in ('multiple_at_tie','equal_raw_coverage','bounded_full_event','new_session_event')},
                    available_pairs=len(self.examples),greedy_roster=roster)


def run():
    published=read(OUT/'multi-passage-cohort.json')
    staged={r['ordinal']:r for r in published['rows']}
    seen={r['session'] for r in published['rows']}
    for src in ('rag-transfer','transport','row-history','capacity-transfer'):
        seen.update(r['session_sha256'] for r in read(OUT/(src+'-cohort.json'))['rows'])
    previous=read(OUT/'joint-opportunity-results.json')
    refs={(c['budget'],c['queue'],c['load_percent']):c for c in previous['conditions'] if c['duration_law']=='clipped_length'}
    source=read(OUT/'rag-residency.json');assert digest(SOURCE)==source['trace']
    traces=read_records(SOURCE);lengths=source_lengths(source)
    work=weights(traces,lengths)['clipped_length'];scale=100*sum(work)
    ts=[int(r['timestamp']) for r in traces];span=ts[-1]-ts[0]
    catalog={}
    states={(b,q,p):Audit(b,q,'clipped_length',p,scale,2*p*span,catalog=catalog,staged=staged,old_sessions=seen)
            for b,q,p in refs}
    for i,raw in enumerate(traces):
        r=request(raw,lengths)
        value=(r.full.length,{k:a for k,(a,_,_) in r.passages.items()})
        assert catalog.setdefault(r.full.prompt,value)==value
        for s in states.values():s.arrive(r,i,ts[i]-ts[0],work[i])
    return dict(protocol=digest(OUT/'multi-passage-online-protocol.md'),cohort=digest(OUT/'multi-passage-cohort.json'),
                source=digest(OUT/'joint-opportunity-results.json'),
                conditions=[s.report(span,len(traces),refs[k]) for k,s in states.items()])


if __name__=='__main__':
    out=run();atomic_json(OUT/'multi-passage-online-results.json',out)
    for c in out['conditions']:
        print(c['budget'],c['queue'],c['load_percent'],c['window'],len(c['greedy_roster']),c['staged_overlap'],flush=True)
