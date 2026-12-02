"""Count real question identities and exact anchor-slice recurrence with verified causal origins."""
from collections import Counter
from itertools import groupby

from analysis.kv_cache_residency import COMPONENTS,digest,read
from analysis.kv_overnight_screen import OUT,PRIVATE,atomic_json
from analysis.kv_overnight_trace_controls import quantiles
from analysis.kv_rag_resident_changes import State,FILES,SOURCE,request
from analysis.ragpulse_history_replay import read_records


def roles(record,lengths):
    parts=[(k,lengths[k]) for role in COMPONENTS for k in record['hash_ids'][role] if lengths[k]]
    question=tuple(k for k in record['hash_ids']['user_input'] if lengths[k])
    n=sum(lengths[k] for k in question);remaining=32;tail=[]
    for k,size in reversed(parts):
        take=min(remaining,size);tail.append((k,size-take,take));remaining-=take
        if remaining==0:break
    return (question,tuple(reversed(tail)),n)


class Audited(State):
    def __init__(self,b,p,known):
        self.known=known;self.a=Counter();self.ages=[];self.size_groups={}
        super().__init__(b,p,self.observe_question)

    def observe_question(self,r,eligible):
        chosen=min(eligible,key=lambda t:(-r.passages[t[0]][1],t[0]))
        now,tail,n=self.known[r.full.prompt];_,a,b=chosen;self.a['eligible']+=1
        def prior(rec):return self.known[rec[1][0]]
        question=[bool(now) and now==prior(rec)[0] for rec in (a,b)]
        anchors=[tail==prior(rec)[1] for rec in (a,b)]
        self.a['question_matches_'+str(sum(question))]+=1
        self.a['anchor_matches_'+str(sum(anchors))]+=1
        self.a['nonempty_current']+=bool(now)
        self.a['two_nonempty_previous']+=all(bool(prior(rec)[0]) for rec in (a,b))
        self.a['both_previous_and_current_nonempty']+=bool(now) and all(bool(prior(rec)[0]) for rec in (a,b))
        self.a['only_one_question_match']+=sum(question)==1
        self.a['question_match_same_session']+=any(ok and rec[1][1]==r.session for rec,ok in zip((a,b),question))
        self.a['any_passage_question_match']+=bool(now) and any(now==prior(rec)[0] for _,left,right in eligible for rec in (left,right))
        self.a['user_anchor_tokens']+=min(32,n);self.a['anchor_tokens']+=sum(s for _,_,s in tail)
        size='none' if n==0 else 'partial' if n<32 else 'full'
        arm=self.size_groups.setdefault(size,Counter());arm['arrivals']+=1;arm['any_anchor_match']+=any(anchors);arm['any_question_match']+=any(question)
        for rec in (a,b):
            assert len(rec)==5 and rec[4]<self.timestamp
            self.ages.append(self.timestamp-rec[4])

    def complete(self,r,action):
        dw,w,hit,seen=action
        super().complete(r,action)
        if seen and not hit:
            for k,g in seen.items():
                if self.origins[w].get(k) is g:
                    assert g[1]==(r.full.prompt,r.session)
                    if len(g)==4:g.append(self.timestamp)
                    else:g[4]=self.timestamp


def run():
    lengths={}
    for name in FILES.values():
        rows=read_records(PRIVATE/'rag'/(name+'.jsonl'));key=next(k for k in rows[0] if k!='token_length')
        lengths.update({r[key]:r['token_length'] for r in rows})
    known={};states=[Audited(b,p,known) for b in (16384,65536) for p in ('round_robin','affinity')]
    turn=0
    for t,rows in groupby(read_records(SOURCE),key=lambda x:int(x['timestamp'])):
        pending=[]
        for row in rows:
            r=request(row,lengths);v=roles(row,lengths)
            if r.full.prompt in known:assert known[r.full.prompt]==v
            known[r.full.prompt]=v
            for s in states:s.timestamp=t
            pending.append((r,[s.dispatch(r,turn) for s in states]));turn+=1
        for r,acts in pending:
            for s,act in zip(states,acts):s.complete(r,act)
    results=[];controls=read(OUT/'rag-residency.json')['runs']
    for s in states:
        expected=next(c for c in controls if c['budget']==s.budget and c['placement']==s.place)
        assert s.a['eligible']==expected['counts']['changed_2']==sum(s.a['question_matches_'+str(i)] for i in range(3))
        results.append(dict(budget=s.budget,placement=s.place,counts=s.a,question_length_groups=s.size_groups,
                       history_age_released_units=quantiles(s.ages)))
    return dict(protocol=digest(OUT/'question-coverage-protocol.md'),source=digest(SOURCE),arrivals=turn,runs=results)


if __name__=='__main__':
    d=run();atomic_json(OUT/'question-coverage.json',d)
    print([r['counts'] for r in d['runs']])
