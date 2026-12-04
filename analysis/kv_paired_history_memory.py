"""Look for a genuinely shared previous verification across bounded, generation-local histories."""
from collections import Counter,defaultdict
from itertools import groupby
from analysis.kv_cache_residency import read,digest
from analysis.kv_overnight_screen import OUT,PRIVATE,atomic_json,fingerprint
from analysis.kv_rag_resident_changes import FILES,SOURCE,State,request
from analysis.ragpulse_history_replay import read_records

DEPTHS=(1,2,4,8,16)


def remember(records,prompt):
    if prompt in records:records.remove(prompt)
    records.insert(0,prompt);del records[DEPTHS[-1]:]


def intersections(left,right,incoming):
    a,b=set(left),set(right);return (a&b)-{incoming}, incoming in a or incoming in b


class HistoryPairs(State):
    def __init__(self,b,p,lookup,omit_p,omit_s):
        self.lookup=lookup;self.omit_p=omit_p;self.omit_s=omit_s;self.arrivals=0
        self.stats=defaultdict(Counter);self.unique=defaultdict(set);self.peak=Counter();self.by_worker=[{},{}]
        super().__init__(b,p,self.observe_history)

    def complete(self,r,action):
        _,w,hit,seen=action;super().complete(r,action)
        for k in r.passages:
            rec=self.origins[w].get(k)
            if rec is not None and len(rec)==4:rec.append([])
        if seen and not hit:
            for k,g in seen.items():
                if self.origins[w].get(k) is g:
                    remember(g[4],r.full.prompt);assert g[1][0]==g[4][0]
        lens=Counter(len(g[4]) for g in self.origins[w].values())
        for k in DEPTHS:
            self.by_worker[w][k]=sum(min(k,n)*v for n,v in lens.items())
            self.peak[k]=max(self.peak[k],self.by_worker[w][k]+self.by_worker[1-w].get(k,0))

    def supported(self,r,k,a,b,prior):
        if not 3072<=r.full.length<=6144 or k in self.omit_p or fingerprint(r.session) in self.omit_s:return False
        views=[self.lookup[x] for x in (r.full.prompt,a[3],b[3],prior)]
        return all(n<=6144 and parts[k][0]+parts[k][1]<=n-32 for n,parts in views)

    def observe_history(self,r,eligible):
        self.arrivals+=1;chosen=min(eligible,key=lambda t:(-r.passages[t[0]][1],t[0]))[0]
        for depth in DEPTHS:
            any_flags=Counter()
            for p,a,b in eligible:
                A=a[4][:depth];B=b[4][:depth];common,current=intersections(A,B,r.full.prompt)
                pref=lambda seq:{self.lookup[k][1][p][2] for k in seq if k!=r.full.prompt}
                same_pref=bool(pref(A)&pref(B));feasible=any(self.supported(r,p,a,b,k) for k in common)
                flags=dict(common=bool(common),shared_causal_prefix=same_pref,old_current=current,unused_domain=feasible)
                assert not common or same_pref
                for name,yes in flags.items():
                    any_flags[name]|=int(yes)
                    if yes:
                        self.unique[depth,'any',name,'p'].add(p);self.unique[depth,'any',name,'s'].add(r.session)
                        if p==chosen:self.unique[depth,'longest',name,'p'].add(p);self.unique[depth,'longest',name,'s'].add(r.session)
                if p==chosen:self.stats[depth,'longest'].update(flags)
            self.stats[depth,'any'].update(any_flags)

    def summary(self):
        out={}
        for k in DEPTHS:
            methods={}
            for method in ('longest','any'):
                methods[method]={tag:dict(arrivals=value,distinct_passages=len(self.unique[k,method,tag,'p']),
                         distinct_target_sessions=len(self.unique[k,method,tag,'s'])) for tag,value in self.stats[k,method].items()}
            out[str(k)]=dict(peak_host_entries=self.peak[k],peak_summary_bytes=64*self.peak[k],**methods)
        return dict(budget=self.budget,placement=self.place,eligible=self.arrivals,depth=out)


def run():
    lengths={};known={};used=[]
    for f in FILES.values():
        records=read_records(PRIVATE/'rag'/(f+'.jsonl'));key=next(k for k in records[0] if k!='token_length')
        lengths.update({r[key]:r['token_length'] for r in records})
    for tag in ('rag-transfer','transport','row-history','capacity-transfer'):used+=read(OUT/(tag+'-cohort.json'))['rows']
    om_p={r['passage'] for r in used};om_s={r['session_sha256'] for r in used};assert len(om_p)==len(om_s)==177
    states=[HistoryPairs(b,p,known,om_p,om_s) for b in (16384,65536) for p in ('round_robin','affinity')];n=0
    for _,rows in groupby(read_records(SOURCE),key=lambda r:int(r['timestamp'])):
        pending=[]
        for raw in rows:
            r=request(raw,lengths);known[r.full.prompt]=(r.full.length,r.passages)
            pending.append((r,[s.dispatch(r,n) for s in states]));n+=1
        for r,actions in pending:
            for s,a in zip(states,actions):s.complete(r,a)
    result=[s.summary() for s in states];ref=read(OUT/'comparable-histories-results.json')['natural']['arms']
    for a in result:
        expected=next(v for v in ref if (v['budget'],v['placement'])==(a['budget'],a['placement']))
        assert a['eligible']==expected['longest']['eligible']
        for x,y in [('longest','longest'),('any','any_qualifying')]:
            for variable,c in [('common','same_complete_prompt'),('shared_causal_prefix','same_prior_prefix_through_passage')]:
                assert a['depth']['1'][x][variable]['arrivals']==expected[y][c]
            vals=[a['depth'][str(k)][x]['common']['arrivals'] for k in DEPTHS];assert vals==sorted(vals)
    return dict(protocol=digest(OUT/'paired-history-memory-protocol.md'),source=digest(SOURCE),arrivals=n,previous_articles=len(om_p),runs=result)


if __name__=='__main__':
    d=run();atomic_json(OUT/'paired-history-memory-results.json',d)
    for s in d['runs']:
        print(s['budget'],s['placement'],[s['depth'][str(k)]['longest']['common']['arrivals'] for k in DEPTHS],s['depth']['16']['any']['unused_domain'])
