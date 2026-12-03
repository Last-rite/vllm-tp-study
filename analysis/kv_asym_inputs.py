"""Census of naturally reachable asymmetric cache encodings, with structural dominance bounds."""
from collections import Counter
from pathlib import Path
from analysis.kv_cache_residency import digest,read,BLOCK
from analysis.kv_feedback_lag import source_lengths
from analysis.kv_joint_opportunity import Online,weights
from analysis.kv_overnight_screen import OUT,PRIVATE,atomic_json,fingerprint
from analysis.kv_rag_resident_changes import SOURCE,request,read_records
from analysis.kv_trace_census import renderer

PROTO=OUT/'asymmetric-cache-protocol.md'
COHORT=OUT/'asymmetric-cache-cohort.json'
ROOT=PRIVATE/'asymmetric-cache'


class Audit(Online):
    def __init__(self,*args,catalog):
        super().__init__(*args);self.catalog=catalog;self.events_seen=[];self.controls={};self.funnel=Counter()
    def choose_local(self,i,local,sizes):
        self.local_counts=local;return super().choose_local(i,local,sizes)
    def dispatch(self,r,i):
        action=super().dispatch(r,i);dw,ref,hit,slots=action;f=self.funnel;f['arrivals']+=1
        if not self.current_tie:return action
        f['queue_ties']+=1
        if self.local_counts[0]!=self.local_counts[1] or not 3072<=r.full.length<=6144:return action
        f['equal_prefix_bounded_target']+=1
        common=max(*self.local_counts,*(d.match(r.full) for d in self.dense))*BLOCK
        fixed=[0,0];raw=[0,0];unknown=[];cancel=0;warm=0;bounded=True
        for k,(pos,n,current) in r.passages.items():
            ends=pos+n
            if ends<=common or pos>=r.full.length-32:continue
            replicas=[self.origins[w].get(k) for w in (0,1)]
            if not any(replicas):continue
            if pos<common or ends>r.full.length-32:
                f['overlap_excluded']+=1;return action
            for w,rec in enumerate(replicas):
                if rec is not None:raw[w]+=n
            if all(replicas) and replicas[0][0]==replicas[1][0]:
                cancel+=n;continue
            for w,rec in enumerate(replicas):
                if rec is None:continue
                origin=rec[3];prior=rec[1][0] if rec[1] else None;target=r.full.prompt
                def visible(h):
                    size,parts,offsets=self.catalog[h]
                    return size<=6144 and offsets[k]+n<=size-32
                if rec[0]==current:
                    fixed[w]+=n
                    if visible(origin) and origin!=target:
                        item=(k,origin.hex(),target.hex());self.controls.setdefault(fingerprint('asym-exact',item),item)
                    continue
                if not visible(origin) or (prior and not visible(prior)):bounded=False
                warm+=prior is not None
                unknown.append(dict(w=w,k=k,n=n,origin=origin.hex(),prior=prior.hex() if prior else None,target=target.hex()))
        if not any(raw):return action
        f['some_candidate_rows']+=1
        sizes=[sum(s['n'] for s in unknown if s['w']==w) for w in (0,1)]
        if fixed[0]>=fixed[1]+sizes[1] or fixed[1]>=fixed[0]+sizes[0]:
            f['structurally_dominated']+=1;return action
        f['structurally_ambiguous']+=1
        if not warm:return action
        f['some_history']+=1
        if not bounded:return action
        a,b=raw
        if a==b:group='equal'
        elif 10*abs(a-b)<=max(a,b):group='close'
        else:group='wide'
        f['eligible_'+group]+=1
        self.events_seen.append(dict(ordinal=i,session=fingerprint(r.session),slots=unknown,fixed=fixed,raw=raw,cancelled=cancel,
                                     group=group,ref=ref,warm=warm,prompt_length=r.full.length))
        return action


def make():
    src=read(OUT/'rag-residency.json');lengths=source_lengths(src);assert digest(SOURCE)==src['trace']
    records=read_records(SOURCE);ts=[int(r['timestamp']) for r in records];span=ts[-1]-ts[0];ww=weights(records,lengths)['clipped_length']
    catalog={};states=[Audit(65536,'remaining','clipped_length',p,100*sum(ww),2*p*span,catalog=catalog) for p in (25,70)]
    for i,raw in enumerate(records):
        r=request(raw,lengths);parts=[k for ks in raw['hash_ids'].values() for k in ks if lengths[k]>0]
        catalog[r.full.prompt]=(r.full.length,parts,{k:a for k,(a,n,h) in r.passages.items()})
        for c in states:c.arrive(r,i,ts[i]-ts[0],ww[i])
    refs=read(OUT/'trace-census-cohort.json')['groups'];groups={};required=set();controls={}
    for c in states:
        done=c.result(span,len(records));assert done['event_sha256']==refs[str(c.offered)]['path']
        samples={}
        for label in ('equal','close','wide'):
            pool=[e for e in c.events_seen if e['group']==label]
            sub=sorted(pool,key=lambda r:fingerprint('asym-sample-v1',c.offered,label,r['ordinal']))[:40]
            for e in sub:
                for v in e['slots']:
                    required.update(h for h in (v['origin'],v['prior'],v['target']) if h)
            samples[label]=dict(n=len(pool),inclusion=len(sub)/len(pool) if pool else None,rows=sub)
        groups[str(c.offered)]=dict(path=done['event_sha256'],funnel=dict(c.funnel),samples=samples)
        controls.update(c.controls)
    ctrl=[controls[k] for k in sorted(controls)[:12]]
    for k,o,z in ctrl:required.update((o,z))
    slim={k.hex():v for k,v in catalog.items() if k.hex() in required};title,component,doc=renderer(slim,lengths)
    views={};public={}
    def put(k,h):
        key=fingerprint('asym-view-v1',k,h);v=dict(tokens=doc(h),start=slim[h][2][k]);n=lengths[k]
        assert v['tokens'][v['start']:v['start']+n]==component(k)
        views[key]=v;public[key]=dict(k=k,n=n,h=h,title=title(k))
        return key
    for g in groups.values():
        for d in g['samples'].values():
            for e in d['rows']:
                for s in e['slots']:
                    for name in ('origin','prior','target'):
                        if s[name]:s[name]=put(s['k'],s[name])
    ctrl=[dict(k=k,n=lengths[k],origin=put(k,o),target=put(k,z)) for k,o,z in ctrl]
    for v in ctrl:
        a=views[v['origin']];b=views[v['target']];n=v['n']
        assert a['tokens'][:a['start']+n]==b['tokens'][:b['start']+n]
    ROOT.mkdir(exist_ok=True);path=ROOT/'views.json.gz';atomic_json(path,views)
    return dict(protocol=digest(PROTO),trace=digest(SOURCE),groups=groups,views=public,controls=ctrl,private=digest(path))


if __name__=='__main__':
    d=make();atomic_json(COHORT,d)
    for p,g in d['groups'].items():print(p,g['funnel'],{k:v['n'] for k,v in g['samples'].items()},flush=True)
