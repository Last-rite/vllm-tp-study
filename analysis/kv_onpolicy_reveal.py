"""Validate finished on-policy paths and reveal only the missed current alternatives after sealing."""
import argparse
from collections import defaultdict
from statistics import mean
import numpy as np
from analysis.kv_cache_residency import digest,read
from analysis.kv_feedback_lag import source_lengths
from analysis.kv_overnight_screen import OUT,atomic_json,fingerprint,private_rows
from analysis.kv_overnight_device import prepare_inputs,stage_dir
from analysis.kv_trace_census import COHORT,renderer
from analysis.kv_onpolicy import PROTO,TAU,key
from analysis.kv_rag_resident_changes import SOURCE,request,read_records

SEAL=OUT/'on-policy-final-paths.json'


def closed(panel):
    all_files=sorted(OUT.glob('path-'+panel+'[1-4]-replay.json'))
    done=[p for p in all_files if read(p)['closed']]
    if not done:
        # A bounded experiment still identifies every actual-history dispatch before its first unknown.
        done=[p for p in all_files if read(p).get('history_batch_capacity_reached')]
    assert len(done)>=2,'require an independent deterministic rerun with the same verified past outcomes'
    initial=read(done[-1]);assert read(done[-2])['rates']==initial['rates']
    for rate,g in initial['rates'].items():
        g['verified_arrivals']=min((r['ordinal'] for r in g['arms']['history']['rows'] if r['missing']),default=34987)
    return initial,done[-2:]


def seal():
    families={};files={};sources={}
    for panel in ('main','light'):
        result,reruns=closed(panel);files[panel]=[dict(file=p.name,sha256=digest(p)) for p in reruns]
        assert result['protocol']==digest(PROTO)
        for rate,group in result['rates'].items():
            families[rate]={}
            for arm in ('context','history'):
                entry=group['arms'][arm];rows=[r for r in entry['rows'] if r['ordinal']<group['verified_arrivals']];assert entry['completed']==34987
                for r in rows:
                    assert not r['missing'] and all(x<r['ordinal'] for x in r['prior_ordinals'])
                    for w in 'AB':
                        s=r['sources'];k=key(r['component'],s[w],s['Z']);sources[k]=dict(id=k,component=r['component'],origin=s[w],target=s['Z'],n=r['n'])
                families[rate][arm]=dict(path=entry['path'],routes=entry['routes'],decisions=len(rows),verified_arrivals=group['verified_arrivals'])
    payload=dict(protocol=digest(PROTO),files=files,arms=families,pairs=[sources[k] for k in sorted(sources)])
    if SEAL.exists():assert read(SEAL)==payload
    else:atomic_json(SEAL,payload)
    return payload


def known_current():
    c=read(COHORT);file=OUT/'census-device-reveal-scores.npz';receipt=read(OUT/'census-device-reveal-accounting.json');assert digest(file)==receipt['scores_sha256']
    counts={}
    with np.load(file) as f:
        for g in c['groups'].values():
            for e in g['rows']:
                for w in 'AB':
                    src=e['sources'];label=key(e['component'],src[w],src['Z']);n=int(np.count_nonzero(f[e['uid']+'/'+w]>TAU))
                    assert counts.setdefault(label,n)==n
    # Decisions are sealed. Older certified pair measurements on the same rendered documents
    # also identify a current alternative, regardless of which earlier study measured it.
    from analysis.kv_onpolicy import past_facts
    earlier,_=past_facts()
    for k,v in earlier.items():assert counts.setdefault(k,v)==v
    rc=OUT/'asym-device-reveal-accounting.json'
    if rc.exists():
        from analysis.kv_asym_policy import pair
        c=read(OUT/'asymmetric-cache-cohort.json');file=OUT/'asym-device-reveal-scores.npz';assert digest(file)==read(rc)['scores_sha256']
        with np.load(file) as f:
            for g in c['groups'].values():
                for sampled in g['samples'].values():
                    for e in sampled['rows']:
                        for slot in e['slots']:
                            src=c['views'][slot['origin']];tgt=c['views'][slot['target']]
                            k=key(slot['k'],src['h'],tgt['h'])
                            v=int(np.count_nonzero(f[pair(slot['origin'],slot['target'])+'/A']>TAU))
                            assert counts.setdefault(k,v)==v
    return counts


def stage():
    decisions=seal();already=known_current();wanted=[r for r in decisions['pairs'] if r['id'] not in already]
    fields={h for e in wanted for h in (e['origin'],e['target'])};lookup={};lengths=source_lengths(read(OUT/'rag-residency.json'))
    for raw in read_records(SOURCE):
        req=request(raw,lengths);h=req.full.prompt.hex()
        if h in fields:lookup[h]=(req.full.length,[k for ks in raw['hash_ids'].values() for k in ks if lengths[k]>0],{k:a for k,(a,_,_) in req.passages.items()})
    assert set(lookup)==fields;title,part,doc=renderer(lookup,lengths);tasks=[]
    for e in wanted:
        views={w:dict(tokens=doc(e[name]),start=lookup[e[name]][2][e['component']]) for w,name in [('A','origin'),('B','origin'),('Z','target')]}
        assert all(v['tokens'][v['start']:v['start']+e['n']]==part(e['component']) for v in views.values())
        tasks.append(dict(id=e['id'],length=e['n'],views=views))
    if tasks:prepare_inputs('reveal',tasks,'path-eval',digest(SEAL))
    print('total needed',len(decisions['pairs']),'new',len(wanted),flush=True)


def report():
    sealed=read(SEAL);counts=known_current();new={r['id'] for r in sealed['pairs']}-set(counts)
    new_sha=None
    if new:
        rc=read(OUT/'path-eval-device-reveal-accounting.json');path=OUT/'path-eval-device-reveal-scores.npz';assert digest(path)==rc['scores_sha256']
        folder=stage_dir('reveal','path-eval');payload=private_rows(folder/'probe.json.gz')
        assert payload['decision_sha256']==digest(SEAL) and {r['id'] for r in payload['cases']}==new
        assert digest(folder/'checksums')==rc['inputs'];new_sha=digest(path)
        with np.load(path) as f:
            for uid in new:
                v=f[uid+'/A'];assert np.array_equal(v,f[uid+'/B']) and np.isfinite(v).all()
                counts[uid]=int(np.count_nonzero(v>TAU))
    groups={}
    for panel in ('main','light'):
        result,_=closed(panel)
        for rate,group in result['rates'].items():
            out={};indexed={}
            for arm in ('context','history'):
                values=[];indexed[arm]={}
                for e in group['arms'][arm]['rows']:
                    if e['ordinal']>=group['verified_arrivals']:continue
                    s=e['sources'];y=[counts[key(e['component'],s[w],s['Z'])] for w in 'AB'];selected=y[e['worker']]
                    values.append((selected,selected-min(y)));indexed[arm][e['ordinal']]=(e['uid'],e['worker'],y)
                out[arm]=dict(opportunities=len(values),mean_selected_failures=mean(a for a,b in values),mean_oracle_regret=mean(b for a,b in values),
                              total_oracle_regret=sum(b for a,b in values))
            a,b=indexed['context'],indexed['history'];common=[k for k in a.keys()&b.keys() if a[k][0]==b[k][0]]
            gain=[a[k][2][a[k][1]]-b[k][2][b[k][1]] for k in common]
            full=group['verified_arrivals']==34987
            first=group['first_rank_divergence']
            groups[rate]=dict(arms=out,arrivals=34987,verified_arrivals=group['verified_arrivals'],complete=full,
                              different_worker=group['rank_disagreements'] if full else None,first_different=first if first is not None and first<group['verified_arrivals'] else None,
                              different_cache_sources=group['future_source_disagreements'] if full else None,context_minus_history_coverage=group['context_vs_history_work'] if full else None,
                              different_reusable_coverage=group['differing_requests_with_raw_coverage_change'] if full else None,shared_opportunities=len(common),
                              shared_placement_gain_total_rows=sum(gain),different_routes_on_shared_opportunity=sum(a[k][1]!=b[k][1] for k in common))
    return dict(paths=digest(SEAL),new_target_hash=new_sha,groups=groups)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['stage','report']);a=p.parse_args()
    if a.mode=='stage':stage()
    else:
        d=report();atomic_json(OUT/'on-policy-results.json',d);print(d['groups'])
