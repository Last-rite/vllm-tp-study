"""Probability sampling of remaining signed H100 row contributions, with finite-population bounds."""
import argparse
from collections import defaultdict
from statistics import mean
import numpy as np
from analysis.kv_cache_residency import read,digest
from analysis.kv_downstream_terms import POP,ROOT,PROTO
from analysis.kv_feedback_lag import source_lengths
from analysis.kv_onpolicy import key,TAU
from analysis.kv_overnight_device import prepare_inputs,stage_dir
from analysis.kv_overnight_screen import OUT,atomic_json,private_rows
from analysis.kv_trace_census import COHORT,renderer
from analysis.kv_asym_inputs import COHORT as ASYM
from analysis.kv_asym_policy import pair

SAMPLE=OUT/'downstream-row-sample.json'


def prior_vectors(with_final=True):
    c=read(COHORT);cache={};proof={}
    def add(k,v):
        assert v.ndim==1 and np.isfinite(v).all()
        if k in cache:assert np.array_equal(v>TAU,cache[k]>TAU)
        cache[k]=v
    def opened(prefix):
        f=OUT/(prefix+'-scores.npz');rc=read(OUT/(prefix+'-accounting.json'))
        assert digest(f)==rc['scores_sha256'];proof[prefix]=digest(f);return np.load(f)
    for phase in ('history','reveal'):
        with opened('census-device-'+phase) as f:
            for group in c['groups'].values():
                for r in group['rows']:
                    s=r['sources']
                    for w in 'AB':
                        v=f[r['uid']+'/'+w];other=s[w+'2'] if phase=='history' else s['Z']
                        add(key(r['component'],s[w],other),v[:,0] if phase=='history' else v)
        using='prior' if phase=='history' else 'target';a=read(ASYM)
        with opened('asym-device-'+phase) as f:
            for g in a['groups'].values():
                for sample in g['samples'].values():
                    for e in sample['rows']:
                        for s in e['slots']:
                            other=s[using]
                            if other is None:continue
                            o=a['views'][s['origin']]['h'];z=a['views'][other]['h'];k=key(s['k'],o,z)
                            add(k,f[pair(s['origin'],other)+'/A'])
    for rc in sorted(OUT.glob('path-*-device-history-accounting.json')):
        prefix=rc.name.removesuffix('-accounting.json')
        with opened(prefix) as f:
            for name in f.files:
                assert name.endswith('/A');add(name[:-2],f[name])
    if with_final and (OUT/'path-eval-device-reveal-accounting.json').exists():
        with opened('path-eval-device-reveal') as f:
            for name in f.files:
                if name.endswith('/A'):add(name[:-2],f[name])
    return cache,proof


def stratum(v):
    size=max(v['origin_size'],v['target_size'])
    return ('bounded' if size<=6144 else 'long')+('/positive' if v['positive']>=v['negative'] else '/negative')


def sample():
    d=read(POP);assert d['protocol']==digest(PROTO)
    known,proof=prior_vectors();wt=ROOT/'signed.npz';assert digest(wt)==d['private_weights']
    total=d['exact_prefix_delta']+d['exact_passage_delta'];known_pairs=0
    sets=defaultdict(list);known_contribution=0.;rng=np.random.default_rng(79136201)
    with np.load(wt) as data:
        for k,v in d['pairs'].items():
            if k in known:
                known_contribution+=int(data[k]@(known[k]<=TAU).astype(np.int32));known_pairs+=1
            else:sets[stratum(v)].append(k)
    picked={};bounds={}
    for name,items in sorted(sets.items()):
        mass=np.array([d['pairs'][k]['positive']+d['pairs'][k]['negative'] for k in items],dtype=float);mass/=mass.sum()
        bounds[name]=dict(pairs=len(items),positive=sum(d['pairs'][k]['positive'] for k in items),negative=sum(d['pairs'][k]['negative'] for k in items))
        if name.startswith('long'):continue
        census=len(items)<=96;ix=np.arange(len(items)) if census else rng.choice(len(items),size=96,p=mass)
        picked[name]=dict(census=census,draws=[dict(id=items[i],probability=float(mass[i])) for i in ix])
    out=dict(population=digest(POP),existing_sources=proof,known_pairs=known_pairs,known_contribution=int(known_contribution),
             exact_prefix_and_causal=total,bounds=bounds,picked=picked)
    if SAMPLE.exists():assert read(SAMPLE)==out
    else:atomic_json(SAMPLE,out)
    return out


def generate(pairs):
    d=read(POP);path=ROOT/'parts.json.gz';assert digest(path)==d['private_components']
    parts=private_rows(path);sizes=source_lengths(read(OUT/'rag-residency.json'));wanted={}
    for k in pairs:
        r=d['pairs'][k]
        for s in ('origin','target'):
            h=r[s];w=wanted.setdefault(h,(r[s+'_size'],parts[h],{}))
            assert sum(sizes[i] for i in parts[h])==w[0];w[2][r['component']]=r['start_'+s]
    _,component,full=renderer(wanted,sizes);items=[]
    for k in sorted(pairs):
        r=d['pairs'][k];views={}
        for w,s in (('A','origin'),('B','origin'),('Z','target')):
            ts=full(r[s]);start=r['start_'+s];assert ts[start:start+r['n']]==component(r['component'])
            views[w]=dict(tokens=ts,start=start)
        items.append(dict(id=k,length=r['n'],views=views))
    return items


def analyze():
    s=read(SAMPLE);pc=read(POP);path=OUT/'downstream-device-reveal-scores.npz';r=read(OUT/'downstream-device-reveal-accounting.json')
    assert digest(path)==r['scores_sha256'] and s['population']==digest(POP)
    staged=private_rows(stage_dir('reveal','downstream')/'probe.json.gz');assert staged['decision_sha256']==digest(SAMPLE)
    selected={r['id'] for v in s['picked'].values() for r in v['draws']};assert {r['id'] for r in staged['cases']}==selected
    estimate=s['known_contribution']+s['exact_prefix_and_causal'];variance=0.;calibrated=estimate
    exact=estimate;neg=0;pos=0;tables={}
    with np.load(ROOT/'signed.npz') as weights,np.load(path) as raw:
        for name,b in s['bounds'].items():
            pos+=b['positive'];neg+=b['negative']
            if name not in s['picked']:continue
            g=s['picked'][name];values=[];adjusted=[];observed={};base=b['positive']-b['negative']
            for draw in g['draws']:
                k=draw['id'];mask=raw[k+'/A']<=TAU
                assert np.array_equal(raw[k+'/A'],raw[k+'/B']) and mask.shape==(pc['pairs'][k]['n'],)
                term=int(weights[k]@mask.astype(np.int32));observed[k]=term
                p=draw['probability'];v=pc['pairs'][k]
                values.append(term if g['census'] else term/p)
                adjusted.append((term-.5*(v['positive']-v['negative']))/(1 if g['census'] else p))
            for k,v in observed.items():
                a=pc['pairs'][k];pos-=a['positive'];neg-=a['negative'];exact+=v
            total=sum(values) if g['census'] else mean(values)
            var=0. if g['census'] else np.var(values,ddof=1)/len(values)
            estimate+=total;variance+=var
            calibrated+=.5*base+(sum(adjusted) if g['census'] else mean(adjusted))
            tables[name]=dict(draws=len(values),unique=len(observed),contribution=total,se=float(np.sqrt(var)))
    long_bounds=[-sum(b['negative'] for n,b in s['bounds'].items() if n.startswith('long')),sum(b['positive'] for n,b in s['bounds'].items() if n.startswith('long'))]
    return dict(sample=digest(SAMPLE),measured=digest(path),tables=tables,arrivals=pc['arrivals'],
                estimate_excluding_unknown_long=estimate,se_excluding_unknown_long=float(np.sqrt(variance)),
                constant_half_control_estimate=calibrated,unknown_long_bounds=long_bounds,
                all_unmeasured_deterministic_bounds=[exact-neg,exact+pos],per_arrival_point_excluding_unknown_long=estimate/pc['arrivals'])


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['sample','stage','report']);a=ap.parse_args().stage
    if a=='sample':
        d=sample();print('known',d['known_pairs'],d['known_contribution'],'bounds',d['bounds'])
    elif a=='stage':
        s=read(SAMPLE);items=generate({r['id'] for v in s['picked'].values() for r in v['draws']});prepare_inputs('reveal',items,'downstream',digest(SAMPLE))
    else:
        d=analyze();atomic_json(OUT/'downstream-row-results.json',d);print(d)
