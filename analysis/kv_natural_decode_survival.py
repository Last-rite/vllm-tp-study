"""Compare prefix fidelity and paired policy differences on identical generated examples."""
import numpy as np
from analysis.kv_cache_residency import digest,read
from analysis.kv_long_agent_external import keep
from analysis.kv_natural_anchor_quality import STAGE, SEAL, ORIGINAL
from analysis.kv_overnight_screen import OUT,private_rows

PROTO=OUT/'natural-decode-survival-protocol.md'


def report():
    src=OUT/(STAGE+'-raw.json');d=read(src);s=read(SEAL)
    assert d['design']==digest(SEAL)
    # Lengths and origins were sealed upstream, with no consumer knowledge of generated tokens.
    inputs=private_rows(ORIGINAL/'probe.json.gz');cases={e['id']:e for e in inputs['cases']}
    distances=(1,4,8,16,32);arms=('base','close_order','close_history')
    groups={}
    for e,r in zip(s['rows'],d['rows'],strict=True):
        assert r['id']==e['id'];N=len(cases[e['id']]['views']['Z']['tokens'])
        sample={}
        for a in arms:
            v=r['arms']['AB'[e['choice'][a]]];end=r['dense_greedy_length'];common=v['common_prefix']
            # If the compared reference ended at EOS, a matching terminal token will end both sequences.
            assert common<=min(end,v['greedy_length']) and (common<end or v['greedy_equal'])
            sample[a]=[float(common>=min(k,end)) for k in distances]
            assert sample[a][-1]==float(v['greedy_equal'])
            if a=='close_history':sample['fraction']=(v['n']-v['failed'])/N
        groups.setdefault(e['group'],[]).append(sample)
    weights={g:v['eligible']/sum(o['eligible'] for o in s['strata'].values()) for g,v in s['strata'].items()}
    rng=np.random.default_rng(915972)
    idx={g:rng.integers(0,len(xs),(10000,len(xs))) for g,xs in groups.items()}
    def reduce(mat):
        b=sum(weights[g]*v[idx[g]].mean(axis=1) for g,v in mat.items())
        m=sum(weights[g]*v.mean(axis=0) for g,v in mat.items())
        return {str(k):dict(mean=float(m[j]),interval95=np.quantile(b[:,j],[.025,.975]).tolist(),
                    raw_sum=int(sum(x[:,j].sum() for x in mat.values()))) for j,k in enumerate(distances)}
    values={a:{g:np.array([x[a] for x in xs]) for g,xs in groups.items()} for a in arms}
    full={a:reduce(values[a]) for a in arms}
    for a in ('base','close_order'):
        full['history_minus_'+a]=reduce({g:values['close_history'][g]-values[a][g] for g in groups})
    bins=[]
    for low,high in [(0,.01),(.01,.05),(.05,.15),(.15,1.01)]:
        ratio=weight=0.;n=equal=0
        for g,xs in groups.items():
            for x in xs:
                if low<=x['fraction']<high:
                    wt=weights[g]/len(xs);ratio+=wt*x['close_history'][-1];weight+=wt;n+=1;equal+=int(x['close_history'][-1])
        bins.append(dict(low=low,high=high,raw_cases=n,raw_equal=equal,population_weight=weight,weighted_match=ratio/weight if weight else None))
    keep(OUT/'natural-decode-survival-results.json',dict(protocol=digest(PROTO),input=digest(src),prefix=full,bins=bins))
    print({k:round(v['mean'],4) for k,v in full['close_history'].items()},bins,full['history_minus_base']['32'])
if __name__=='__main__':report()
