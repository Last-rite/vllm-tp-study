"""Check the target-paired backend on every comparable earlier label, including sampling-weighted drift."""
from collections import Counter,defaultdict
import numpy as np
from analysis.kv_cache_residency import digest,read
from analysis.kv_downstream_sampling import SAMPLE
from analysis.kv_downstream_terms import POP,ROOT
from analysis.kv_long_downstream import LOCK
from analysis.kv_onpolicy import TAU
from analysis.kv_path_pairing_diagnostic import known_ids
from analysis.kv_paired_path_census import masks,SEAL,frame
from analysis.kv_overnight_screen import OUT,atomic_json


def audit():
    pop=read(POP);a=pop['pairs'];merged,old_files=known_ids();raw=masks('main');same=set(raw)&set(merged)
    by,st=frame(a);sel=read(OUT/'paired-census-main-selection.json')
    d=read(SEAL);nsel=sel['nominal'];quota=d['quotas'][str(nsel)];inclusion={h:quota[s]/len(g) for s,g in st.items() for h in g}
    strata=defaultdict(Counter);term={}
    with np.load(ROOT/'signed.npz') as w:
        for k in sorted(same):
            r=a[k];n=r['n'];m=np.unpackbits(raw[k],count=n,bitorder='little').astype(bool)
            gold=merged[k]<=TAU;assert gold.shape==m.shape
            unit=strata['bounded' if max(r['origin_size'],r['target_size'])<=6144 else 'long']
            delta=m.astype(np.int32)-gold.astype(np.int32)
            term[k]=int(w[k]@delta)
            unit.update(pairs=1,rows=n,flips=int(np.count_nonzero(delta)),new_accept=int(delta.sum()),net_signed=term[k])
    assert strata['bounded']['flips']==0
    groups=read(LOCK)['groups'];est=0.;rows={}
    for name,g in groups.items():
        vals=[]
        for e in g['draws']:
            k=e['id'];p=inclusion[a[k]['target']]
            vals.append(term.get(k,0)/((1 if g['census'] else e['probability'])*p))
        val=sum(vals) if g['census'] else float(np.mean(vals))
        rows[name]=dict(draws=len(vals),paired_draws=sum(e['id'] in same for e in g['draws']),estimated_total_discrepancy=val)
        est+=val
    return dict(prior_sources=old_files,main=digest(OUT/'paired-census-main-masks.tar'),by_length=strata,overlapping_pairs=len(same),strata=rows,
                target_paired_minus_standalone_long_per_arrival_estimate=est/pop['arrivals'],
                interpretation='two-phase diagnostic estimate, no sampling interval asserted')


if __name__=='__main__':
    d=audit();atomic_json(OUT/'paired-backend-numeric-audit.json',d);print(d['overlapping_pairs'],d['by_length'],d['target_paired_minus_standalone_long_per_arrival_estimate'])
