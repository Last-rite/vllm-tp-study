"""Quantify how admission, interleaving, and routing change the observable opportunity denominator."""
from collections import defaultdict
import numpy as np
from analysis.kv_cache_residency import digest,read
from analysis.kv_long_agent_screen import PUB as ORIGINAL
from analysis.kv_long_agent_replication import PUB as COMPLEMENT
from analysis.kv_overnight_screen import OUT,atomic_json


def summarize(directory):
    paths=sorted(directory.glob('[0-9][0-9]-[0-9][0-9].json'))
    conditions=defaultdict(dict);sources={}
    for p in paths:
        d=read(p);sources[p.stem]=digest(p);shard=int(p.stem[:2])
        for key,group in d['conditions'].items():
            conditions[key][p.stem]=dict(shard=shard,**group['counts'])
    rng=np.random.default_rng(422681);draw=rng.integers(0,12,(16000,12));summary={};counts={}
    for key,items in conditions.items():
        ns=np.zeros(12,dtype=int);eligible=ns.copy();combined=ns.copy();large=ns.copy()
        for x in items.values():
            s=x['shard'];ns[s]+=x['arrivals'];eligible[s]+=x.get('dual_changed',0)
            combined[s]+=x.get('accepted_size',0);large[s]+=x.get('at_least_1024_rows',0)
        rate=1000*eligible.sum()/ns.sum();boot=1000*eligible[draw].sum(axis=1)/ns[draw].sum(axis=1)
        counts[key]=(ns,eligible)
        summary[key]=dict(arrivals=int(ns.sum()),size_eligible=int(combined.sum()),dual=int(eligible.sum()),large_dual=int(large.sum()),
             opportunities_per_1000=float(rate),within_admission_percent=float(100*eligible.sum()/combined.sum()),per_shard_rates=(1000*eligible/ns).tolist(),
             resampled_source_shard_range_95=np.quantile(boot,[.025,.975]).tolist())
    contrast={}
    def compare(a,b):
        n,d=counts[a];m,e=counts[b];assert np.array_equal(n,m);diff=d-e
        rate=1000*diff.sum()/n.sum();boot=1000*diff[draw].sum(axis=1)/n[draw].sum(axis=1)
        contrast[a+' minus '+b]=dict(delta_opportunities_per_1000=rate,positive_shards=int(np.sum(diff>0)),
                       range_95=np.quantile(boot,[.025,.975]).tolist())
    if directory==COMPLEMENT:
        for w in (1,8,32):compare(f'{w}/round_robin',f'{w}/affinity')
        for arm in ('affinity','round_robin'):
            compare('32/'+arm,'8/'+arm);compare('8/'+arm,'1/'+arm)
    else:
        for arm in ('round_robin','affinity'):
            compare('4096/broad/65536/'+arm,'1024/broad/65536/'+arm)
            compare('4096/broad/65536/'+arm,'4096/broad/16384/'+arm)
            compare('4096/broad/65536/'+arm,'4096/narrow/65536/'+arm)
    return dict(source=sources,segments=len(paths),conditions=summary,paired_contrasts=contrast)


if __name__=='__main__':
    a=summarize(ORIGINAL);b=summarize(COMPLEMENT);assert len(a['source'])==48 and len(b['source'])==264 and not a['source'].keys()&b['source'].keys()
    atomic_json(OUT/'long-tool-exposure-shards.json',dict(first=a,complement=b,units='opportunities per 1000 original arrivals',replication_unit='source storage shard, descriptive sensitivity'))
    for k,d in b['conditions'].items():print(k,round(d['opportunities_per_1000'],3),d['resampled_source_shard_range_95'])
