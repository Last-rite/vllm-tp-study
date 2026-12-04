"""Count how much opposite-sign path exposure can share its target or component in a precision study."""
from collections import defaultdict
from pathlib import Path
import numpy as np
from analysis.kv_cache_residency import digest,read
from analysis.kv_downstream_sampling import SAMPLE,prior_vectors
from analysis.kv_downstream_terms import POP,ROOT
from analysis.kv_long_downstream import LOCK
from analysis.kv_overnight_screen import OUT,atomic_json


def known_ids():
    known,proof=prior_vectors()
    for p in ['downstream','downstream-long0','downstream-long1']:
        s=OUT/(p+'-device-reveal-scores.npz');r=read(OUT/(p+'-device-reveal-accounting.json'));assert digest(s)==r['scores_sha256']
        with np.load(s) as f:
            for k in f.files:
                if k.endswith('/A'):known[k[:-2]]=f[k]
        proof[s.name]=digest(s)
    return known,proof


def run():
    raw=read(POP);known,proof=known_ids();groups={}
    for dims in [('target','component'),('component',),('target',),('start_target','n'),('n',)]:
        by=defaultdict(lambda:[0,0,0,0])
        for k,r in raw['pairs'].items():
            if k in known:continue
            slot=by[tuple(r[d] for d in dims)]
            slot[0]+=r['positive'];slot[1]+=r['negative'];slot[2]+=r['positive']>0;slot[3]+=r['negative']>0
        mass=sum(p+n for p,n,_,_ in by.values())
        groups['/'.join(dims)]=dict(groups=len(by),both=sum(p>0 and n>0 for p,n,_,_ in by.values()),mass=mass,
               shared_mass=2*sum(min(p,n) for p,n,_,_ in by.values()),shared_fraction=2*sum(min(p,n) for p,n,_,_ in by.values())/mass)
    res=dict(population=digest(POP),known=proof,diagnostics=groups)
    atomic_json(OUT/'path-pairing-diagnostics.json',res);print(groups)


if __name__=='__main__':run()
