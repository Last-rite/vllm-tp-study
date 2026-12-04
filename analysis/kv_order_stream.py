"""Passive worker-specific feedback for controlled recurring retrieval-order streams."""
from collections import deque
from functools import lru_cache
import numpy as np
from analysis.kv_online_context_policy import cos
from analysis.kv_rag_transfer_eval import pred,select
from analysis.kv_overnight_screen import fingerprint


def prefix(view):return tuple(view['tokens'][:view['start']])


@lru_cache(maxsize=4096)
def order_features(z,o):
    n=len(z);m=len(o)
    blocks=[cos(z[i*n//4:(i+1)*n//4],o[i*m//4:(i+1)*m//4]) for i in range(4)]
    suffix=0
    for a,b in zip(reversed(z),reversed(o)):
        if a!=b:break
        suffix+=1
    return [cos(z,o),*blocks,cos(z[-512:],o[-512:]),suffix/max(1,min(n,m))]


def patterns(family):
    phase=int(fingerprint('order-start',family),16)%2
    rng=np.random.default_rng(int(fingerprint('order-shuffle',family)[:16],16))
    shuffled=np.array([phase,1-phase,*rng.permutation([0,1]*5).tolist()])
    return dict(persistent=[phase,1-phase]+[phase]*5+[1-phase]*5,
                alternating=[phase^(j%2) for j in range(12)],shuffled=shuffled.tolist())


def stream(inputs,arm,fit,feedback):
    # Caller owns future inputs/outcomes and feeds just the chosen arm's completed label.
    memory=[deque(maxlen=4),deque(maxlen=4)]
    records=[]
    for ix,e in enumerate(inputs):
        vv=e['views'];z=prefix(vv['Z'])
        features=[order_features(z,prefix(vv[w])) for w in 'AB']
        base=[float(np.clip(pred(fit,v),0,1)) for v in features];forecast=base.copy()
        if arm=='residual':
            for w in (0,1):
                weighted=0.;weights=1.
                for old_z,old_fraction,old_base in memory[w]:
                    sim=order_features(z,old_z)[1:5]
                    weight=float(np.mean(sim))**2
                    weighted+=weight*(old_fraction-old_base);weights+=weight
                forecast[w]=float(np.clip(base[w]+weighted/weights,0,1))
        elif arm=='carry':
            for w in (0,1):
                if memory[w]:forecast[w]=memory[w][-1][1]
        elif arm=='bag':forecast=[-v[0] for v in features]
        elif arm=='geometry':forecast=[-v[-1] for v in features]
        elif arm!='context':raise ValueError(arm)
        chosen=ix if ix<2 else select(forecast[0]-forecast[1],0)
        observed=feedback(ix,chosen);assert 0<=observed<=e['length']
        records.append(dict(id=e['id'],chosen=chosen,failed=observed,observations_before=list(map(len,memory)),predicted=forecast))
        memory[chosen].append((z,observed/e['length'],base[chosen]))
    return records
