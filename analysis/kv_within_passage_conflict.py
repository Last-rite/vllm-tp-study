"""Inspect whether contiguous parts of a physically verified passage prefer different donors."""
import numpy as np

from analysis.kv_cache_residency import digest, read
from analysis.kv_history_report import paired
from analysis.kv_overnight_screen import OUT, atomic_json


def metrics(segments, fallback):
    gaps=np.asarray(segments)
    if gaps.shape[-1]<2 or fallback not in (0,1):
        raise ValueError('at least two segments and one valid tie choice are required')
    whole=gaps.sum(axis=-1)
    conflict=(gaps.min(axis=-1)<0) & (gaps.max(axis=-1)>0)
    # gap = A minus B. Relative to B, optimal single and split cost are min(gap,0).
    single=np.minimum(whole,0)
    extra=single-np.minimum(gaps,0).sum(axis=-1)
    select_b=(gaps[...,0]>0) | ((gaps[...,0]==0) & bool(fallback))
    regret=np.where(select_b,0,whole)-single
    assert np.all((extra>0)==conflict) and np.all(regret>=0)
    return dict(conflict=conflict,split_headroom=extra,first_segment_regret=regret)


def effects(labels,parts,fallback,seed):
    delta=(labels[0].astype(int)-labels[1].astype(int))
    chunks=np.array_split(np.arange(len(delta)),parts)
    starts=[idx[0] for idx in chunks]
    original=np.add.reduceat(delta,starts)
    rng=np.random.default_rng(seed)
    perms=rng.permuted(np.broadcast_to(delta,(256,len(delta))),axis=1)
    perm_gaps=np.add.reduceat(perms,starts,axis=1)
    assert np.all(perm_gaps.sum(axis=1)==original.sum())
    observed=metrics(original,fallback)
    control=metrics(perm_gaps,fallback)
    return dict(segment_gaps=original.tolist(),real={k:float(x) for k,x in observed.items()},
                shuffled_mean={k:float(x.mean()) for k,x in control.items()})


def run():
    out={}
    for name,key in [('row-history','reveal'),('capacity-transfer','target')]:
        src=OUT/(name+'-device-reveal-scores.npz')
        report=read(OUT/(name+'-results.json'))
        lock=read(OUT/(name+'-lock.json'))
        assert digest(src)==report[key] and digest(OUT/(name+'-lock.json'))==report['lock']
        panel={}
        with np.load(src) as archive:
            for threshold,arm in report['arms'].items():
                tables={}
                for parts in (2,4):
                    results=[]
                    for row in arm['rows']:
                        ident=row['id']
                        labels=[archive[ident+'/'+w]>lock['arms'][threshold]['threshold'] for w in 'AB']
                        assert [int(sum(x)) for x in labels]==row['failed']
                        evidence=effects(labels,parts,row['choices']['signed_metadata'],int(ident[:16],16))
                        results.append(dict(id=ident,**evidence))
                    summary={}
                    for metric in results[0]['real']:
                        real=np.array([r['real'][metric] for r in results])
                        shuffled=np.array([r['shuffled_mean'][metric] for r in results])
                        summary[metric]=dict(real=float(real.mean()),shuffled=float(shuffled.mean()),
                                             excess_over_shuffle=paired((real-shuffled).tolist()))
                    tables[str(parts)]=dict(articles=len(results),summary=summary,rows=results)
                panel[threshold]=tables
        out[name]=dict(source=digest(src),lock=report['lock'],thresholds=panel)
    return dict(protocol=digest(OUT/'within-passage-conflict-protocol.md'),permutations=256,panels=out)


if __name__=='__main__':
    out=run()
    atomic_json(OUT/'within-passage-conflict-results.json',out)
    for k,d in out['panels'].items():
        for parts,rows in d['thresholds']['development_median'].items():
            print(k,parts,rows['summary'])
