"""Question-induced worker-rank reversals over the fixed article-weighted training threshold mass."""
import numpy as np

from analysis.kv_cache_residency import digest,read
from analysis.kv_overnight_screen import OUT,atomic_json
from analysis.kv_threshold_frontier import counts,cutoffs


def observations(arrays,threshold):
    tau=np.asarray(threshold)
    scores=[[counts(np.sort(arrays[q+w].astype(float)),tau) for w in 'AB'] for q in 'AB']
    costs=np.asarray(scores)
    gap=costs[:,0]-costs[:,1]
    matched=(gap[0]<0)&(gap[1]>0);mismatched=(gap[0]>0)&(gap[1]<0)
    fixed=costs.mean(0).min(0)
    conditional=costs.min(1).mean(0)
    return gap,dict(reverse=matched|mismatched,
        large_reverse=(matched|mismatched)&(np.min(np.abs(gap),axis=0)>=5),
        both_matched_win=matched,both_opposites_win=mismatched,tie=np.any(gap==0,axis=0),
        oracle_rows_over_best_fixed=fixed-conditional)


def run():
    frontier=read(OUT/'threshold-frontier-results.json');named=frontier['thresholds'];training=[]
    for tag,sha in frontier['training'].items():
        src=OUT/(tag+'-device-reveal-scores.npz');assert digest(src)==sha
        with np.load(src) as data:
            training.extend(np.asarray(data[k],dtype=float) for k in data.files)
    assert all(named[name]==v for name,v in cutoffs(training).items()) and len(training)==128
    scores=np.concatenate(training);weights=np.concatenate([np.full(len(x),1/len(x)) for x in training])
    use=(scores>=named['q10'])&(scores<=named['q90'])
    tau=scores[use];weight=weights[use];weight/=weight.sum()
    outcomes=[]
    for p in sorted((OUT/'cpu-question').glob('case-*/result.json')):
        proof=read(p);curr=p.parent/'current.npz';assert digest(curr)==proof['target']
        with np.load(curr) as data:
            gap,conditions=observations(data,tau)
            summary={k:float(v@weight) for k,v in conditions.items()}
            assert max(abs(summary['both_matched_win']+summary['both_opposites_win']-summary['reverse']),
                       np.abs(np.minimum(conditions['oracle_rows_over_best_fixed'],0)).max())<1e-10
            individual={}
            for name,t in named.items():
                gap,flags=observations(data,t)
                individual[name]=dict(gaps=gap.astype(int).tolist(),reverse=bool(flags['reverse']),
                                      oracle_rows_over_best_fixed=float(flags['oracle_rows_over_best_fixed']))
                if name in ('fixed','development_median'):
                    ev=proof['outcomes'][name]
                    assert gap.tolist()==[ev[q]['failed'][0]-ev[q]['failed'][1] for q in 'AB']
            outcomes.append(dict(id=proof['id'],source=digest(p),training_mass=summary,named=individual))
    return dict(protocol=digest(OUT/'question-threshold-protocol.md'),training=frontier['training'],
                calibration_range=[named['q10'],named['q90']],weighted_cases=len(training),rows=outcomes)


if __name__=='__main__':
    d=run();atomic_json(OUT/'question-threshold-results.json',d)
    for r in d['rows']:print(r['id'][:8],r['training_mass'])
