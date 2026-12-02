"""Compute an upper bound within the archived service-curve model and summarize paired prediction errors."""
from statistics import mean
import numpy as np

from analysis.kv_cache_residency import digest,read
from analysis.kv_fresh_policy import calibration
from analysis.kv_overnight_screen import OUT,atomic_json


def main():
    curve,grid=calibration()
    # The maximum permitted span is 452 including the final 32 mandatory anchors.
    assert min(curve)==1024-452+32 and set(curve)==set(range(604,1025))
    spread=max(curve.values())-min(curve.values())
    bounds={}
    for panel in 'AB':
        payload=read(OUT/f'coverage-{panel}.json')
        for placement,r in payload['arms'].items():
            counts=r['funnel'];total=counts['arrivals'];both=r['changed'].get('2',0);one=r['changed'].get('1',0)
            exact=counts['residual']
            assert both+one+exact<=counts['two_distinct_nontarget']
            g=bounds.setdefault(placement,dict(arrivals=0,both=0,one=0,exact=0))
            g['arrivals']+=total;g['both']+=both;g['one']+=one;g['exact']+=exact
    for g in bounds.values():
        g['optimistic_curve_saving_us_all_arrivals']={k:1000*spread*n/g['arrivals'] for k,n in (
            ('only_two_changed_histories',g['both']),('one_or_two_changed_histories',g['both']+g['one']),
            ('including_exact',g['both']+g['one']+g['exact']))}
    h=read(OUT/'device-results.json');rows=[r for r in h['rows'] if r['panel']=='B' and r['prior_count']==2]
    errors={}
    for arm in ('metadata','history','carry'):
        est=np.array([r['forecasts_rows'][arm] for r in rows]);actual=np.array([r['active'] for r in rows]);delta=est-actual
        common=delta.mean(axis=1);difference=(delta[:,0]-delta[:,1])/2
        paired_error=float(np.mean(delta**2));assert np.isclose(paired_error,np.mean(common**2)+np.mean(difference**2))
        p_gap=est[:,0]-est[:,1];y_gap=actual[:,0]-actual[:,1]
        mask=y_gap!=0
        def sign(v):return np.where(abs(v)<1.e-9,0,np.sign(v))
        cost=np.array([r['cost'] for r in rows]);costgap=cost[:,0]-cost[:,1]
        timegap=np.array([r['forecasts_ms'][arm][0]-r['forecasts_ms'][arm][1] for r in rows])
        errors[arm]=dict(tasks=len(rows),absolute_donor_mae=float(np.abs(delta).mean()),common_rmse=float(np.sqrt(np.mean(common**2))),
                half_difference_rmse=float(np.sqrt(np.mean(difference**2))),signed_gap_mae=float(np.mean(abs(p_gap-y_gap))),
                target_distinct_rows=int(mask.sum()),signed_row_order_correct=int((sign(p_gap[mask])==sign(y_gap[mask])).sum()),
                signed_time_order_correct=int((sign(timegap)==sign(costgap)).sum()),distinct_time_pairs=int((costgap!=0).sum()),
                rule_overhead_free_excess_ms=mean(r['cost'][r['choices'][arm]]-min(r['cost']) for r in rows))
    output=dict(caveat='Upper bounds for the tabulated 1024-token service model on frozen placement sequences. No queue feedback or observation of deployment cost.',curve_calibration=grid,
           curve_min_ms=min(curve.values()),curve_max_ms=max(curve.values()),maximum_difference_ms=spread,
           coverage_sources={p:digest(OUT/f'coverage-{p}.json') for p in 'AB'},bounds=bounds,
           device=digest(OUT/'device-results.json'),paired_error_components=errors)
    atomic_json(OUT/'arrival-bounds.json',output);print(bounds);print(errors)


if __name__=='__main__':main()
