"""Separate within-input timing variability from the effect of omitting an entire software family."""
import numpy as np
from analysis.kv_cache_residency import read,digest
from analysis.kv_long_agent_external import keep
from analysis.kv_overnight_screen import OUT

def main():
    stages=('natural-recurring-mode-target','natural-calibrated-mode')
    samples={}
    for s in stages:
        for r in read(OUT/(s+'-raw.json'))['rows']:
            samples[r['id']]=r['timing']
    attribution=read(OUT/'natural-mode-choice-attribution.json')['effects'];result={}
    for f,label in [('natural-recurring-mode','raw'),('natural-calibrated-mode','calibrated')]:
        d=read(OUT/(f+'-decisions.json'));actions='choices' if label=='raw' else 'which'
        prior={r['id']:r for r in d['rows']};p=attribution[label];rng=np.random.default_rng(481292);boot=np.zeros(12000)
        for r in p['rows']:
            k=r['id'];t=samples[k];n=len(t['anchor']);assert n==len(t['dense'])==8
            ix=rng.integers(0,n,(len(boot),n));a=prior[k][actions]
            # Match the two arms at each original repetition to preserve common time variation.
            b=np.median(np.asarray(t['dense'])[ix],axis=1)-np.median(np.asarray(t['anchor'])[ix],axis=1)
            boot+=(a['history']-a['metadata'])*r['appearances']*b
        families=p['per_family_measured_ms'];total=sum(families.values())
        result[label]=dict(measured_sum_ms=total,fixed_inputs_resampled_repetition_interval_ms=np.quantile(boot,[.025,.975]).tolist(),
              leave_one_family_out_measured_sum_ms={k:total-v for k,v in families.items()},families=len(families))
    keep(OUT/'natural-mode-repeat-sensitivity.json',dict(source=digest(OUT/'natural-mode-choice-attribution.json'),effects=result))
    print(result)
if __name__=='__main__':main()
