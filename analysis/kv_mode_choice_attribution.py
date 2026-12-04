"""Attribute measured service differences to avoided slow reuse and newly useful reuse."""
from collections import defaultdict
from statistics import median
from analysis.kv_cache_residency import read,digest
from analysis.kv_long_agent_external import keep
from analysis.kv_overnight_screen import OUT


def report():
    name='natural-recurring-mode'
    orig=read(OUT/(name+'-results.json'));locked=read(OUT/(name+'-decisions.json'))
    other='natural-calibrated-mode';cal=read(OUT/(other+'-decisions.json'));extra=read(OUT/(other+'-raw.json'))
    saved={k:v['anchor_saved_ms'] for k,v in orig['per_case'].items()}
    for r in extra['rows']:
        vals=r['timing'];saved[r['id']]=median(vals['dense'])-median(vals['anchor'])
    result={}
    for k,d,field in [('raw',locked,'choices'),('calibrated',cal,'which')]:
        detail=[];miss=[];factors=defaultdict(float);family=defaultdict(float);arm_sums=defaultdict(float);unpriced_common=0
        for r in d['rows']:
            ch=r[field];n=len(r['ordinals']);key=r['id']
            if key in saved:
                for a in ('metadata','history'):arm_sums[a]+=ch[a]*saved[key]*n
            elif ch['history']==ch['metadata']==1:unpriced_common+=n
            if ch['history']==ch['metadata']:continue
            if key not in saved:miss.append(dict(id=key,repo=r['repo'],coefficient=(ch['history']-ch['metadata'])*n));continue
            gain=(ch['history']-ch['metadata'])*n*saved[key]
            source=('enabled' if ch['history'] else 'avoided')+('_faster_reuse' if saved[key]>0 else '_slower_reuse')
            factors[source]+=gain;family[r['repo']]+=gain
            detail.append(dict(id=key,repo=r['repo'],appearances=n,contribution_ms=gain,source=source))
        measured=sum(factors.values())
        # Threshold in unobserved (dense median - selective median) that would make the covered sum zero.
        threshold=-measured/miss[0]['coefficient'] if len(miss)==1 else None
        result[k]=dict(rows=detail,factors_measured_ms=dict(factors),per_family_measured_ms=dict(family),
            measured_positive=sum(v['contribution_ms']>0 for v in detail),measured_negative=sum(v['contribution_ms']<0 for v in detail),
            priced_vs_always_dense_ms=dict(arm_sums),unpriced_common_reuse_occurrences=unpriced_common,
            unmeasured=miss,remaining_case_break_even_dense_minus_selective_ms=threshold)
    keep(OUT/'natural-mode-choice-attribution.json',dict(original=digest(OUT/(name+'-results.json')),
          calibrated=digest(OUT/(other+'-results.json')),effects=result))
    print([(k,v['factors_measured_ms'],v['per_family_measured_ms'],v['remaining_case_break_even_dense_minus_selective_ms']) for k,v in result.items()])
if __name__=='__main__':report()
