"""Report preregistered stable/switch topic comparisons with one independent vote per article."""
from statistics import mean, median
import numpy as np

from analysis.kv_cache_residency import digest,read
from analysis.kv_history_report import paired
from analysis.kv_overnight_screen import OUT,atomic_json
from analysis.kv_topic_inputs import COHORT
from analysis.kv_topic_policy import SEAL,verified


def describe(rows):
    estimators=list(rows[0]['choices']);cost=lambda r,k:r['failed'][r['choices'][k]]
    tables={}
    for arm in estimators:
        gains={}
        for baseline in ('signed_metadata','row_metadata','lexical','embedding','carry','mse'):
            diffs=[cost(r,baseline)-cost(r,arm) for r in rows]
            gains[baseline]=dict(saving=paired(diffs),switches=sum(r['choices'][baseline]!=r['choices'][arm] for r in rows),
                                 wins=sum(x>0 for x in diffs),losses=sum(x<0 for x in diffs))
        tables[arm]=dict(mean_failed=mean(cost(r,arm) for r in rows),
                         oracle_regret=paired([cost(r,arm)-min(r['failed']) for r in rows]),over=gains)
    return dict(articles=len(rows),arms=tables,mean_abs_gap=mean(abs(r['failed'][0]-r['failed'][1]) for r in rows),
                median_abs_gap=median(abs(r['failed'][0]-r['failed'][1]) for r in rows),
                topic_matched_worker_wins=sum(r['failed'][r['current_topic']]<r['failed'][1-r['current_topic']] for r in rows),
                topic_matched_worker_loses=sum(r['failed'][r['current_topic']]>r['failed'][1-r['current_topic']] for r in rows),
                conditional_triggers=sum(r['consult_carry'] for r in rows))


def run():
    lock=read(SEAL);cohort=read(COHORT);held,job=verified('reveal');prior,_=verified('history')
    assert digest(COHORT)==lock['cohort'] and digest(prior)==lock['actual_prior']
    train=read(OUT/'row-history-lock.json');thresholds={}
    with np.load(held) as vectors:
        assert len(vectors)==192
        for t,dec in lock['arms'].items():
            tau=train['arms'][t]['threshold'];rows=[]
            for meta,r in zip(cohort['rows'],dec,strict=True):
                assert meta['id']==r['id']
                counts=[]
                for w in 'AB':
                    vals=vectors[r['id']+'/'+w];assert vals.shape==(320,) and np.isfinite(vals).all()
                    counts.append(int((vals>tau).sum()))
                rows.append(dict(id=r['id'],family=meta['family'],bridge=meta['bridge'],aligned=meta['aligned'],
                                 current_topic=meta['current_topic'],previous_topic=meta['history_topic'],
                                 choices=r['choices'],failed=counts,consult_carry=r['consult_carry']))
            conditions={};interaction={}
            for width in (128,512):
                sets=[]
                for continued in (True,False):
                    group=sorted((r for r in rows if r['bridge']==width and r['aligned']==continued),key=lambda r:r['family'])
                    assert len(group)==len({r['family'] for r in group})==24
                    conditions[f'{width}/'+('stable' if continued else 'switch')]=describe(group);sets.append(group)
                assert [r['family'] for r in sets[0]]==[r['family'] for r in sets[1]]
                early,late=sets
                def gain(r,arm):
                    c=r['failed'];return c[r['choices'][arm]]-c[r['choices']['mse']]
                interaction[str(width)]=dict(
                    strictly_reversed=sum((a['failed'][0]-a['failed'][1])*(b['failed'][0]-b['failed'][1])<0 for a,b in zip(early,late)),
                    stable_minus_switched={arm:paired([gain(a,arm)-gain(b,arm) for a,b in zip(early,late)])
                                          for arm in ('signed_metadata','lexical','embedding')})
            thresholds[t]=dict(rows=rows,conditions=conditions,interaction=interaction)
    s=thresholds['development_median']['conditions']['128/stable']['arms'];primary=s['mse']['over']
    qualifies=all(primary[a]['saving']['mean']>=4 and primary[a]['saving']['family_bootstrap_95'][0]>0
                  for a in ('signed_metadata','lexical','embedding'))
    qualifies&=all(primary[a]['wins']+primary[a]['losses']>=8 and s[a]['oracle_regret']['mean']>=8 for a in ('embedding','lexical'))
    return dict(protocol=digest(OUT/'topic-continuity-protocol.md'),timing_gate=digest(OUT/'topic-service-gate.md'),
                lock=digest(SEAL),target=digest(held),job=job,qualifies_for_new_physical_timing=bool(qualifies),thresholds=thresholds)


if __name__=='__main__':
    out=run();atomic_json(OUT/'topic-continuity-results.json',out)
    print('physical screen',out['qualifies_for_new_physical_timing'])
    for tag,c in out['thresholds']['development_median']['conditions'].items():
        print(tag,c['mean_abs_gap'],{b:d['saving']['mean'] for b,d in c['arms']['mse']['over'].items()})
