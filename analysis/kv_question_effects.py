"""Explain per-row flag changes from a question substitution on an unchanged causal passage."""
import argparse
from datetime import datetime
from pathlib import Path
import time
import numpy as np
from analysis.kv_cache_residency import digest,read
from analysis.kv_common_question_control import update as common_control
from analysis.kv_overnight_screen import OUT,atomic_json


def changes(flags_a,flags_b):
    # Two workers by eligible positions. Columns identify equal tokens in both questions.
    new=(~flags_a)&flags_b; recovered=flags_a&(~flags_b)
    net=flags_b.sum(1).astype(int)-flags_a.sum(1)
    return dict(eligible=flags_a.shape[1],became_failed=new.sum(1).astype(int).tolist(),
                became_reusable=recovered.sum(1).astype(int).tolist(),net_repair_change=net.tolist(),
                changed_rows_any_worker=int((flags_a!=flags_b).any(0).sum()),
                same_direction_changes=int(((new[0]&new[1]) | (recovered[0]&recovered[1])).sum()),
                matching_donor_advantage=float(net[0]-net[1])/2)


def analyze():
    result=[];paths=sorted((OUT/'cpu-question').glob('case-*/result.json'))
    for path in paths:
        case=path.parent;d=read(path);lock=read(case/'decision.json');z=case/'current.npz'
        assert digest(case/'decision.json')==d['decision'] and digest(z)==d['target']
        item={}
        with np.load(z) as data:
            for name,arm in lock['thresholds'].items():
                flags=[np.stack([data[q+w]>arm['tau'] for w in 'AB']) for q in 'AB']
                c=changes(*flags);a,b=[d['outcomes'][name][q]['failed'] for q in 'AB']
                assert c['matching_donor_advantage']==(a[1]-a[0]+b[0]-b[1])/2
                item[name]=c
        result.append(dict(id=d['id'],source=digest(path),thresholds=item))
    return dict(families=len(result),rows=result)


def publish():
    target=OUT/'question-effects.json';d=analyze()
    if not d['families'] or (target.exists() and read(target)==d):return
    common=common_control();atomic_json(OUT/'common-question-results.json',common)
    atomic_json(target,d)
    # Append only after writing immutable input hashes and both secondary computations.
    idx=d['families']-1;r=d['rows'][-1]['thresholds']['development_median'];g=common['groups']['development_median'];tag=f'<!-- question-detail-{idx+1} -->';journal=Path('docs/KV_OVERNIGHT_JOURNAL.md')
    if tag in journal.read_text():return
    unit='article' if idx==0 else 'articles'
    with journal.open('a') as f:
        f.write(f"\n{tag}\n## {datetime.now():%H:%M} · Question change on controlled article {idx+1}\n\nOn changing A's question to B's, newly failed rows on workers A/B numbered {r['became_failed'][0]}/{r['became_failed'][1]}, and newly reusable rows numbered {r['became_reusable'][0]}/{r['became_reusable'][1]}. The net changes were {r['net_repair_change'][0]:+d}/{r['net_repair_change'][1]:+d}. This gives {r['matching_donor_advantage']:+.1f} rows for matching the historical question against choosing its opposite. Across {idx+1} complete {unit}, the cheaper donor strictly reversed between questions on {g['strict_oracle_switches']}. Choosing the donor from hypothetical common question C saved {g['calibrated_gain']['signed_metadata']['mean']:+.2f} rows versus signed metadata on the A/B pair. [Row changes](../results/kv/overnight_residency/question-effects.json) · [Offline common calibration](../results/kv/overnight_residency/common-question-results.json)\n")
    print(datetime.now().isoformat(timespec='seconds'),d['families'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--until');a=p.parse_args()
    deadline=datetime.fromisoformat(a.until).timestamp() if a.until else time.time()
    while True:
        publish();left=deadline-time.time()
        if left<=0:break
        time.sleep(min(45,left))
