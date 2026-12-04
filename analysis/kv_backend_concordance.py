"""Join completed CPU checkpoints to the exact H100 donor generation and estimate transfer error."""
import argparse
from datetime import datetime
from pathlib import Path
from statistics import mean
import time

from analysis.kv_cache_residency import read,digest
from analysis.kv_overnight_screen import OUT,atomic_json


def compare(rows):
    def error(values):
        return {'comparisons':len(values),'exact':sum(v==0 for v in values),'mae':mean(abs(v) for v in values),'max_abs':max(abs(v) for v in values)}
    past=[c['failed_history'][w]-h['failed_history'][w] for c,h in rows for w in h['failed_history']]
    current=[v-z for c,h in rows for v,z in zip(c['active'],h['active'])]
    arms={}
    for arm in ('metadata','carry','history'):
        disagree=0;cost=[]
        for c,h in rows:
            wc,wh=c['choices'][arm],h['choices'][arm]
            disagree+=wc!=wh
            cost.append(h['cost'][wc]-h['cost'][wh])
        arms[arm]={'different_choices':disagree,'same_choices':len(rows)-disagree,'extra_ms_cpu_policy_on_h100_rows':mean(cost)}
    assert arms['metadata']['different_choices']==0
    return {'tasks':len(rows),'prior_counts':error(past),'current_counts':error(current),'choices':arms}


def calculate():
    dev=read(OUT/'device-results.json')
    h100={r['id']:r for r in dev['rows']};panels={};all_rows=[];inputs={}
    for panel in 'AB':
        group=[]
        for p in sorted((OUT/'scores'/panel).glob('batch-*.result.json')):
            res=read(p);lock_path=p.with_name(p.name.replace('.result.','.lock.'))
            assert digest(lock_path)==res['lock']
            q=read(lock_path)
            assert q['roster']==digest(OUT/f'roster-{panel}.json')
            assert [r['id'] for r in q['rows']]==[r['id'] for r in res['rows']]
            inputs[panel+'/'+p.name]=digest(p)
            for info,reveal in zip(q['rows'],res['rows']):
                c=dict(info,active=reveal['active']);h=h100[c['id']]
                assert h['panel']==panel and all(h[k]==c[k] for k in ('eligible','task','repo','prior_count'))
                assert set(c['failed_history'])==set(h['failed_history'])
                group.append((c,h))
        if group:
            panels[panel]=compare(group);all_rows.extend(group)
    assert len({c['id'] for c,_ in all_rows})==len(all_rows)
    return dict(device_result=digest(OUT/'device-results.json'),inputs=inputs,panels=panels,pooled=compare(all_rows) if all_rows else {})


def write_if_changed():
    d=calculate();path=OUT/'backend-concordance.json';md=Path('docs/KV_BACKEND_CHECKPOINTS.md')
    if not d['pooled'] or (path.exists() and read(path)==d and md.exists()):return
    atomic_json(path,d)
    if not md.exists():
        md.write_text('# CPU to H100 reproducibility by completed measurement batch\n\nBoth machines independently executed the five-block verifier. Each row includes all completed tasks in a fixed interleaved ordering of panels and history strata. Prior and target errors compare integer repair counts for identical inputs. Decisions are compared on the same task and priced using the H100 verifier counts and existing 1,024-token timing curve. A positive transfer cost means CPU-based choices were slower under this curve. A different repair count can still yield the same routing decision.\n\n| Taipei time | Completed A / B | Prior MAE (rows) | Target MAE (rows) | Largest target error (rows) | Carry disagreements | Fitted history disagreements | Carry transfer cost (ms/request) |\n|---|---:|---:|---:|---:|---:|---:|---:|\n')
    s=d['pooled'];g=d['panels'];a=s['choices']
    with md.open('a') as f:
        f.write(f"| {datetime.now():%H:%M} | {g.get('A',{}).get('tasks',0)} / {g.get('B',{}).get('tasks',0)} | {s['prior_counts']['mae']:.3f} | {s['current_counts']['mae']:.3f} | {s['current_counts']['max_abs']} | {a['carry']['different_choices']} | {a['history']['different_choices']} | {a['carry']['extra_ms_cpu_policy_on_h100_rows']:+.4f} |\n")


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--until');args=p.parse_args()
    end=datetime.fromisoformat(args.until).timestamp() if args.until else time.time()
    while True:
        write_if_changed()
        remaining=end-time.time()
        if remaining<=0:break
        time.sleep(min(45,remaining))
