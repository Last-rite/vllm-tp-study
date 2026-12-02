"""Record each completed question-intervention family as its local evidence becomes available."""
import argparse
from datetime import datetime
from pathlib import Path
import time
from analysis.kv_cache_residency import read
from analysis.kv_overnight_screen import OUT

MD=Path('docs/KV_QUESTION_CHECKPOINTS.md')


def add(tag,body):
    text=MD.read_text() if MD.exists() else '# Fixed-length question intervention · local model checkpoints\n\nPositive repair rows mean choosing the worker with the matching previous question saved recomputation. Intervals resample articles, with both question variants kept together. CPU and H100 evidence are reported separately.\n'
    key='<!-- '+tag+' -->'
    if key in text:return
    tmp=MD.with_suffix('.tmp')
    tmp.write_text(text+'\n'+key+'\n## '+datetime.now().strftime('%H:%M')+' · '+body+'\n');tmp.replace(MD)


def update(final=False):
    base=OUT/'cpu-question';ctl=base/'chunk-control.json';path=base/'summary.json'
    if ctl.exists():
        c=read(ctl);f=c['flag_flips']
        add('chunk',f"Short causal-chunking control\n\nOn the 64 eligible rows of the full-eager control, chunked execution differed by {c['value_mae']:.6g} mean absolute V and {c['attention_mae']:.6g} mean absolute attention. Failed flags differed on {f['fixed']} rows at the old threshold and {f['development_median']} rows at the long-context threshold. [Raw control](../results/kv/overnight_residency/cpu-question/chunk-control.json)")
    if path.exists():
        d=read(path);n=d['completed']
        if n:
            rows=[]
            for kind,g in d['groups'].items():
                s=g['matched_vs_other_rows'];lo,hi=s['family_bootstrap_95']
                rows.append(f"| {kind} | {s['mean']:+.3f} | [{lo:+.3f}, {hi:+.3f}] | {g['both_matched_strictly_better']} |")
            qualifier='A single family provides a mechanism example; it does not estimate population uncertainty.' if n==1 else 'This is a fixed ordered subset of the frozen roster.'
            add('families-'+str(n),f"{n} of {d['frozen_families']} article families complete\n\n{qualifier} The target prefix, target positions and eligible V were fixed in each matched A/B question comparison.\n\n| Threshold | Rows saved by sending the repeated question to its matching donor | Article-bootstrap 95% interval | Families where both matches win strictly |\n|---|---:|---:|---:|\n"+'\n'.join(rows)+"\n\n[Score summary](../results/kv/overnight_residency/cpu-question/summary.json)")
    if final:
        number=read(path)['completed'] if path.exists() else 0
        add('window-end',f"Measurement window closed\n\n{number} complete families were available by the cutoff. Unfinished histories have no target evidence and are excluded.")


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--until',default='2026-12-03T08:00:31+08:00');a=p.parse_args()
    end=datetime.fromisoformat(a.until).timestamp()
    while time.time()<end:
        update();time.sleep(min(40,max(0,end-time.time())))
    update(final=True)
