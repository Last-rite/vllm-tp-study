"""Write durable local research milestones when coverage or independently scored samples complete."""
import argparse
from datetime import datetime
from pathlib import Path
import time

from analysis.kv_cache_residency import read
from analysis.kv_overnight_screen import OUT

REPORT=Path('docs/KV_OVERNIGHT_MEASUREMENTS.md')


def append(key,body):
    text=REPORT.read_text() if REPORT.exists() else '# Overnight measurement checkpoints\n\nTimes are local to Taipei. CPU verifier predictions of H100 time use the previously measured integer-row lookup table. Direct device measurements are identified separately.\n'
    if f'<!-- {key} -->' in text:return
    stamp=datetime.now().astimezone().strftime('%H:%M %Z')
    tmp=REPORT.with_suffix('.part')
    tmp.write_text(text+f'\n<!-- {key} -->\n## {stamp} · '+body.strip()+'\n')
    tmp.replace(REPORT)


def inspect(final=False):
    ctrl=OUT/'cpu-portability.json'
    if ctrl.exists():
        rs=read(ctrl)['rows']
        dif=sum(r['changed_flags'] for r in rs);n=sum(r['eligible'] for r in rs)
        append('portability',f'CPU verifier control\n\nThe local five-block verifier differed from the archived H100 flags on {dif} of {n} eligible row comparisons across four donor/prompt pairs. The largest absolute score difference was {max(r["max_abs_score_difference"] for r in rs):.6g}. Both sides used the same threshold. [CPU/H100 control](../results/kv/overnight_residency/cpu-portability.json)')
    for panel in 'AB':
        path=OUT/f'coverage-{panel}.json'
        if path.exists():
            d=read(path);a=d['arms']['round_robin'];f=a['funnel'];s=a['changed'];aff=d['arms']['affinity']
            append('coverage-'+panel,f'Panel {panel} workload coverage\n\nAcross {d["trajectories"]:,} trajectories and {f["arrivals"]:,} arrivals, round robin produced {s["2"]:,} changed requests with two genuinely observed verifier histories, two distinct origins, and a miss in both prefix caches. These covered {a["task_counts"]["2"]} task IDs in {a["repo_counts"]["2"]} repositories. Another {s["1"]:,} requests had one history. Prefix/donor affinity produced {aff["changed"]["2"]} dual-history and {aff["changed"]["1"]} single-history requests. These counts measure possible choices in the cache model. [Panel evidence](../results/kv/overnight_residency/coverage-{panel}.json)')
        proxy=OUT/f'proxy-{panel}.json';roster=OUT/f'roster-{panel}.json'
        if not(proxy.exists() and roster.exists()):continue
        d=read(proxy);total=len(read(roster)['rows']);n=d['completed']
        if n not in (4,16,32,64,96,128,160,total) and not final:continue
        lines=[]
        for num,g in sorted(d['groups'].items()):
            arm=g['arms']['carry'];gain=arm['saving'];lo,hi=gain['family_bootstrap_95']
            lines.append(f'| {num} | {g["tasks"]} | {arm["switches"]} | {arm["wins"]} / {arm["losses"]} | {gain["mean"]:+.3f} | [{lo:+.3f}, {hi:+.3f}] |')
        note='Completed the frozen roster.' if n==total else 'Interim prefix of the preselected roster. Counts may change as later tasks finish.'
        append(f'proxy-{panel}-{n}',f'Panel {panel}, {n} of {total} tasks measured\n\n{note} Positive time is a predicted saving over calibrated metadata on the same donor pair. Each proxy estimate uses actual current CPU verifier counts only after route choices were sealed.\n\n| Prior histories | Tasks | Changed placements | Wins / losses | Mean proxy saving (ms) | Task-bootstrap 95% interval (ms) |\n|---:|---:|---:|---:|---:|---:|\n'+'\n'.join(lines)+f'\n\n[Updated panel results](../results/kv/overnight_residency/proxy-{panel}.json)')
    if final:
        append('deadline','End of the five-hour observation window\n\nAll counts above use completed measurement batches. The stored rosters give the denominator for any unfinished measurements. Feasibility and proxy estimates are separate from hardware-service or client-latency evidence.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--watch',action='store_true');p.add_argument('--deadline',default='2026-12-03T08:00:31+08:00');a=p.parse_args()
    if a.watch:
        append('start','Measurement schedule\n\nTwo independently sampled panels use 12 source shards, eight interleaved trajectories and two placement rules. Each completed local measurement batch saves a routing lock and target evidence. This journal updates at panel completion and predefined sample sizes.')
        end=datetime.fromisoformat(a.deadline).timestamp()
        while time.time()<end:
            inspect();time.sleep(min(20,max(0,end-time.time())))
        inspect(final=True)
    else:inspect()
