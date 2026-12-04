"""Seal fully published local measurements at the experiment deadline, then render the handoff."""
import argparse
from datetime import datetime
from pathlib import Path
from statistics import mean
import time

from analysis.kv_backend_concordance import compare
from analysis.kv_cache_residency import digest, read
from analysis.kv_fixed_question import summarize
from analysis.kv_overnight_screen import OUT, atomic_json

START=datetime.fromisoformat('2026-12-03T03:00:31+08:00')
END=datetime.fromisoformat('2026-12-03T08:00:31+08:00')
LOCK=OUT/'window-close.json'
REPORT=Path('docs/KV_OVERNIGHT_HANDOFF.md')


def question_comparison(rows):
    if not rows:
        return None
    gains=[]
    reversals=0
    for item in rows:
        gaps=[]
        for key in ('A','B'):
            view=item['outcomes']['development_median'][key]
            repair=view['failed']
            gaps.append(repair[0]-repair[1])
            gains.append(repair[view['choices']['signed_metadata']]-repair[view['choices']['follow_question']])
        reversals+=gaps[0]*gaps[1]<0
    return dict(reversals=reversals,matching_vs_signed_rows=mean(gains))


def snapshot():
    if LOCK.exists():return read(LOCK)
    if time.time()<END.timestamp():raise ValueError('the five-hour window is still open')
    def ready(path):return path.is_file() and path.stat().st_mtime<=END.timestamp()
    h100={r['id']:r for r in read(OUT/'device-results.json')['rows']};joins=[];swe={};files={};unrevealed={}
    for arm in 'AB':
        root=OUT/'scores'/arm;rows=[];incomplete=[]
        for lock in sorted(root.glob('batch-*.lock.json')):
            if not ready(lock):continue
            path=lock.with_name(lock.name.replace('.lock.','.result.'))
            files[str(lock.relative_to(OUT))]=digest(lock)
            if not ready(path):incomplete.append(lock.name);continue
            l=read(lock);d=read(path)
            assert d['lock']==digest(lock) and l['roster']==digest(OUT/f'roster-{arm}.json')
            for a,b in zip(l['rows'],d['rows'],strict=True):
                assert a['id']==b['id'] and a['id'] in h100
                rows.append(a['id']);joins.append((dict(a,active=b['active']),h100[a['id']]))
            files[str(path.relative_to(OUT))]=digest(path)
        swe[arm]=len(rows);unrevealed[arm]=incomplete
    assert len({c['id'] for c,_ in joins})==len(joins)
    question=[];open_q=[];root=OUT/'cpu-question'
    for case in sorted(root.glob('case-*')):
        lock=case/'decision.json';p=case/'result.json'
        if not ready(p):
            if ready(lock):open_q.append(case.name)
            continue
        d=read(p);l=read(lock)
        assert d['decision']==digest(lock) and d['target']==digest(case/'current.npz') and l['raw_history']==digest(case/'past.npz')
        assert l['id']==d['id'] and d['after_anchor_value_change']==0
        for artifact in (p,lock,case/'current.npz',case/'past.npz'):files[str(artifact.relative_to(OUT))]=digest(artifact)
        question.append(d)
    assert len({r['id'] for r in question})==len(question)
    control=root/'original-h100-control.json';q_control=read(control) if ready(control) else None
    if q_control:files[str(control.relative_to(OUT))]=digest(control)
    return dict(start=START.isoformat(),cutoff=END.isoformat(),collected_at=datetime.now().astimezone().isoformat(timespec='seconds'),
                published_files=files,completed_short_tasks=swe,unrevealed_short_locks=unrevealed,
                short_cpu_vs_h100=compare(joins) if joins else None,question_families=len(question),question_unrevealed_locks=open_q,
                question_result=summarize(question),question_comparison=question_comparison(question),first_long_prompt_cpu_h100=q_control)


def render(d):
    n=d['question_families'];q='The cutoff arrived before the first complete article.'
    if n:
        s=d['question_result']['development_median'];v=s['matched_vs_other_rows']
        extra=d.get('question_comparison')
        if extra is None:
            rows=[]
            for name,sha in d['published_files'].items():
                if name.startswith('cpu-question/case-') and name.endswith('/result.json'):
                    assert digest(OUT/name)==sha
                    rows.append(read(OUT/name))
            assert len(rows)==n
            extra=question_comparison(rows)
        q=(f"On **{n} of 48** frozen articles, routing to the donor whose earlier verification used the same final question "
           f"saved **{v['mean']:+.2f} repair rows** per request compared with deliberately choosing the other donor. ")
        if extra:
            q+=(f"Against signed metadata, matching the question saved **{extra['matching_vs_signed_rows']:+.2f} rows**. "
                f"Changing the question strictly reversed the cheaper donor on **{extra['reversals']}/{n}** articles. ")
        q+="This small CPU sample tests the mechanism on those articles."
    short=d['short_cpu_vs_h100']; size=d['completed_short_tasks'];cur=short['current_counts'];hist=short['choices']['history'];
    answer=f'''# Five hours of two-worker KV-routing research

December 3, 03:00–08:00 Taipei. This handoff distinguishes measured two-H100 service, H100 verifier outcomes, simulated queues and local model runs through the deadline.

| Research question | Measured outcome | Implication |
|---|---|---|
| Can past verifier measurements improve placement on two physical cards? | **+0.461 ms** per eligible prefill versus signed-gap metadata on 17 independent articles, 95% article interval **+0.057 to +0.927**. Against row-level metadata the result was +0.107 ms (−0.824 to +0.842). L1 made the same choices. | Counterbalancing the cards preserved the effect on the first comparator. The typical prefill took 585 ms; perfect placement could save 0.91 ms on this cohort. |
| Does the frozen policy transfer? | On 96 disjoint articles at a larger cache budget, savings were **−0.60 repair rows** vs signed-gap metadata (−2.74 to +1.67). Past failure predicted absolute row difficulty by 42 percentage points but donor differences by only 2.8 points. | The 17-article result gives a conditional benefit. History’s broadly transferable signal is mostly shared across the workers. |
| What does a stronger systems baseline change? | Under simulated 70% load with measured card times, prompt-length and elapsed-service queue estimates saved **71.4 ms** of p95 versus counting jobs. With this queue held fixed, history cost 1.7 ms; giving an idle worker strict priority reduced the cost to 0.95 ms. | Use the stronger queue on both arms of a future live trial. The live count-queue trial increased client p95 by 57.5, 107.7 and 40.0 ms with history. |
| Does the architecture preserve answer quality? | On 16 dense/scored questions, the stricter verifier reproduced 31/32 complete donor outputs. Mean token F1 differed from dense by −1.04 points for a balanced donor mixture, with a one-sided lower bound of −3.13. | The original −1-point quality requirement remains open. |

## Measurements completed locally through the cutoff

The independent software-agent CPU audit completed {size['A']}/139 tasks in panel A and {size['B']}/141 in panel B. Across {short['tasks']} tasks, the current CPU and H100 verifier counts differed by {cur['mae']:.2f} repair rows on average over {cur['comparisons']} donor comparisons, with a maximum difference of {cur['max_abs']}. The fitted policy chose a different worker on {hist['different_choices']} of these tasks. Every published batch has a sealed pre-dispatch choice and a separate target file. [Cross-backend checkpoints](KV_BACKEND_CHECKPOINTS.md)

{q} Changing the final question preserved the earlier target value vectors by causal construction. The released natural trace repeated a complete final 32-token anchor in only 22/958 and 108/7,349 eligible round-robin arrivals at the two cache budgets. [Question checkpoints](KV_QUESTION_CHECKPOINTS.md) · [Natural anchor coverage](../results/kv/overnight_residency/question-coverage.json)

## Where to resume

Slurm **513894** completed all 384 requests across two H100s. The history arm increased p95 on each of the three paired arrival schedules. New history-only and reveal jobs on the 24 compositions also completed. Against signed metadata, history cost 6.33 extra repair rows at the primary threshold and saved 1.00 row at the secondary threshold. The extension is measuring wrapped QA and looking for input settings with enough recoverable work to justify more service timing. [Actual client results](../results/kv/overnight_residency/live-pilot-0-summary.json) · [Independent verifier outcomes](../results/kv/overnight_residency/multi-passage-measured.json) · [Extension journal](KV_DEC3_EXTENSION_JOURNAL.md)

[Full results, figures and exact collection commands](KV_OVERNIGHT_READOUT.md) · [Chronological research decisions](KV_OVERNIGHT_JOURNAL.md) · [End-of-window hashes and counts](../results/kv/overnight_residency/window-close.json)
'''
    REPORT.write_text(answer)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--wait',action='store_true');a=p.parse_args()
    if a.wait:
        while time.time()<END.timestamp():time.sleep(min(30,max(0,END.timestamp()-time.time())))
    d=snapshot()
    if not LOCK.exists():atomic_json(LOCK,d)
    render(d);print(d['completed_short_tasks'],d['question_families'],flush=True)
