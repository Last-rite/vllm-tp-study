"""Seal the later studies against the same five-hour measurement deadline."""
from datetime import datetime
from pathlib import Path
import time

from analysis.kv_cache_residency import digest, read
from analysis.kv_identified_quality import report as identified_quality
from analysis.kv_overnight_closeout import END
from analysis.kv_overnight_screen import OUT,atomic_json


ROOT=OUT/'identified-quality'
SEAL=OUT/'window-supplement.json'
REPORT=Path('docs/KV_OVERNIGHT_HANDOFF.md')


def build():
    if time.time()<END.timestamp():raise ValueError('research window is still open')
    if SEAL.exists():
        seal=read(SEAL)
        for name,sha in seal['files'].items():assert digest(OUT/name)==sha
        return seal
    cutoff=END.timestamp();files={}
    primary=('physical-swap-result.json','capacity-transfer-results.json','queued-repair-results.json',
             'progress-h100-rehearsal.json','arrival-pattern-results.json','feedback-lag-results.json',
             'multi-passage-pair-results.json','multi-passage-cohort.json','multi-passage-fit.json',
             'multi-passage-functional.json','multi-passage-metadata-lock.json','joint-opportunity-results.json',
             'start-survival-results.json','exact-tie-ceiling-results.json','near-tie-ceiling-results.json',
             'near-tie-placebo-results.json','timing-precision-results.json','multi-origin-control-results.json',
             'pin-pressure-results.json','question-threshold-results.json','multi-passage-online-results.json',
             'within-passage-conflict-results.json','online-roster-results.json','multi-dispatch-cost-results.json',
             'multi-passage-forecast-error-results.json','multi-qa-feasibility-results.json',
             'multi-qa-invariance-results.json','multi-qa-logistic-bound-results.json',
             'wrapped-quality-policy-lock.json','wrapped-quality-policy-results.json','identified-quality/fit.json',
             'quality-0-answers.json','quality-1-answers.json','live-pilot-0-submission.json','live-pilot-0-summary.json','live-pilot-0-accounting.json',
             'multi-passage-measured.json','multi-passage-choice-lock.json','multi-qa-h100-choice-lock.json',
             'multi-qa-h100-results.json',*(f'multi-qa-part{i}-accounting.json' for i in range(4)))
    for name in primary:
        path=OUT/name
        if not path.is_file() or path.stat().st_mtime>cutoff:continue
        files[name]=digest(path)
    for pat in ('case-*/decision.json','case-*/A.npz','case-*/B.npz'):
        for path in ROOT.glob(pat):
            if path.stat().st_mtime<=cutoff:files[str(path.relative_to(OUT))]=digest(path)
    quality=identified_quality(cutoff,write=False)
    for p in ROOT.glob('case-*/decision.json'):
        if str(p.relative_to(OUT)) in files:
            entry=read(p)
            assert entry['fit']==files['identified-quality/fit.json']
            for w in 'AB':assert entry['prior'][w]==files[str((p.parent/(w+'.npz')).relative_to(OUT))]
    from analysis.kv_overnight_receipts import verify
    actual=verify(cutoff)
    ledger=OUT/'window-hardware-ledger.json'
    atomic_json(ledger,actual)
    files[ledger.name]=digest(ledger)
    seal=dict(deadline=END.isoformat(),collected=datetime.now().astimezone().isoformat(timespec='seconds'),
              files=files,quality=quality,completed_jobs=actual['completed_jobs'],allocated_gpu_seconds=actual['completed_gpu_seconds'],pending_jobs=list(actual['pending_collection']))
    atomic_json(SEAL,seal)
    return seal


def render(seal):
    # The main handoff can be regenerated before this command without duplicating this section.
    marker='<!-- later-window-findings -->'
    current=REPORT.read_text().split(marker)[0].rstrip()
    qa=seal['quality']['results']['development_median']['mse']
    lo,hi=[100*x for x in qa['mean_f1_difference_bounds']]
    q=(f"On the 16 GPU-scored questions the history router’s sample mean F1 difference from dense was {lo:+.2f} points. "
       f"The 95% upper bound on the probability of an article losing any F1 was {100*qa['exact_any_loss_probability_upper']:.1f}%. "
       if not qa['unknown_f1'] else
       f"The history router’s sample mean F1 difference from dense remained between {lo:+.2f} and {hi:+.2f} points at the cutoff. ")
    q+="The archive supplies the two H100 answers for each question. The local BF16 verifier supplies any choices needed to distinguish them."
    text=f"""

{marker}
## Later findings and next hardware decision

* **Timing and coverage.** At the same mean rate, replaying released RAGPulse interarrival shapes reduced ties in the remaining-work queue to 5.3%, compared with 17.4% under exponential timing. The p95 savings estimate under released timing was +4.84 ms (−8.23 to +19.73). In a separate whole-trace model, delaying all completions by eight intervening arrivals cut the small-cache round-robin opportunities from 958 to 432 and the large-cache count from 7,349 to 6,542. [Arrival and feedback figure](../figures/kv_overnight_arrivals.png)
* **Routed QA.** At the stricter threshold, signed metadata selected a dense-equivalent answer sequence on all 16 questions. Row-level metadata did so on 15. {q} [Policy-specific quality at cutoff](../results/kv/overnight_residency/window-supplement.json)
* **A better test of the research policy.** On 24 new-session two-passage requests, incorporating the second passage changed the signed metadata decision on six requests and the row-level decision on eight. Both aggregate comparators were fitted on 39 other articles. All 48 support article titles are new to this experiment, while the released passage IDs were previously studied. The genuine H100 decisions were sealed before the H100 target reveal. At 64K under the modeled 70%-load queue, none of the 24 had the same donor histories at a tie. The dynamic stream supplied at most 23 mutually disjoint new-session examples at 25% load, six at 70% and one at 95%. Requiring both focal passage IDs to be unseen in the earlier 177 articles left zero at all three loads. On the 24 controlled requests the H100 history router cost 6.33 extra rows versus signed metadata. Physical service time for these compositions remains unmeasured. [Teammate instructions and input provenance](KV_MULTI_PASSAGE_HANDOFF.md)

On the four frozen 32-arrival schedules, an exhaustive scheduler with access to future service times could improve p95 by **at most 0.12%** when it obeyed the stronger queue on non-ties. Giving it free choice when estimated backlog differed by up to 32 ms left those optima unchanged. Under the full released arrival stream at 70% modeled load with a 64K cache, only **300/34,987** requests had both usable histories and a queue tie. The first calculation uses physically measured service on 17 fixed articles. The second uses modeled service on naturally ordered request geometries. The recovered live pilot used a count queue and increased p95 on all three seeds. [Queue bounds](../results/kv/overnight_residency/near-tie-ceiling-results.json) · [Joint opportunities](../results/kv/overnight_residency/joint-opportunity-results.json) · [Frozen comparison](../results/kv/overnight_residency/progress-h100-design.md) · [Checksums of later evidence](../results/kv/overnight_residency/window-supplement.json)
"""
    REPORT.write_text(current+text)


if __name__=='__main__':
    seal=build();render(seal)
    print(len(seal['files']),'late artifacts verified')
