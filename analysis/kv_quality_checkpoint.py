"""Publish identified F1 bounds when a real wrapped-history decision becomes available."""
import argparse
from datetime import datetime
from pathlib import Path
import time

from analysis.kv_identified_quality import ROOT, report
from analysis.kv_cache_residency import read


def update():
    decisions=list(ROOT.glob('case-*/decision.json'))
    previous=read(ROOT/'report.json') if (ROOT/'report.json').exists() else {'decisions':{}}
    if len(decisions)==len(previous['decisions']):
        return
    result=report()
    journal=Path('docs/KV_OVERNIGHT_JOURNAL.md')
    with journal.open('a') as f:
        for threshold,policies in result['results'].items():
            marker=f'<!-- identified-quality-{threshold} -->'
            if policies['mse']['unknown_f1'] or marker in journal.read_text():
                continue
            primary=policies['mse'];control=policies['l1']
            m=100*primary['mean_f1_difference_bounds'][0]
            l=100*control['mean_f1_difference_bounds'][0]
            lo=100*primary['one_sided_bootstrap_lower'];risk=100*primary['exact_any_loss_probability_upper']
            f.write(f"\n{marker}\n## {datetime.now():%H:%M} · Reconstructed verifier decisions identify routed QA at the {threshold} threshold\n\n"
                    f"Both donors had identical F1 on {primary['choice_independent_f1']} of 16 articles. For the remaining article the router used real earlier wrapped CPU verifier measurements, and the selected answer had already been generated on the H100. "
                    f"Across all 16 articles, margin plus MSE differed from dense by **{m:+.2f} F1 points** and margin plus L1 by **{l:+.2f}**. "
                    f"The empirical one-sided lower bound for MSE was {lo:+.2f} points. The exact upper bound on the population frequency of any F1 loss was {risk:.1f}% under independent-article sampling. "
                    f"[Selected routes and quality bounds](../results/kv/overnight_residency/identified-quality/report.json)\n")
    print(datetime.now().isoformat(timespec='seconds'),len(decisions),'sealed QA decisions',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--until');args=p.parse_args()
    deadline=datetime.fromisoformat(args.until).timestamp() if args.until else time.time()
    while True:
        update();left=deadline-time.time()
        if left<=0:break
        time.sleep(min(25,left))
