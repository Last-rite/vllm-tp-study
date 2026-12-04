"""Seal the completed three-hour window and link each headline to a verified local artifact."""
from datetime import datetime,timedelta
from pathlib import Path
import subprocess
from analysis.kv_cache_residency import read,digest
from analysis.kv_overnight_receipts import verify
from analysis.kv_overnight_screen import OUT,atomic_json

START=datetime.fromisoformat('2026-12-03T08:00:31+08:00')
END=START+timedelta(hours=3)
DOCS=Path('docs')
IMPORTANT=('live-pilot-0-summary','natural-close-confirmation-results','natural-path-oracle-results',
    'natural-persistence-confirmation-results','natural-provenance-results','natural-guard-expansion-results',
    'natural-executor-calibration-results','natural-hybrid-executor-results','natural-kernel-trace-profile',
    'natural-kernel-trace-results','natural-high-reuse-population','natural-high-reuse-results','natural-high-reuse-forecast-results',
    'natural-anchor-service-results','natural-anchor-quality-results','natural-decode-survival-results','natural-mode-policy-results',
    'natural-fresh-mode-results','natural-recurring-mode-results','natural-calibrated-mode-results','natural-mode-choice-attribution',
    'natural-mode-repeat-sensitivity','backend-concordance','verified-job-ledger')
def main():
    now=datetime.now(START.tzinfo)
    if now<END:raise SystemExit('The research window is still open')
    current=verify();assert current==read(OUT/'verified-job-ledger.json') and not current['pending_collection']
    before=read(OUT/'window-hardware-ledger.json')
    paths=[OUT/(name+'.json') for name in IMPORTANT]
    paths += [DOCS/p for p in ['KV_DEC3_EXTENSION_REPORT.md','KV_DEC3_EXTENSION_JOURNAL.md','KV_DEC3_TEAM_REPRODUCTION.md','KV_TWO_GPU_RESEARCH_PLAN.md']]
    paths += [(DOCS/'figures'/p) for p in ['kv-dec3-light-load-path.png','kv-dec3-natural-donor-regret.png','kv-dec3-real-prefill-crossover.png']]
    profile=read(OUT/'natural-kernel-trace-profile.json');local=Path('../kv-overnight-residency-work')/profile['location']
    assert digest(local)==profile['sha256']
    dest=OUT/'dec3-extension-close.json';assert not dest.exists()
    atomic_json(dest,dict(start=START.isoformat(),requested_end=END.isoformat(),sealed_at=now.isoformat(),
        elapsed_seconds=(now-START).total_seconds(),source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        artifacts={str(p):digest(p) for p in paths},previous_ledger=digest(OUT/'window-hardware-ledger.json'),
        added_accounted_gpu_seconds=current['total_verified_allocation_gpu_seconds']-before['completed_gpu_seconds'],
        total_project_window_gpu_seconds=current['total_verified_allocation_gpu_seconds'],pending=current['pending_collection'],
        downloaded_profile=profile,withheld_repo_tool_pairs=388))
    print(dest)
if __name__=='__main__':main()
