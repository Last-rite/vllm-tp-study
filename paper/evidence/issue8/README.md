# Tracing the source of OpenHands donors

The [summary](summary.json) gives the denominators for the primary OpenHands cohort, counts distinct arrivals with eligible donors, and identifies the source and target records for Figure 1. The attempt distribution and concentration counts in §4.1 use all 41,148 admitted turns. An attempt is a recorded trajectory on one issue. The dataset can reuse a run-configuration label across distinct trajectories.

The audit replays the original clock up to the relevant arrivals. For each eligible worker, it checks the donor's completed write, source issue, worker, exact prefix length and full stored donor token sequence against the original dispatch packet. It then compares the source and target trajectory IDs. A turn counts once even when both workers hold donors. The selected-action count includes only turns where Joint chose verification. The placement-change count compares Joint's worker with Local's on the same snapshot.

To reproduce the [summary](summary.json), use the prepared OpenHands research checkout at commit `844c5ae33628b6382c6fbb68e1f3e013f1e0e045` with its original sibling input directories and Python environment. The script reads the saved replay clock, tokenized views, dispatch and pilot packets, and original trajectory shards. With the paper worktree next to the research checkout, run the following commands from the research checkout.

```bash
PYTHONPATH="$PWD" ../kv-e1-inputs/.pilot-env/bin/python \
  ../kv-paper-final/paper/evidence/issue8/trace_attempts.py > /tmp/kv-openhands-attempt-check.json
diff -u ../kv-paper-final/paper/evidence/issue8/summary.json /tmp/kv-openhands-attempt-check.json
```

The within-session sliding-window observations in §5 come from a separate CPU study. Its summary includes 1,499 contributing SWE-agent sessions and 39,725 steps from a sample of 1,500 trajectories. It reports a fraction of prompt tokens matched at message granularity. [Replay protocol](https://github.com/Last-rite/vllm-tp-study/blob/685944fe204763aef91ce156025ba2215a3871eb/docs/KV_TRUNCATION_REPLAY.md) · [Per-policy summary](https://github.com/Last-rite/vllm-tp-study/blob/685944fe204763aef91ce156025ba2215a3871eb/results/analysis/kv_truncation/summary.json)
