# What verified interior KV reuse adds after an exact prefix hit

On four held-out OpenHands file views, adding verified interior reuse to ordinary prefix caching saved **75.21 ms of H100 prefill per worker alternative** on average. When each request was placed on the worker with the longest exact prefix, the saving was **68.31 ms per request**. That placement also picked the faster verified worker on all four issues. The study found a service benefit on these inputs and zero additional measured placement opportunity at their equal replay waits. [Held-out service results](../results/kv/openhands_loops/openhands-stock-decode-repeat-results.json) · [Placement calculation](../results/kv/openhands_loops/openhands-stock-decode-repeat-placement.json)

## Fixed-worker comparison

Each held-out prompt contained a 2,048-token interior repeat beyond both workers' exact prefixes. The same H100 ran both possible worker states sequentially. At each state we ran six order-balanced pairs after warmup, measuring host dispatch through GPU completion. The verified path paid for aligning donor keys, inspecting the current request and assembling fresh and reused rows. Prefix and donor creation, queueing, transport and decoding were outside the timers. The savings column is the median of the six paired ordinary-minus-verified times. The two time columns are separate medians. [Protocol](../results/kv/openhands_loops/matched-prefix-service-protocol.md) · [Raw timings and outputs](../results/kv/openhands_loops/openhands-stock-decode-repeat-raw.json)

| Issue | Worker | Exact prefix tokens | Reused interior rows / 2,048 | Ordinary prefix (ms) | Prefix + interior (ms) | Paired saving (ms) | Top tokens matching stock / 4 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Dask 8792 | 0 | 2,880 | 1,741 | 363.67 | 271.80 | 91.99 | 4 |
| Dask 8792 | 1 | 944 | 1,745 | 480.33 | 385.58 | 95.25 | 4 |
| Conan 13230 | 0 | 1,920 | 1,814 | 224.28 | 155.53 | 68.59 | 4 |
| Conan 13230 | 1 | 2,400 | 1,653 | 202.74 | 144.09 | 59.22 | 4 |
| Pydantic 5662 | 0 | 3,904 | 1,682 | 270.27 | 201.59 | 69.15 | 3 |
| Pydantic 5662 | 1 | 1,984 | 1,997 | 368.80 | 283.57 | 86.06 | 3 |
| MONAI 4775 | 0 | 2,032 | 1,348 | 264.24 | 211.84 | 52.87 | 4 |
| MONAI 4775 | 1 | 944 | 1,968 | 315.36 | 236.66 | 78.56 | 4 |

Verification finished faster in **48/48 paired rounds**. The eight worker alternatives represent four requests. The issue-level mean savings, averaging both possible workers within each issue, were 93.62 ms for Dask, 63.91 ms for Conan, 77.61 ms for Pydantic and 65.71 ms for MONAI. Dividing each worker's paired saving by its own ordinary-prefix median and then averaging gives a 24.8% reduction. These are warm service measurements on selected file views with resident donor KV. The complete trace contains 295 dual-donor opportunities among 114,461 arrivals for this particular leading span. [Selection frame](../results/kv/openhands_loops/openhands-cumulative-prefix-design.json)

## What this says about scheduling

Consider MONAI. Worker 1 reused 620 more interior rows than worker 0, but worker 0 already held 1,088 more exact-prefix tokens. Verified service took 211.84 ms on worker 0 and 236.66 ms on worker 1. Preferring the donor with more accepted interior rows would have cost 24.82 ms at equal waits. Across all four issues the worker with the longest prefix also had the lower verified median. Even a scheduler given the measured medians in advance could not improve placement over that rule here. We used replayed worker states and ran no learned router or live two-GPU queue in this experiment. [Worker-choice audit](../results/kv/openhands_loops/openhands-stock-decode-repeat-placement.json)

## Numerical controls and quality

The original failed case, Moto 6913, let us isolate a baseline effect. Stock dense versus stock prefix continuation on the same H100 differed by up to 0.71875 in BF16 and 0.000296 in FP32. At a common split, stock prefix and forced all-fresh packed execution had identical logits and KV states in both precisions. On a second Moto issue the default decoder produced differing later logits from two numerically identical prefill caches. Replaying from the same native cache gave identical results. Pinning math attention during the three validation-only decode steps made the packed and ordinary continuations agree. The timed prefills kept their usual kernels. All six qualification alternatives and all eight held-out alternatives then passed the zero-error cache and all-fresh logit controls. [Precision diagnostic](../results/kv/openhands_loops/openhands-full-prefix-precision-results.json) · [Independent stopped qualification](../results/kv/openhands_loops/openhands-matched-prefix-service-results.json) · [Engineering journal](KV_CUMULATIVE_PREFIX.md)

With genuine interior reuse enabled, the top token agreed with ordinary prefix in **30/32** comparisons. Both disagreements occurred on Pydantic. Worker 0 differed at the fourth checked prediction and worker 1 differed on the first prediction after the prompt. The longest-prefix placement had 15/16 agreements. All later checks fed both executions the same ordinary-prefix continuation tokens. A free-running agent can take a different action after a changed token, so downstream tool-call or task accuracy remains open. [Per-position output metrics](../results/kv/openhands_loops/openhands-stock-decode-repeat-raw.json)

## Next test

First, measure whether the output changes alter the tool name, arguments or task outcome, and evaluate a stricter verifier threshold on an independent calibration set. For the placement question, the four held-out workers' within-issue prefix-length gaps were 480 to 1,936 tokens. Target an independent panel with comparable prefix lengths, record the full screening denominator, and keep execution mode fixed to verified reuse on both workers. Freeze metadata-only and history-assisted placements before focal timing, then compare them under matched arrival load on two GPUs. A retrospective count in the existing 46-arrival screen found 19 arrivals from 17 issues with a prefix gap at most 256 tokens. Applying the current eligibility bound and excluding these two cumulative panels leaves only five arrivals from four issues at that cutoff. A larger independent trace would give a stronger test of history.

## Reproducing the summaries

From the research checkout, with the existing pilot environment and archived receipts, these local commands regenerate all three analyses. The service report checks all recorded rounds and the signed, paired differences. Raw prompts stay in the private token bank.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
py=../kv-e1-inputs/.pilot-env/bin/python
"$py" -m analysis.kv_openhands_full_precision report
"$py" -m analysis.kv_matched_prefix_service report
"$py" -m analysis.kv_stock_decode_repeat report
```

Jobs 515872, 515876 and 515883 used 40, 16 and 70 seconds on one H100 each, respectively. That totals 126 GPU-seconds, approximately 1.75 SU at the project's accounting rate. [Full-model receipt](../results/kv/openhands_loops/openhands-full-prefix-precision-accounting.json) · [Qualification receipt](../results/kv/openhands_loops/openhands-matched-prefix-service-accounting.json) · [Final timing receipt](../results/kv/openhands_loops/openhands-stock-decode-repeat-accounting.json)
