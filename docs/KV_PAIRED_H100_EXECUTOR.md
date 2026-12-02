# First H100 timing of the two-donor routing policy

**The packed executor passed. The measured benefit of the weighted latest failed-fraction router over metadata was 0.059 ms per request on the 24-article test, a 0.17% reduction in mean prefill time.** The policies chose the same worker 22 times. Both changed placements helped, and one supplied 85% of the total saving. The paired 95% article-bootstrap interval is [0.000, 0.170] ms. This is a batch-one service-time experiment with one physical H100 and two local donor states. A two-GPU p95 time-to-first-token comparison remains open.

## Experiment and results

Qwen3-8B BF16 ran through all 36 blocks. Each request ran fresh through block index 4, where its visible question tokens anchored the current verifier. The upper 31 blocks ran Q projections and MLPs on the packed active rows. Each packed query retained its original rotary position and could attend to the appropriate causal prefix of the complete fresh-plus-donor K/V. Each run returned a full, decode-ready KV cache. We alternated donor order, timed eight A/B pairs and eight A/A controls per request, and excluded warmups. In all there were 960 timed prefills across the two allocations. Dense and full-shape reference forwards, controls, profiling and answer decoding were additional untimed operations.

| Cohort | Requests | History changed placement | Metadata mean ms | History mean ms | Mean saved by history |
|---|---:|---:|---:|---:|---:|
| SQuAD validation, selected independently of placement | 4 | 1 | 35.532 | 35.959 | −0.427 ms |
| SQuAD validation, deliberately selected policy disagreements | 2 | 2 | 36.810 | 36.352 | +0.458 ms |
| SQuAD test, one request per article | 24 | 2 | 35.244 | 35.185 | +0.059 ms |

The final cohort spans all 24 test articles in the pinned N42 export. We selected one hash-ranked eligible request per article using public request length and donor-origin requirements. We froze all 24 before seeing any of these timings. The frozen N42 model, cutoff and split were used previously in row-count studies. The sample represents two resident, distinct donors, idle queues, prompts of at most 1,024 tokens, and available history. The two validation cohorts have distinct selection rules and should remain separate.

| Test article where placement changed | Metadata donor and time | History donor and time | History saving | Median absolute A/A difference |
|---|---:|---:|---:|---:|
| Nikola Tesla | A, 29.712 ms | B, 29.504 ms | +0.209 ms | 0.016 ms |
| Construction | B, 38.959 ms | A, 37.741 ms | +1.218 ms | 0.042 ms |

Across all test articles the mean absolute service-time difference between donors was 1.092 ms. Much of that difference was already visible to metadata. Choosing a faster donor on four repeats and evaluating it on the opposite four, in both directions, gave an estimated 0.053 ms of opportunity above metadata. This cross-fitted diagnostic is noisy and can fall below a policy's point estimate. Across the test articles, the average of each article's median absolute A/A difference was 0.037 ms. This describes repeat noise; the all-article policy uncertainty comes from resampling articles. Removing Construction leaves a policy saving of 0.009 ms per request.

Rows alone did not specify cost on this backend. In the validation pilot, Warsaw's A used 514 upper rows and B used 512. A was 1.707 ms slower, and history chose A. On Amazon Rainforest, B used six fewer rows than A and was 0.170 ms slower. Kernel shape boundaries are a possible explanation; no kernel attribution was measured. These cases motivate calibrating cost as a function of both total and active lengths on development data.

## Correctness and quality

* Both jobs reproduced the fixture's two active rows for A and four for B, with the expected causal visibility. Hooks counted the actual Q-projection and MLP input lengths in every block. On real requests the selected query positions at the first packed block had zero attention to future keys.
* All-fresh and identical-donor controls passed. Every tested masked donor matched its full-shape counterpart **exactly** on the last-row logits, including all 60 QA donor runs. Capped greedy continuations (32 tokens or EOS) also matched the corresponding full-shape reference throughout. Repeated dense controls and causal padding established a numerical envelope before each comparison; the observed packed/reference logit error was zero.
* On the 24 test articles, dense, metadata and history each scored **83.33 exact match and 90.76 token F1** on a 100-point scale. Two donor answers had different text from dense with unchanged scores. Thirty QA prompts across the pilot and replication do not establish the population-level one-point F1 noninferiority requirement.
* The archived policy predictions came from N42, which used a different attention computation path. The pilot audit found zero to three rows' difference in active passage counts per donor versus the old export. The timed executor applies its own eager current verifier once, and packed and full-shape gates agreed on this stack.

## Scope and decision

The timed interval is synchronized host wall time from pre-tokenized input through fresh verification, active selection, upper computation, donor K/V gather/scatter, cache construction and next-token logits. The fixed donor copies were resident on GPU and already aligned and key-rotated for this target before the clock began. CPU routing, span alignment, that target-specific key rotation, queueing, interdevice placement, streaming and decoding latency are excluded. CUDA component samples use a separate diagnostic forward. The benchmark has no matched production dense timing baseline. It therefore does not establish a speedup over ordinary prefix caching.

Proceed to a workload with more unresolved donor choices before a live two-H100 benchmark. The next candidate is chronological tool-output reuse with a prompt-only anchor rule, freshly calibrated before dispatch testing. Use development timings to compare a calibrated service-time predictor with the present linear row-gap objective. Keep metadata + queue as the main baseline and preserve unconditioned requests in the denominator. The present evidence supports real donor-dependent timing and a functioning packed path; it gives little evidence for a material service-time advantage from history on SQuAD.

## Engineering journal and replay

1. Fixed the checks, input selection and timing protocol in `d4cb92c`. Used the executor owner's full-shape reference at `7f972f4e1e7d5b3bf8cecfb2ae7b9ab6a366aa6f` and Qwen checkpoint `b968826d9c46dd6066d109eabc6255188de91218`. Reused the isolated reference environment and its first checkpoint shard. Staged four missing shards, about 12.4 GB, in the trial's model directory. Both compute jobs verified the five official SHA-256 values and all other inputs. All model execution on Nano5 was through Slurm in the dev partition.
2. The CPU FP32 mock checked both donor masks, the learned-verifier threshold operation, all-fresh execution, actual per-layer shapes, causal keys and four-token decoding. Committed the packed implementation in `7bbb84c` prior to the first allocation. Job 513057 completed in 45 seconds on one H100.
3. After inspecting the six-case validation result, froze the separate one-per-test-article replication at `c5601b8` before timing. Job 513062 used the same executable and checkpoint and completed in 93 seconds on one H100. Combined allocation was **138 H100-seconds**. No two-GPU job was submitted.
4. Copied the raw results and verified their SHA-256 against the remote originals. CPU replay checks per-layer counts, masks, gate status, completion counts, AB/BA order, paired timings and the article-weighted estimates. [Pilot raw files](../results/kv/paired_executor/run-513057/) · [Test raw files](../results/kv/paired_executor/test-articles/run-513062/) · [Pilot input protocol](../results/kv/paired_executor/protocol.md) · [Replication protocol](../results/kv/paired_executor/test-articles/protocol.md)

Reproduce the summaries locally from the checkout root:

```bash
export OPENBLAS_NUM_THREADS=1
PY=../kv-e1-inputs/.pilot-env/bin/python
"$PY" -m analysis.kv_paired_report results/kv/paired_executor/run-513057
"$PY" -m analysis.kv_paired_report results/kv/paired_executor/test-articles/run-513062
"$PY" -m unittest discover -s tests -p 'test_kv*.py'
```

For the tiny CPU executor check, place the pinned executor file in a scratch directory and put that directory on the Python path. The integration uses the teammate's source verbatim:

```bash
refdir=$(mktemp -d)
git show 7f972f4e1e7d5b3bf8cecfb2ae7b9ab6a366aa6f:harness/kv_executor.py > "$refdir/kv_executor.py"
PYTHONPATH="$refdir" OMP_NUM_THREADS=2 "$PY" harness/kv_paired_run.py --cpu --fixture tests/fixtures/kv_handoff.json
```

The expected terminal line starts with `CPU FP32 fixture passed`. The two output directories include the submission input checksums, job log, Slurm accounting, outputs and output checksums.
