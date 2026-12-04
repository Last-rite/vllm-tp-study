# OpenHands paired worker and mode comparison

## Results from two H100s

On all 29 fresh requests where joint selection (B) disagreed with the only-donor fallback, mean prefill fell from **297.53 to 206.37 ms**, a saving of **91.16 ms (30.6%)**. B won on 24 requests. The 95% descriptive bootstrap interval, resampling 28 whole issues, was **59.97–126.47 ms**. Reversing logical-worker assignments across the physical cards gave 90.58 and 91.75 ms saved. These are matched, idle-worker prefill measurements. [Per-arrival results and sensitivity checks](../results/kv/openhands_final/timing.json)

| Decision | Comparison | Timed / eligible | B faster | Mean prefill saved |
|---|---|---:|---:|---:|
| Keep ordinary prefill on the native worker | B versus fallback to the sole donor | 23 / 23 | 22 / 23 | +116.19 ms |
| Select the other of two usable donors | B versus keeping Dynamo’s donor | 6 / 6 | 2 / 6 | −4.78 ms |
| Move to the sole donor on the other worker | B and fallback versus Dynamo plus local mode selection (A+) | 24 / 141 | 23 / 24 | +71.27 ms |

![Paired prefill savings for each measured OpenHands decision, including losses.](figures/kv-openhands-final.png)

An available donor could supply at most 2,048 interior rows. On 20 of the 23 decisions to stay, switching would have sacrificed at least that many exact-prefix tokens. Staying was faster on **all 20**, averaging **129.59 ms saved**. The other three stays saved 26.84 ms on average, with one loss. On all 141 shared moves the exact-prefix sacrifice was less than the donor span. This pattern supports accounting for ordinary prefix work before moving to a donor. A simple comparison of token counts also explains many of the learned policy’s choices. The six donor-to-donor changes provide no evidence of faster donor ranking on this cohort.

### How large is the effect on the workload?

All **41,148 admitted requests** count in the denominator, including agreements. The 29 disagreements contributed a total of 2.64 seconds saved against the fallback, or **0.0642 ms per admitted request**. The descriptive whole-issue interval is 0.0338–0.0978 ms. Removing any one repository leaves 0.0521–0.0743 ms saved, and removing any single issue represented in the timing panel leaves 0.0563–0.0647 ms. The unchanged paths contribute zero to the paired GPU difference. We did not time their absolute latency.

Relative to **A+**, B saved an estimated **0.2435 ms per admitted request**. All six donor-to-donor decisions were timed. The estimate uses the 24 sampled shared moves to represent 141, giving a 95% finite-population sampling interval of **0.2124–0.2747 ms** under the prespecified hash sampling design. That interval describes uncertainty from the sampled shared moves on this trace. These 11 repositories had appeared before, while the validation issues were held out. The frozen history policy C took the same action as B throughout the admitted holdout. [Population and tie sensitivity](KV_OPENHANDS_FRESH_CPU.md)

On a local i5-13420H, the measured decision code took a median of **15.42 µs per admitted request for B**, **6.29 µs for A+**, and **0.04 µs for the fallback** across six complete passes. Action outputs on all 310 donor-eligible inputs matched the sealed decisions. The timed section starts after upstream routing and cache lookup. It uses a common ordinary fast path for the 40,838 requests without a donor. The incremental CPU cost versus fallback was approximately 15.38 µs, compared with the 64.25 µs of GPU service saved per request. The measurements used different hosts; the paper should report them separately. Client latency, queueing, cache evolution and downstream agent task success were outside this experiment. [CPU measurements and run order](../results/kv/openhands_final/cpu-overhead.json)

### Tool outputs and numerical controls

| Bounded next tool action on 29 primary requests | Ordinary on Dynamo’s worker | A+ | Only-donor fallback | B |
|---|---:|---:|---:|---:|
| Schema-valid complete action | 25 | 25 | 26 | 25 |
| Hit 256-token cap | 4 | 4 | 3 | 4 |
| Exactly matched the recorded action | 2 | 2 | 2 | 2 |

Among the 25 requests where B and the fallback both produced valid calls, they selected the same tool names on all 25 and identical full arguments on 20. B hit the cap on one request where the fallback completed; ordinary prefill also hit the cap on that request. Compared with ordinary prefill, B matched the full action on 24 of their 25 mutually completed requests. The recorded call is one possible historical action, and we did not execute any calls. The measurements support a prefill claim and leave task-quality equivalence open. [Per-route tool checks](../results/kv/openhands_final/quality.json)

All **118/118** forced-fresh worker/card checks matched ordinary prefill exactly in the tested KV state and diagnostic logits. Both physical cards agreed on every accepted-row count. Nano5 job **516509** completed in **391 seconds on two H100s**, for **10.86 SU**, below the **11.67 SU** ceiling and above the planning estimate of 7–9 SU. This leaves approximately **3.0 SU** from the 13.9 SU local ledger estimate, subject to independent account activity. [Numerical controls](../results/kv/openhands_final/numerical-controls.json) · [Slurm receipt and checksums](../results/kv/openhands_final/allocation.json)

## Before collecting outcomes

The [experiment split](KV_FINAL_GPU_EXPERIMENT_SPLIT.md) defines the population, hash sample and budget. The local replay reconstructed all 310 donor-eligible fresh arrivals and checked each sealed decision. The device panel has 53 distinct arrivals and 52 distinct token sequences. Two trajectories from pandas issue 51605 render the same prompt but offer different cached prefixes. Both are retained at their observed frequency. The primary cohort contains all 29 joint-versus-fallback disagreements. The secondary cohort samples 24 of the 141 shared moves. [Panel and state hashes](../results/kv/openhands_final/panel.json)

Run one two-H100 dev job capped at seven allocated minutes. Both cards use the earlier service receiver with one warmup and four synchronized repetitions per selected action, reversing action order across repetitions, cases and cards. Within each arrival, average the two within-card differences of medians. For quality, decode every distinct primary action plus ordinary prefill on Dynamo's worker, assigning all alternatives for one request to the same card, with the original 256-token limit. Check complete tool names and arguments against the transcript schema. Keep raw prompt text, generated arguments and model weights outside Git.

Report wins and losses, the mean difference per disagreement and per admitted request, physical card sensitivity, and leave-one-issue and leave-one-repository-out checks. Verify the forced-fresh KV and logit controls on each tested verification route. Retain failed controls explicitly and report any coverage loss. For the secondary service estimate, weight each sampled shared move by 141/24. Use a finite-population sampling interval for this component. The primary cohort is a census of disagreements on the sealed trace, so its descriptive issue bootstrap describes between-issue variation. It does not measure sampling uncertainty in which of these 29 cases were timed. Separately time the decision code on CPU using the fresh donor snapshots and the natural prevalence of the common ordinary path. Cache reconstruction, tokenization, upstream Dynamo and client queuing are outside the scope of this incremental policy timer.

The latest parent-job accounting still ended at 516437 before submission. The installed wallet command again reported that its location had changed. The 13.9 SU planning balance remains an allocation-based estimate. Maximum exposure for this experiment is 11.67 SU.

## CPU observation during the allocation

Before reading target timings, the 23 decisions to stay had a median of 3,360 additional exact-prefix tokens on the native worker. The 141 decisions where B and the fallback both moved had a median difference of 96 tokens. The ranges were 1,648–7,616 and 0–1,392 respectively. A descriptive check compares each prefix loss with the known 2,048-token donor span. On 20 of the 23 stays, the loss was at least as large as the entire donor. On none of the 141 shared moves was it that large. This supplies an observable explanation for many decisions and limits what can be attributed specifically to learning. The registered primary comparison remains against the only-donor fallback.

## Reproducing the analysis

For the sealed protocol and immutable receiver inputs, use commit `b7c463a`. The device received prompt tokens and pre-dispatch actions; all joins to recorded tool calls and schemas run locally. Source trajectories and raw bounded completions stay in their private working directories. With the local inputs and runtime used for the original studies, the following commands rebuild the panel and read the downloaded allocation. They do not submit a Slurm job.

```bash
export CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONPATH=../kv-four-arm-work/runtime:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
py=../kv-e1-inputs/.pilot-env/bin/python
"$py" -m analysis.kv_openhands_final
"$py" -m analysis.kv_openhands_final_report
python -m analysis.kv_openhands_final_plot
```
