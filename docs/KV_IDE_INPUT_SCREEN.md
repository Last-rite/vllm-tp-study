# Screening short editor requests for two-worker routing

## Protocol recorded before the cache replay

Compare two open sources. RealHumanEval supplies recorded autocomplete suggestions from a controlled user study. Use the complete autocomplete CSV in timestamp order. Crowd Code 0.1 records edits during development of Jasmine. Use a deterministic discovery sample of 128 of the 349 released recordings, ranked by SHA-256 of `ide-screen-v1/` plus their source path. Reserve the other 221 recordings. Replay each sampled recording independently from empty caches, in recorded event order. The release provides editor events. Model one inline completion immediately after a reconstructable Python edit, throttled to at most one per second per recording. The release does not report actual completion invocations. Keep raw text local.

For both, build the common prefix–suffix–middle completion input with the study's Qwen tokenizer, at most 2,560 tokens on either side of the cursor. This bounds the prompt at 5,123 tokens and leaves room for the usual 32-token verification anchor. Count the first 512- and 2,048-token block of the right-hand code, using the existing two-worker prefix cache and donor banks, 32,768 tokens per worker for each cache type. A usable donor needs an identical block under a different preceding context and a worker prefix that does not overlap it. Scope Crowd Code donors to the same recording and file, and RealHumanEval donors to the same participant and task. Use a neutral balanced assignment and distinguish ties in the exact prefix length from cases where only the strictly shorter-prefix worker has the donor. Count geometrically qualified history separately. No model outputs, edits after the trigger, or timing outcomes enter the router.

Use this as an opportunity screen. It cannot determine row acceptance, prefill savings, or queueing. Keep every rendered arrival in the denominator. A short request with no viable block still counts.

## Discovery results

The Crowd Code sample yielded 6,410 reconstructed completion prompts across 75 of the 128 sampled recordings. The remaining 53 contributed no eligible Python triggers. The median was 2,373 Qwen tokens, the 90th percentile was 3,924, and the maximum was 5,123. OpenHands had a median of 8,138 and a minimum of 4,013 across the 36 deliberately selected rereads. Crowd Code retained repeated arrivals, with 6,138 distinct prompt hashes summed within recordings. The median gap between modeled calls within a recording was 2.266 seconds. That gap supports an interactive idle-service test. A queueing test needs overlapping streams or a declared offered-load schedule. [Crowd Code release](https://huggingface.co/datasets/p-doom/crowd-code-dataset-0.1) · [OpenHands results](KV_FOUR_ARM_SCALE.md)

RealHumanEval supplies actual autocomplete interactions from a controlled study. The pinned CSV has 5,204 data rows. Its release card describes 5,207 suggestions. Our common Qwen rendering has median 106, 90th percentile 316 and maximum 734 tokens. None fits a 512-token right-hand candidate plus the required tail. Even a real stream with thousands of completions can be too short for this verifier. [RealHumanEval dataset and collection](https://huggingface.co/datasets/hsseinmz/realhumaneval)

| Crowd Code counter across all 6,410 arrivals | 512, balanced placement | 512, prefix affinity | 2,048, balanced placement | 2,048, prefix affinity |
|---|---:|---:|---:|---:|
| Right-hand block and anchor fit | 3,614 | 3,614 | 810 | 810 |
| Distinct-context donor available | 1,726 | 1,648 | 324 | 305 |
| Prior observation possible for the same resident donor | 858 | 1,006 | 129 | 166 |
| Exactly one donor and both workers have equal exact-prefix length | 409 | 194 | 97 | 5 |

Each worker has its own 16-token-block exact-prefix cache. The two placement controls distribute arriving requests either by balanced request count, or by longest available exact prefix with balanced request count for ties. Both controls update their own worker state after each arrival. Both assume the earlier request completed before the next arrival. Earlier eligible checks are counted as potential observations. Their rejection rates require model execution. Each recording starts cold. Under prefix affinity at 512, all 194 one-donor prefix ties were at zero complete cached prefix blocks. The default tie-break chose the worker without the donor 43 times. On the balanced chronology, 409/6,410 arrivals had one donor and equal exact-prefix lengths, versus 96/4,219 on the earlier balanced Doc2Dial chronology. These are placement opportunities. The richer worker can still lose if its verification costs more than ordinary prefill.

The editor recorder writes UTF-16 offsets and escapes newlines and tabs. A literal backslash escape can be ambiguous. Reconstructed buffer bounds and 13,019 nonempty recorded selections matched. On discovering a bounds or selection mismatch we stopped using that file until a new full snapshot. Across 33,200 Python edit events, 8,855 edits had missing or invalid state, 108 were no-ops, and throttling suppressed 17,827. As a stricter sensitivity check, we removed every recording/file pair in which we ever detected a reconstruction mismatch and replayed the surviving arrivals from cold. This kept 4,843 calls. Prefix affinity still produced 1,204 donor opportunities, 730 possible histories, and 99 one-donor equal-prefix events. The published data cover the developers of one project. One contributor supplied 179 of the 194 equal-prefix events on the main affinity replay. A held-out recording from the same contributor tests replication within this project. A claim about developers in general needs additional contributors. [Recorder implementation](https://github.com/p-doom/crowd-code/tree/b5660c40c9a37207d8f920e8681045df60811b0c/src)

## What the existing scheduler actually did

Keep the coding-study text estimator and its 3.16 ms history-veto margin frozen. Give the local comparator and the joint policy the same estimator, both workers' ordinary prefix paths and the same cache snapshot. Use a longest-prefix reference with the replay's deterministic tie-break. This screen does not run the NVIDIA routing binary. It counts decisions before measuring service or supplying any numerical verifier outcome.

| Cache chronology and span | Joint policy chose a different action from the local comparator | Switches across equal prefix lengths | Recordings containing switches |
|---|---:|---:|---:|
| Prefix affinity, 512 | 71 | 71 | 10 |
| Balanced, 512 | 727 | 675 | 43 |
| Prefix affinity, 2,048 | 0 | 0 | 0 |
| Balanced, 2,048 | 136 | 126 | 20 |

Of the 71 primary switches, 43 changed from ordinary prefill to verification on the only worker with the donor, and 28 moved verification between two candidate workers. Thus the selected worker sacrificed zero exact-prefix tokens on every switch, the cost that dominated the support workload. The 71 switches represent 1.11% of arrivals and three contributors, with 61 coming from one. Neither the direction nor size of a GPU latency effect follows from the decision counts. The balanced chronology spread donors across workers and produced a tenfold higher switch count. Report it as a sensitivity test, since a service already using prefix affinity may have much less headroom.

This is primarily a placement workload for the current policy. Of 1,006 arrivals with a geometrically qualified prior in the 512-token affinity replay, zero selected verifications fell in the frozen marginal veto band. There was one positive cost tie with qualified histories for both donors, an upper bound of one chance to change a choice through the history tie-break. The balanced replay had two marginal decisions with a prior. Actual history-policy decisions and row acceptance require verifier outcomes. [Frozen-policy screen](../analysis/kv_ide_policy_screen.py) · [Primary switch manifest](../results/kv/ide_screen/switches-affinity.json)

For the first GPU check, freeze the 71 affinity disagreements and a session-stratified agreement control before observing outcomes. Time the chosen actions and ordinary prefill on the same worker, swap physical cards, and record accepted rows and next-token agreement. Report paired service differences both per changed request and weighted over all arrivals. Then use unseen recordings for two independent, continuously updated worker caches per arm. Keep request streams and offered load fixed across arms, update caches on completion, and compare client p95 plus throughput at the same offered load. Report original per-session timing separately from any overlapping-session or accelerated replay. This distinguishes a useful placement decision from a measurable end-to-end scheduling gain.

## Reproduction and replay input

Run from the checkout root. The first command downloads pinned data locally. The second builds token inputs and the two independent cache histories. The third applies the existing frozen text scorer. All run on CPU.

```bash
py=../kv-e1-inputs/.pilot-env/bin/python
"$py" -m analysis.kv_ide_sources
"$py" -m analysis.kv_ide_screen
PYTHONPATH=../kv-four-arm-work/runtime:. "$py" -m analysis.kv_ide_policy_screen
```

The private local file `../kv-four-arm-work/ide-screen/crowd-python-discovery.jsonl.gz` has one JSON object per arrival, with recording and file hashes, sequence, within-recording time in milliseconds, Qwen token IDs and the starting index of the right-hand code. The FIM markers delimit the left and right code. Preserve per-recording sequence, use both workers' ordinary prefix paths, and compare policies on matched cache states before testing them on their separately evolving caches. The 221 reserved recordings were not downloaded or used to calculate these results. [Population and source checksums](../results/kv/ide_screen/discovery.json) · [Frozen-policy counts](../results/kv/ide_screen/text-policy.json)
