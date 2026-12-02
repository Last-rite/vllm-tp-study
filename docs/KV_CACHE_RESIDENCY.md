# Does the measured routing choice survive prefix caching?

## December 3, 03:01 Taipei · Worker-local replay

On the original 24 timed trajectories plus 96 background trajectories, the primary replay had 4,035 arrivals. Both workers retained distinct usable donors on 154 arrivals. On 97 of these, at least one donor had verified this exact prompt before. Ordinary dense prefix caching could reuse all but the last block on 87 of those 97. The remaining 10 requests came from four task families, all in the deliberately enriched trajectories. The 96 background trajectories contributed 2,498 requests and six exact histories; ordinary prefix caching covered all six. [Original replay and capacity sensitivities](../results/kv/cache_residency/swe.json)

For the 24 target requests whose alternatives were timed on an H100, 16 had a 1,008-token dense prefix hit and eight had zero reusable complete blocks. Even granting perfect retention of the earlier experimental donors leaves at most eight dense misses. Under actual replayed placement, only three targets had both original donor contents and only two of these survived both caches' near-full-hit checks with an exact history. Different resident donors cannot inherit the archived H100 timing. [Source-generation audit](../results/kv/cache_residency/provenance.json)

## December 3, 03:02 Taipei · Independent workload sample

The second sample used 768 trajectories from three other shards, covering 435 distinct task IDs and 18,296 arrivals. Sampling used a row hash before reading the messages. The primary replay produced 1,036 eligible tool spans, 106 distinct two-donor opportunities, and 93 exact prior verification opportunities. Ordinary dense prefix caching covered **all 93**. Changing per-worker capacity to 4,096 tokens produced three residual requests from one task. Increasing interleaving to 24 at 16,384 tokens produced one from one task. A prefix-first, then donor-affinity dispatcher produced zero residual requests in all five settings. No setting reached the eight-family gate. The data support keeping exact history as a conditional optimization and investigating changed requests for which full-prefix caching cannot satisfy the input. [Independent replay](../results/kv/cache_residency/replication.json)

## December 3, 03:02 Taipei · Retrieval trace cross-check

In RAGPulse, 25,829 of 25,937 requests containing passages reused a passage seen at an earlier timestamp. Only 1,845 repeated the entire ordered passage list and **zero** repeated all five released prompt component ID lists and input length. One of the 34,987 total arrivals did repeat the complete signature, on a request without passages. These signatures are a proxy for prompt identity. They do not establish token-level prefix lengths or model verifier outputs. [RAGPulse counts](../results/kv/cache_residency/rag.json)

## Interpretation and reproduction

Both modeled architectures have the same total per-worker KV budget. The dense comparator uses a longest-prefix-aware dispatcher and all its KV budget for 16-token prefix blocks. The selective architecture splits that budget equally between dense prefix blocks and immutable interior donor spans. Only the serving worker may update its own verifier history. The primary selective dispatcher uses round robin, and the sensitivity uses prefix and donor affinity. Origin admission requires an exact dense completion. The catalog omits generated output KV, models work as immediately completed, and uses 1,024-token sliding prompts and constructed interleaving. These are CPU cache simulations. They measure the availability of a possible choice and do not report client time, answer quality or speed relative to dense execution.

From the repository root, use the pinned local SWE shards, RAGPulse files and encoder environment:

```bash
py=../kv-e1-inputs/.pilot-env/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
"$py" -m analysis.kv_cache_residency swe
"$py" -m analysis.kv_cache_residency provenance
"$py" -m analysis.kv_cache_residency replication
"$py" -m analysis.kv_cache_residency rag
```

The protocols were frozen in commits `c415f5e` and `ea0f374`. The earlier 96-background and later 768-background samples are disjoint at task level. Multiple trajectories can belong to the same task. Both samples reuse public shards previously studied for other endpoints. [Original protocol](../results/kv/cache_residency/protocol.md) · [Independent protocol](../results/kv/cache_residency/replication-protocol.md)

## December 3, 03:06 Taipei · Can a known count predict its partner?

For 18 previously timed requests with exactly one matching donor, we conditioned the other donor's forecast on the known donor's error relative to metadata. Donors from the same training task supply paired errors. Removing training tasks from all 24 evaluation repositories left 77 training tasks. Both arms used the refitted metadata model, the same historical count, threshold, and H100 time curve. The conditional model reduced the unknown donor's mean absolute count error from **35.77 to 30.53 rows** and the A-minus-B time-gap error from **1.240 to 1.090 ms**. It changed four placements, winning one and losing three. Across those 18 requests it **cost 0.286 ms/request** (95% saving interval −0.795 to +0.019 ms). Six dual-match requests kept identical decisions. Better mean forecasts did not improve the decisions around the switching boundary. These are retrospective service comparisons on archived H100 measurements. [Frozen estimator](../results/kv/cache_residency/conditional-lock.json) · [Paired outcomes](../results/kv/cache_residency/conditional-results.json)

```bash
"$py" -m analysis.kv_cross_donor_residual freeze
"$py" -m analysis.kv_cross_donor_residual report
```
