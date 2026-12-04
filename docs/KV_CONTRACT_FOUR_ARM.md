# Four frozen routing policies on ContractNLI

## Workload and comparison

All four policies saw the same 7,191 arrivals across 423 training contracts, in release order, using the public SCROLLS question-first prompts. Each contract has 17 review questions. Mean prefill service is the primary endpoint. The test holds the two idle workers' prefix lengths and donor availability fixed at each decision. Request order, native baseline draws, candidate spans, selectors, checkpoint, verifier, sampling rule and GPU budget were sealed before timing. The estimator was trained on earlier work. No ContractNLI examples were used to refit it. Dataset selection used this training split, so validation and test splits remain independent opportunities for replication. [Design](KV_CONTRACT_FOUR_ARM_PROTOCOL.md) · [Dataset discovery](KV_SCROLLS_INPUT_SCREEN.md)

| Version | Placement | Mode on the selected worker |
|---|---|---|
| A* | NVIDIA Dynamo 1.6.0 | Verify any eligible interior donor, otherwise use ordinary prefix prefill |
| A+ | Same Dynamo choice as A* | Frozen text estimator chooses ordinary prefill or verification |
| B | Jointly compare both workers and both modes | Same frozen text estimator as A+ |
| C | Same joint search as B | Add the frozen historical verification veto and donor tie rule |

The A* arm combines an upstream router with the project's worker and verifier. No claim is made about timings of the complete NVIDIA serving engine. The outcome covers matched-state prompt processing. It excludes request queueing, router CPU time, answer decoding and the longer-term effect of allowing each policy to evolve its own caches.

## Decision audit before paired timing

The local Dynamo selector made all 7,191 baseline placement decisions. Its tie draws differed from the discovery screen's deterministic placement on 839 arrivals. With the discovery tie rule substituted, the current code exactly reproduces all 3,416 previously reported 512-token switches and all 1,609 at 2,048, including their request IDs and chosen workers. Under the sealed native Dynamo draws, A+ and B selected different workers on 3,259 and 1,523 arrivals, respectively. This distinguishes tie sensitivity from a scheduler change. [Native draws](../results/kv/contract_four_arm/dynamo.json) · [Replay audit](../results/kv/contract_four_arm/audit.json)

The first GPU phase measured 178 distinct earlier verifier observations, the entire set that could affect the frozen decisions. Twelve sampled forced-fresh controls passed. Every observation refers to an earlier request on the same worker and donor generation. Some were used by multiple later requests. At 512, C changed 189 B decisions. The median previous failed fraction over these uses was 76.17%. At 2,048, C and B agreed everywhere. A diagnostic that falls back to ordinary prefill on every marginal decision with a qualified prior reproduces all of C's decisions at 512 on this dataset. This supports testing the effect of the veto, while attribution to the numerical value of the prior requires a workload on which the two rules disagree. [Earlier verifier measurements](../results/kv/contract_four_arm/past-raw.json) · [Chronological audit](../results/kv/contract_four_arm/audit.json)

The sealed timing panel contains 188 distinct requests drawn from 139 contracts. It oversamples disagreements. Each estimate weights its sampled requests by the total number of arrivals in that request's span and disagreement stratum. Both physical H100s run every selected path. Identical actions on the same request share a measurement. [Panel and stratum counts](../results/kv/contract_four_arm/service-panel.json)

## Reproduction

From the checkout root, the local analysis environment and the committed decision, sampling and device records suffice to regenerate the timing estimates. No GPU is needed to read or reanalyze the recorded run.

```bash
export PYTHONPATH=../kv-four-arm-work/runtime:.
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1
py=../kv-e1-inputs/.pilot-env/bin/python
"$py" -m analysis.kv_contract_report
```

For a fresh research replication in a separate checkout, run the stages of `analysis.kv_contract_four_arm` in order: `frame`, `native`, `features`, `past`, and, after collecting the historical observations, `service`. The GPU stages use `analysis.kv_contract_jobs submit past`, `collect past`, `submit service` and `collect service` with the existing offline Slurm environment. The sealed native draws allow an exact replay when upstream prefix ties occur. `analysis.kv_contract_audit` checks the source screen, history provenance and the presence-only decision control. [Experiment code](../analysis/kv_contract_four_arm.py) · [Service analysis](../analysis/kv_contract_report.py)
