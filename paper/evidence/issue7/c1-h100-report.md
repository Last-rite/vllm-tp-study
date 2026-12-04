# C1 on one Nano5 H100

A 16-token exact prefix made ordinary prefill slower on each of three real contract prompts, even though the original receiver selected the same cuDNN SDPA operator at zero and 16 prefix tokens. Forcing cuDNN reproduced the ordinary-worker gap on the measured placement changes. This rules out a change between PyTorch SDPA backend families on these probes. Mask construction, attention shape and execution plans inside cuDNN remain possible explanations.

## Same-prompt receiver probe

We held the prompt, model, GPU and donor fixed within a row. The benchmark warmed each path, measured synchronized service twice in reverse orders, and traced the operators in separate calls. Each entry is the median unprofiled service in milliseconds. The 500-token ordinary-only control truncates the shortest input.

| Prompt tokens | Ordinary, prefix 0 | Ordinary, prefix 16 | Extra time | Verified, prefix 0 | Verified, prefix 16 |
|---:|---:|---:|---:|---:|---:|
| 500 | 23.58 | 25.14 | 1.56 | — | — |
| 2,170 | 74.59 | 83.61 | 9.02 | 46.29 | 46.56 |
| 2,772 | 95.55 | 108.27 | 12.72 | 61.96 | 62.40 |
| 5,949 | 207.10 | 303.37 | 96.26 | 216.41 | 226.90 |

Default dispatch selected cuDNN in all 504 traced SDPA calls across the 14 actions. For ordinary prefill at zero prefix, queries and keys had equal lengths and the operator received a causal flag with no explicit mask. At prefix 16, the query was 16 tokens shorter than the keys and an explicit mask was present. In verified prefill the first five layers followed the same pattern. After packing accepted rows, all 31 upper layers used an explicit mask at both splits. The accepted row sets differed between the two prefix splits on all three prompts. The verified split timings therefore include differences in the work performed.

The efficient-attention-only setting had no eligible kernel on the 500-token ordinary control. cuDNN and math both passed the compatibility checks. The [sealed protocol](c1-protocol.md) selects cuDNN first. The operator trace records the ATen backend and mask arguments. It does not identify the individual CUDA kernels chosen by cuDNN.

## Same actions under default and forced cuDNN

The target was all 53 ordinary-to-verified unlocks and 24 hash-selected unequal-prefix donor changes out of 93. The budget allowed 35 unlocks and 18 donor changes in the sealed order. Each backend executed the same target prompt, action and original receiver state on one physical card. These means describe completed requests. A positive saving means Joint finished sooner.

| Mean per completed request (ms) | Requests | Default | Forced cuDNN | Forced minus default |
|---|---:|---:|---:|---:|
| Unlock, total Local minus Joint | 35 | 46.837 | 47.119 | +0.282 |
| Unlock, ordinary-worker gap | 35 | 23.070 | 23.433 | +0.363 |
| Unlock, same-worker reuse | 35 | 23.767 | 23.686 | −0.081 |
| Donor change, Local minus Joint | 18 | 2.249 | 2.242 | −0.006 |

Across the two backend settings, all 71 recorded verifier masks and all 141 first-token readouts matched for the corresponding action. The original 0.157 ms per arrival attributed to unequal-prefix donor changes still includes any mask or shape effect inside the same backend. The paper reports two workload sensitivity estimates. Same-worker reuse plus equal-prefix ranking gives 1.249 ms/arrival. Including unequal-prefix ranking gives 1.406 ms/arrival. The smaller single-card panel cannot establish an engine-independent ranking benefit.

## Reproduction and charge

The panel and receiver were committed before timing in 4e19fa5. The two sealed input packets and receiver Python sources are identified by SHA-256 in the [manifest](c1-panel.json). The scripts take the original validation and census receiver directories in that order. From the repository root, the CPU-only command below reconstructs the [summary](c1-results.json) from the [raw receiver output](c1-h100.jsonl).

    python analysis/kv_c1_results.py paper/evidence/issue7/c1-panel.json paper/evidence/issue7/c1-h100.jsonl

Nano5 job 516998 completed successfully on one H100 80 GB using PyTorch 2.13.0+cu129 and Transformers 5.19.0. Slurm recorded 157 seconds, equivalent to 2.18 SU at the prior 50 SU/H100-hour rate. The wallet command returned an error, so the official balance is unverified. [Slurm receipt](c1-slurm.json)
