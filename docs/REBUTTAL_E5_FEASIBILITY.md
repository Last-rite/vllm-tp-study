# E5 (upstream Nebula): feasibility on nano5

This is a feasibility finding only. No head-to-head comparison was run. The sources are the pinned
upstream files at `redai-studio/Nebula@0628e3fcb5681131b84f35f14a6c10ce733ecdff`, fetched
2026-12-09: `requirements/versions.json`, `docs/validation.md`, `examples/README.md` and
`docs/integrations/dynamo.md`. Copies are in `../kv-rebuttal-work/nebula`.

| Parity requirement (plan, E5) | Upstream at the pinned commit | Our setup on nano5 | Status |
|---|---|---|---|
| Common model, supported end to end | HYPIC, the algorithm the distributed examples use, lists Qwen3.5 MoE, Ring Linear and KimiLinear. CacheBlend, A³ and EPIC list DeepSeek-V2, Mistral and Qwen3 MoE. Naive adds Qwen3.5 MoE, Ring Linear and KimiLinear. | Dense Qwen3-8B (b968826) | **No common model.** Dense Qwen3-8B is in no row. |
| Distributed topology | `launch` wrapper: frontend, **two TP1 prefill workers (GPUs 0, 1) and one TP1 decode worker (GPU 2)**. The wrapper requires TP1. | Course rule: at most **2 GPUs** per job | **Not allowed.** Running TP=2 single-instance as a stand-in, or giving one side an extra decode GPU, would invalidate the comparison (the plan says so). |
| Runtime | Python 3.12, **CUDA 13.0.3**, Rust 1.96.1, forked SGLang (v0.5.22 → `80a4661`), forked Dynamo (v1.6.0 → `c9e7120`), plus etcd v3.5.34 and nats-server v2.14.8 | venv-ref: torch 2.8.0+cu128, Python 3.10/3.11, no etcd or NATS | Not checked on nano5. It needs a driver that supports CUDA 13, a native build of the forks, and job-local discovery services. The person would have to check whether the site permits them. |
| Distributed accuracy | `docs/validation.md`: the distributed examples "do not establish distributed accuracy or speedup for every algorithm", and there is no cross-repository CI | — | Any deployment would need its own quality qualification first. |

## Conclusion for the rebuttal

E5 stays at the feasibility stage. In the plan's decision table this is a **missing comparison**, not
an inconclusive comparison or a measured loss. A future fair test needs all of the following:
- one model that both systems support (an upstream-listed Mistral checkpoint, after qualifying our
  verifier on it);
- three GPUs for the documented topology, with the same decode path on our side;
- the CUDA 13 runtime.

None of these fits the nano5 course rules. No SU was spent on E5.
