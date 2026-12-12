# Does Nebula ship the donor or move the request on OpenHands?

We ran the pinned Rust implementation of Nebula’s `pic_transfer_locality` assignment on the paper’s OpenHands trace. With one marked 2,048-token segment and both prefill replicas available, it consistently moved the request to a holder on a directory hit. Joint sometimes kept the request on the worker with the better ordinary prefix. Both the fixed-snapshot and evolving-cache comparisons planned zero donor KV bytes between prefill replicas. Our evidence concerns policy decisions. A latency comparison still requires a common executable model, comparable quality and measurements of remote transfer, combine and prefill. [Upstream placement code](https://github.com/redai-studio/Nebula/blob/0628e3fcb5681131b84f35f14a6c10ce733ecdff/crates/nebula-core/src/policy.rs#L318-L345) · [Upstream request adapter](https://github.com/redai-studio/Nebula/blob/0628e3fcb5681131b84f35f14a6c10ce733ecdff/crates/nebula-dynamo/src/scatter_router/mod.rs#L531-L669)

## Identical cache snapshots isolate the donor decision

We took every held-out donor-positive request in the published neutral-placement census, including the 32 with two eligible donors. Both policies saw identical prefix lengths, donor locations and source requests. Joint’s archived actions use its original native worker draw. The upstream policy starts each of these independent snapshots with zero outstanding reservations and worker order 0, 1. When both workers hold the one marked segment, this breaks affinity ties in favor of worker 0. The sole-donor comparison is independent of this tie convention. [Published donor decisions](../../../results/kv/openhands_fresh_cpu/donor-decisions.json.gz) · [Machine-readable counts](results/main/summary.json)

| Across 310 donor-positive snapshots | Joint | Nebula transfer-locality |
|---|---:|---:|
| Chose a worker other than the native prefix choice | 147 | 175 |
| Selected donor reuse | 287 | 310 |
| Exact-prefix tokens forgone across the 310 turns | 19,488 | 110,752 |
| Planned inter-prefill donor transfers | 0 | 0 |

The policies chose different workers on 36 snapshots. The clearest subgroup was the **164 turns where only the non-native worker held an eligible donor**. Joint followed that donor on 141 and kept the native worker on 23. On those 23 turns from 23 different issues, Joint preserved **81,696** additional exact-prefix tokens, a median of **3,360** per turn (range 1,648–7,616). These decisions account for 89.5% of the 91,264-token aggregate difference across the 310 snapshots. A token forgone is a token matched by the longest resident exact prefix but absent from the chosen worker’s matched prefix. It measures one side of the trade-off with interior reuse.

We also constrained the upstream planner to keep the native worker as its combine home on those same snapshots. It then planned **164 remote donor transfers**, including 157 where the full donor span lay beyond the native prefix. Among the 23 protected stays, 16 met that last condition. At the study model’s full dense BF16 KV geometry, 2,048 tokens × 36 layers × 8 KV heads × 128 head dimensions × K/V × 2 bytes gives **288 MiB per donor**, or **46.125 GiB** for 164. These are hypothetical logical payloads for the constrained-home policy. Actual packing, accepted-row compression, network traffic, decode handoff and wall time were outside the replay.

## Each policy builds its own cache

All arms start every group empty. They process the same source workload and nominal releases, with two attempts per issue allowed to advance simultaneously. Changing placement can delay a predecessor, change when its successor can start and change future residency. Each arm skips the same oversized turns, processes the same admitted background traffic, and scores exactly **41,148 turns across 2,309 held-out issues** in the trace’s 610 groups. Together these turns contain 213,899,113 prompt tokens. Exactly 2,854 turns have a marked, cacheable segment. A directory hit indicates that an eligible copy is resident at dispatch. A selected reuse or verification mode makes no assertion about how many KV rows the executor would accept. [Token-free row audit](results/main/decisions.jsonl.gz) · [Field names, counters and paired decisions](results/main/summary.json)

| Policy or control | Directory hits | Chose donor reuse | Moved from native | Exact-prefix tokens forgone | Matched prefix / prompt tokens |
|---|---:|---:|---:|---:|---:|
| Joint | 311 | 302 | 71 | 13,232 | 83.836% |
| Nebula, identical donor eligibility rule | 317 | 317 | 1,388 | 1,568,304 | 83.092% |
| Nebula, all resident matching marked segments visible | 347 | 347 | 1,384 | 1,550,480 | 83.096% |
| Control, ordinary prefix routing on misses and Nebula on eligible hits | 311 | 311 | 80 | 48,112 | 83.811% |

**Most of the difference in the full replay comes from cold marked segments.** On a marked request with no visible holder, transfer-locality selects a combine home by outstanding PIC load and then worker order. Joint falls back to the native exact-prefix choice. In the matched-eligibility Nebula arm, **1,452,528 of 1,568,304** forgone prefix tokens (92.6%) occurred on directory misses. Giving both policies the ordinary prefix fallback reduced the prefix-hit difference from **0.743 percentage points to 0.025**. With that fallback the two arms chose different workers on only **9 of 41,148 turns**. The per-request cache differences caused the selected prefix length to differ on 14 turns. The fixed-snapshot comparison is the cleaner evidence about how Joint values a donor hit.

Changing the service clock to 70 or 280 ticks, or reversing the shared native tie draws, still yielded zero planned donor transfers in every unrestricted arm. Across those three variants the matched Nebula arm forwent 1,175,552–1,710,736 exact-prefix tokens and Joint forwent 9,584–13,232. Allowing every completion to publish its full prefix yielded 1,557,024 versus 13,072. These runs vary modeling assumptions on the same workload. Their spread describes sensitivity and does not estimate sampling uncertainty. [Shorter service clock](results/fast/summary.json) · [Longer service clock](results/slow/summary.json) · [Reversed native ties](results/reverse/summary.json)

## What the adapter models

- Both workers have separate 32,768-token budgets for exact prefixes and interior segments. Exact prefixes use the paper’s 16-token block tree and eviction rule. Each interior bank holds up to sixteen issue-scoped 2,048-token segments. All cache updates become visible on completion. The main model publishes full prefix blocks after cold/ordinary execution and retains existing blocks after reuse. The publish-all control changes this assumption for both policies.
- Joint uses the submitted context-only B policy and frozen fits. On eligible worker/request pairs the scorer receives the actual target tokens, completed donor origin, and eligible prior context when available. It uses no future verifier outcomes. Native selection uses the longest usable exact prefix and a shared deterministic tie from the neutral trace. This approximates the native router at the policy boundary.
- The upstream Rust function receives the cacheable length, global token count (prompt minus marked span), visible holders and available homes. Requests with no marked segment take the common prefix path. The matched directory applies the study’s cross-context and uncovered-span eligibility to both arms. The broader PIC directory exposes any resident copy of the same issue-scoped marked text. Each chronological arm maintains its own outstanding Rust reservations, retires them together at modeled completion, and verifies the ledger is empty at group end. The default cap of eight in-flight combines per home never removed a home at a scored dispatch. The isolated frozen snapshots have no modeled backlog.
- Service is FIFO per replica, at 140 abstract ticks per admitted request in the main run. Token service rates, kernel overlap, transfer durations, asynchronous source acknowledgments, network latency and generation quality require executor measurements. A second marked segment on another worker or a saturated donor home could give transfer-locality a reason to ship KV. This single-span trace cannot estimate its traffic in those regimes. Upstream’s separate `pic_dynamic_sched` policy is outside this comparison.

## Verify or reproduce on a CPU workstation

Run from the repository root. The first command audits all released summaries and decision files with only the Python standard library. It checks coverage against the input trace, recomputes every per-arm aggregate, and independently reconstructs the fixed-snapshot counts from published Joint actions and single-segment locality. The pinned planner build checks its source digest and runs three upstream tests, including a case that selects a remote holder.

```bash
F=dad-rebuttal/followup/nebula
python3 "$F/check.py"

work=$(mktemp -d)
git clone https://github.com/redai-studio/Nebula.git "$work/Nebula"
bash "$F/build.sh" "$work/Nebula" "$work/build"
python3.13 -m venv "$work/venv"
source "$work/venv/bin/activate"
python -m pip install -r dad-rebuttal/requirements-cpu.txt
export PYTHONPATH="$PWD:$PWD/dad-rebuttal"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
python "$F/prepare_views.py" --assets "$work/public" --fetch --out "$work/views"
python "$F/replay.py" --lib "$work/build/libtransfer.so" --views "$work/views" --out "$work/base"
cmp "$work/base/summary.json" "$F/results/main/summary.json"
```

We independently regenerated 3,863 marked turns across 3,223 records from the public shards and reproduced the full six-arm decision audit and summary byte-for-byte. The renderer verifies all three public OpenHands shards and the tokenizer files against the study’s pinned hashes. Existing complete rendered views may be passed directly with `--views`. The other summaries use `--primary-only --ticks 70`, `--primary-only --ticks 280`, and `--primary-only --reverse-ties`, respectively. Python 3.13.9, Rust 1.75.0 and Linux x86-64 were used for the reference run. The released audits contain numeric decisions and request IDs. No rendered transcripts, model weights or binaries are included.
