# KV routing handoff for the executor and verifier owners

The first CPU milestone is complete. The canonical target dispatches to worker A, generation `A-03`. Its estimated 3.5 active rows cost 1.80 synthetic ms including 0.10 ms of wait. Worker B has 5.0 expected rows and costs 2.00 synthetic ms. These probabilities were supplied by Appendix A. The service calibration and model weights for the real workload are still open.

| Artifact | Revision or SHA-256 |
|---|---|
| Team repository base | `44a15252810cbe154b2e7e07bd0414c3b3e47a0e` |
| Appendix A assets and E0 result | `828ea00f440051b4a5c71cca080eae9cd1f0d69f` |
| Router, leakage tests and both owner contracts | `f6519c941653414eec6fb2247dc76013ac71efc2` |
| Input for both owners, `tests/fixtures/kv_handoff.json` | `a41ae319a21df1e966e0f52a29432063e2e6c4c6d1778190ba7e73705c2f20cc` |
| Integration-only coefficients and timing, `tests/fixtures/kv_demo_config.json` | `619529a5aea1134d94e2cb484528e907b1a19cf160b8c671b9eb25f539bbd8b8` |

## Get the exact code without disturbing ongoing work

Place Ian's `kv-routing-e0.bundle` in your local `~/Downloads`. From your own local clone of the team repo, run this once. The new sibling worktree includes this handoff. The bundle needs the team base commit listed above.

```bash
git bundle verify "$HOME/Downloads/kv-routing-e0.bundle"
git fetch "$HOME/Downloads/kv-routing-e0.bundle" refs/heads/kv/ian-routing-e0
git worktree add --detach ../kv-routing-review FETCH_HEAD
cd ../kv-routing-review
git merge-base --is-ancestor f6519c941653414eec6fb2247dc76013ac71efc2 HEAD
printf '%s  %s\n' a41ae319a21df1e966e0f52a29432063e2e6c4c6d1778190ba7e73705c2f20cc tests/fixtures/kv_handoff.json | sha256sum -c -
python3 -m unittest discover -s tests -p 'test_kv_router.py' -v
```

Expected output includes `tests/fixtures/kv_handoff.json: OK`, 21 tests, and `OK`. All commands below run in that worktree using standard Python. Verified interpreters were CPython 3.13.9 and 3.12.3. Each golden JSON is tracked at the router commit. `diff` exits zero with empty output on a match. Numeric assertions for synthetic row estimates and costs allow absolute error of `1e-12`; positions, masks, generations, pass bits and counts must match exactly.

## Teammate 1 · Executor and H100 integration

**Input and command.** Use the canonical fixture at the router commit above. Generate the CPU reference for your forced-mask integration.

```bash
fixture=tests/fixtures/kv_handoff.json
out=$(mktemp -d)
python3 -m analysis.kv_router_eval decision "$fixture" > "$out/decision.json"
python3 -m analysis.kv_router_eval executor "$fixture" > "$out/executor.json"
diff -u tests/fixtures/kv_expected/decision.json "$out/decision.json"
diff -u tests/fixtures/kv_expected/executor.json "$out/executor.json"
```

| Donor | Expected active query positions in each upper layer | Key positions visible to those queries |
|---|---|---|
| A-03, selected | 2, 7 | 0–2 and 0–7 |
| B-09, offline comparison | 1, 2, 5, 7 | 0–1, 0–2, 0–5 and 0–7 |

**What to send back.** Your executor commit and the first complete shard of `runs.csv`, keyed by request, logical worker, generation, repeat and order. For this fixture `target-01` has eight fresh probe rows through human layer 5. Show original query indices and actual counts entering blocks 5–35 (zero-based), the donor read, device and transfer tier. With forced A there are two upper queries per block. With forced B there are four. Record the all-fresh comparison, forced full-shape versus sparse logit error, answer, service/component timings and attempt status. Establish the BF16 tolerance from repeated dense runs. The CPU key lists above are an indexing reference. GPU evidence must come from executing and instrumenting your path.

## Teammate 2 · Workload and layer-5 verifier

**Input and command.** Use the same fixture and router commit. Generate the paired offline score/alignment contract.

```bash
fixture=tests/fixtures/kv_handoff.json
out=$(mktemp -d)
python3 -m analysis.kv_router_eval verifier "$fixture" > "$out/verifier.json"
diff -u tests/fixtures/kv_expected/verifier.json "$out/verifier.json"
```

Expected output has twelve rows, six per donor, ordered by target positions `[0,1,3,4,5,6]`. A's source offsets are `[3,4,6,7,8,9]` and its pass bits are `[1,1,1,1,1,1]`. B's offsets are `[5,6,8,9,10,11]` and its bits are `[1,0,1,1,0,1]`. Target 4 on A has score exactly 1 at τ = 1 and passes. Only `A-03` can publish this request's feedback. It becomes visible to arrivals after 6 ms. The fixture supplies current raw scores only. Fresh MSE and mean absolute drift must be measured on the real shard.

**What to send back.** Your commit, input/checkpoint/tokenizer hashes, article-family split manifest, one tokenized target with its question positions and gold answer, and both distinct dense-origin donors with source tokens and offsets. Put the episode in `episodes.jsonl`. Supply `observations.parquet` with one row per eligible target per donor, including worker, generation, source and target row, raw score `s`, MSE `e`, mean absolute drift, previous question reference, completion time and gate/model revisions. Retain passing and failing rows and both offline alternatives. The replay accepts live feedback only for the dispatched generation. Give each readmission a new generation ID and use a new history instance per policy or model revision.

### CPU episode and replay interface

This smoke exercises source-token verification and the frozen-logit interface. Its two donors contain an identical eight-token passage after different synthetic prefixes. Run locally.

```bash
out=$(mktemp -d)
python3 -m analysis.kv_router_eval demo-episode > "$out/episodes.jsonl"
python3 -m analysis.kv_router_eval replay "$out/episodes.jsonl" \
  --config tests/fixtures/kv_demo_config.json > "$out/decisions.jsonl"
python3 - "$out/decisions.jsonl" <<'PY'
import json, sys
with open(sys.argv[1]) as f:
    row, = map(json.loads, f)
print(row["selected_worker"], row["selected_generation"])
for name, w in row["workers"].items():
    print(name, w["eligible_count"], w["history_rows"], w["estimated_active_rows"])
PY
```

Expected three lines are `A A-01`, `A 8 0 6.0` and `B 8 0 6.0`. Each JSON decision also retains the two waits, batch loads, prefix credits, and probabilities with source/target indices and prior-ready times. Ties use worker ID order. Spans are supplied with zero-based half-open lengths. The reader checks token equality. Each worker supplies its exact-prefix length and, for a positive hit, its supported prefix block size. Mandatory anchors and the final prompt row stay fresh.

The replay reads JSONL in delivery order and emits a prediction at each arrival. Integrate a real offline shard by forwarding its arrival, saving the decision, and emitting the selected completion with the fields below. Supply one row for every dispatched alignment. Sort arrivals by time and deliver earlier completed events before the next later arrival. Equal-time arrivals share the earlier snapshot. A queued completion with a future ready time stays invisible until a strictly later arrival. Dropped, unobserved and replaced donors receive the metadata estimate.

```text
arrival     type, request{id,split,arrival_ms,token_ids,question_positions,anchor_positions,mandatory_fresh},
            workers{name:{generation,source_token_ids,spans,exact_prefix_len,wait_ms,batch_load,...}}
completion  type, request_id, split, worker, generation, ready_ms, rows[{target,source,s,e}, ...]
```

When calibrating on real data, split by article family first. Supply a frozen cold model and a frozen history model with centering/scaling folded into their coefficients, plus training-derived τ and e₀ (τ also requires the validation quality gate). The linear service stub exercises the interface. Substitute a measured service table before making a latency claim.

## Reproduce E0

The data revision is `7da286becf0f049b2bcb1e5a11d9ba8eb638eff4`. From the research worktree, use the steps below if you need the two files. An existing pinned `../RAGPulse-kv-study/data` can go directly to the replay command.

```bash
git clone --filter=blob:none --no-checkout https://github.com/flashserve/RAGPulse.git ../RAGPulse-kv-study
git -C ../RAGPulse-kv-study sparse-checkout set --no-cone /data/0_trace.jsonl /data/2_passages.jsonl
git -C ../RAGPulse-kv-study switch --detach 7da286becf0f049b2bcb1e5a11d9ba8eb638eff4
```

```bash
out=$(mktemp -d)
python3 analysis/ragpulse_history_replay.py ../RAGPulse-kv-study/data \
  --budgets 16384 65536 --lookback 128 > "$out/e0.json"
diff -u results/kv/e0.json "$out/e0.json"
```

Expected 34,987 arrivals, 25,937 with passages, 25,666 with two earlier occurrences globally and 18,704 in the last 128 arrivals. Both replicas had previously observed the same passage on 2,034 arrivals (5.81%) with 16,384 tokens per worker and on 13,536 (38.69%) with 65,536. Denominator for both rates is all 34,987 arrivals. The golden includes SHA-256 for both source files and every replay count. E0 measures passage recurrence under a simulated cache policy. The first real paired score shard is the next input needed to evaluate whether history predicts repair work.
