# Dataset discovery with the frozen router

## Selection protocol before replay

Test two public SCROLLS tasks. ContractNLI uses multiple legal hypotheses about one full non-disclosure agreement. QuALITY uses multiple independently written questions about one full article. Each is a plausible document-review workload where a recurrent 2,048-token interior span could account for a larger fraction of the prompt than the 512-token matches in IDE completion. Use the complete released training split for discovery and leave validation and test inputs unread. Use the SCROLLS input including all choices, in its published question-first order, wrapped once in the native Qwen3 user template. Keep the original text intact. A donor starts at the first whole token of the document content; require exact token identity, distinct preceding contexts, and the standard 32-token tail. The published benchmark does not specify production arrival times.

The primary replay follows release order with prefix-affinity placement. A sensitivity replay alternates one query per document across groups of eight documents in order of first appearance. Include a document-first layout control for ordinary prefix coverage. Identify any prompts exceeding the existing 12,288-token receiver limit. Keep them in the source totals, and report their exclusion from cache admission. Compare both existing spans of 512 and 2,048. Freeze cache sizes, local and joint estimators, marginal veto and tie rules. Compare the two placements using the same mode selector and deterministic prefix-first reference used in the IDE screen. Count margin-with-history and ties with two histories as possible opportunities, without fabricating verifier labels or reporting them as actual history switches. No new GPU allocations.

Keep the source archives and token text outside Git. Publish aggregates, source hashes and the identities of switched requests in replay order. Inspect coverage across documents, prefix cost of switching, and what fraction of each changed prompt the full candidate block represents. This fraction measures the most the verifier could accept.

## Dataset choice

Use **ContractNLI** first. A reviewer asks one of 17 recurring legal questions about an agreement. Different questions about one agreement retain its text under different preceding contexts. The same question about another agreement can instead reward exact-prefix placement. Both patterns already occur in the published question-first inputs. The 423 training contracts provide the natural unit for sampling and uncertainty estimates. The 7,191 prompts share question templates and should not be treated as independent documents. The dataset records document-review tasks without production traffic timestamps. [Stanford ContractNLI](https://stanfordnlp.github.io/contract-nli/) · [SCROLLS task distributions](https://www.scrolls-benchmark.com/tasks)

Use **QuALITY** as a secondary comparison for worker placement. Multiple human-authored multiple-choice questions share one article. It yields many decisions where both workers can verify and have equally long cached prefixes. [QuALITY paper](https://aclanthology.org/2022.naacl-main.391/) · [SCROLLS task distributions](https://www.scrolls-benchmark.com/tasks)

| Complete training split in published order | ContractNLI | QuALITY |
|---|---:|---:|
| Documents | 423 | 150 |
| Requests | 7,191 | 2,523 |
| Median / p90 request tokens | 1,948 / 3,949 | 6,821 / 7,951 |
| Requests eligible for a 2,048-token block | 3,077 | 2,523 |
| Requests with a matching donor on at least one worker at that span | 2,896 | 2,291 |
| Requests on which local and joint policies choose different workers | 1,609 | 1,306 |
| Documents represented in those changes | 181 | 150 |
| Ordinary prefill on the local worker → verify on the other worker | 390 | 232 |
| Verify on either worker, with the policies choosing different donors | 1,219 | 1,074 |
| Switches with equal exact-prefix lengths on both workers | 513 | 1,306 |
| Median candidate block as a share of the changed prompt | 71.1% | 29.9% |
| At 512 tokens, marginal decisions with an earlier verifier opportunity | 189 | 0 |

The counts compare the worker preferred by exact-prefix placement with the worker preferred by joint placement, on identical simulated cache states. Both policies can choose ordinary prefill or verification. Every prompt fit the existing context limit. On ContractNLI the 2,048-token switches gave up 16 cached prefix tokens in 1,011 cases and 32 in 85. The remaining 513 gave up zero. Interleaving eight documents retained 1,597 switches on ContractNLI and 1,168 on QuALITY. In the earlier IDE study, 71 placements changed at 512 tokens, and none at 2,048. The 43 IDE switches from ordinary prefill to verification all cost time on the H100s. The much larger share of a changed ContractNLI prompt covered by the block makes that failure mode worth retesting. [IDE measurements](KV_IDE_GPU_RESULTS.md) · [ContractNLI counts](../results/kv/scrolls_input_screen/contract_nli.json) · [QuALITY counts](../results/kv/scrolls_input_screen/quality.json)

The numeric history component has a separate test at **512 tokens**. In release order, 189 ContractNLI requests across 82 contracts had an earlier verifier opportunity on the chosen worker and a text-only score inside the existing marginal band. For each of the 189, evaluating the frozen linear feedback model at the two possible extremes of the prior failed fraction produced opposite veto decisions. Thus the actual historical fraction could determine whether the scheduler falls back to ordinary prefill. The same check found 181 requests across 78 contracts in interleaved order. No hypothetical fraction was used to update a cache or route a request. A GPU experiment needs the actual preceding verifier results to count vetoes, then paired timings to determine their value. At 2,048 tokens neither dataset triggered the history condition. Those switches test placement.

Layout is a limiting condition. When the same contracts were rendered document-first, ordinary prefix caching already covered the entire 2,048-token candidate on 2,896 of 3,077 eligible requests (94.1%) in release order. The published question-first workload therefore answers a different deployment question from a service that deliberately puts documents first. Both orders within the question-first replay assume completed earlier requests and idle workers. Accepted rows, output agreement, service latency and queueing require separate measurements.

## Reproduction

Run locally from the vllm-tp-study repository root with the existing tokenizer and four-arm research environment. The script checks the pinned archive and fit hashes, reads only the training split, and writes aggregate counts and per-switch IDs to `results/kv/scrolls_input_screen`. The chronological manifests encode a worker as `action // 2`; an odd action means verified reuse. The two entries in `pre` give the ordinary cached prefix length on each worker. [Replay code](../analysis/kv_scrolls_input_screen.py) · [Source data revision](https://huggingface.co/datasets/tau/scrolls/tree/927b875150ac8f02262ddd3b078d33a9debc935b)

```bash
export PYTHONPATH=../kv-four-arm-work/runtime:.
py=../kv-e1-inputs/.pilot-env/bin/python
"$py" -m analysis.kv_scrolls_input_screen contract_nli
"$py" -m analysis.kv_scrolls_input_screen quality
```
