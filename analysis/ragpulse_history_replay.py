#!/usr/bin/env python3
"""Measure opportunities for two replicas to use passage-level history, using only CPU.

Usage: python ragpulse_history_replay.py /path/to/RAGPulse/data
Optional: --budgets 16384 65536 --lookback 128

Data: https://github.com/flashserve/RAGPulse/tree/7da286becf0f049b2bcb1e5a11d9ba8eb638eff4/data
Needs 0_trace.jsonl and 2_passages.jsonl. Standard Python 3.10+; no other dependencies.
The output is JSON. Units for capacity are the released passage token lengths.
This models cold caches, round-robin dispatch, LRU eviction and admission on
all-miss requests. A local hit supplies a simulated observation. The simulation
has no weights, activations, service durations, real verification or prefix KV.
Same-timestamp arrivals all inspect the prior snapshot. State changes are then
applied in input order; on a local read a removed entry stays removed.
"""
import argparse
from collections import Counter, OrderedDict, deque
from hashlib import sha256
from itertools import groupby
import json
from pathlib import Path


def read_records(path):
    with path.open() as file:
        return [json.loads(line) for line in file if line.strip()]


def recurrence_counts(batches, lookback):
    seen = Counter()
    recent = deque()
    twice = 0
    for batch in batches:
        for passages in batch:
            twice += any(seen[p] >= 2 for p in passages)
        for passages in batch:
            seen.update(passages)
            if lookback is not None:
                recent.append(passages)
                if len(recent) > lookback:
                    seen.subtract(recent.popleft())
    return twice


def replica_counts(batches, lengths, budget):
    caches = [OrderedDict(), OrderedDict()]  # passage ID -> observed since admission
    used = [0, 0]
    counts = Counter()
    request_number = 0
    for batch in batches:
        events = []
        for passages in batch:
            worker = request_number % 2
            request_number += 1
            hits = [set(passages).intersection(cache.keys()) for cache in caches]
            observed = [{p for p in hit if cache[p]} for cache, hit in zip(caches, hits)]
            counts["same_passage_resident_on_both"] += bool(hits[0] & hits[1])
            counts["same_passage_observed_on_both"] += bool(observed[0] & observed[1])
            counts["any_passage_observed_on_either"] += bool(observed[0] | observed[1])
            events.append((worker, passages, hits[worker]))
        for worker, passages, hits in events:
            cache = caches[worker]
            for p in passages:
                if p in hits and p in cache:
                    cache[p] = True
                    cache.move_to_end(p)
                elif not hits and p not in cache:
                    cache[p] = False
                    used[worker] += lengths[p]
                    while used[worker] > budget:
                        victim, _ = cache.popitem(last=False)
                        used[worker] -= lengths[victim]
    return dict(counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("data", type=Path)
    parser.add_argument("--budgets", nargs="+", type=int, default=[16384, 65536])
    parser.add_argument("--lookback", type=int, default=128)
    args = parser.parse_args()
    if min(args.budgets) < 1 or args.lookback < 1:
        parser.error("Budgets and lookback must be positive.")
    trace = args.data / "0_trace.jsonl"
    passage_file = args.data / "2_passages.jsonl"
    records = read_records(trace)
    lengths = {r["passage_id"]: r["token_length"] for r in read_records(passage_file)}
    timestamps = [int(r["timestamp"]) for r in records]
    if timestamps != sorted(timestamps):
        raise ValueError("Trace must be in arrival order.")
    # Deduplicate IDs within one arrival and preserve the retrieval order for LRU.
    batches = [[tuple(dict.fromkeys(r["hash_ids"]["passages_ids"])) for r in batch]
               for _, batch in groupby(records, key=lambda r: int(r["timestamp"]))]
    summary = {
        "arrivals": len(records),
        "arrivals_with_passages": sum(bool(row) for batch in batches for row in batch),
        "two_prior_arrivals_global": recurrence_counts(batches, None),
        "lookback_arrivals": args.lookback,
        "two_prior_arrivals_in_lookback": recurrence_counts(batches, args.lookback),
        "per_replica_passage_token_budgets": {n: replica_counts(batches, lengths, n) for n in args.budgets},
        "sha256": {p.name: sha256(p.read_bytes()).hexdigest() for p in (trace, passage_file)},
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
