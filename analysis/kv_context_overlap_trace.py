"""Count suffix lengths certified by consecutive matching passage IDs before a reused passage."""
import argparse
from collections import Counter, OrderedDict
from itertools import groupby
import json
from pathlib import Path

from analysis.ragpulse_history_replay import read_records
from analysis.kv_e0_preceding_passages import summarize
from hashlib import sha256


def matching_tokens(old, new, lengths):
    tokens = 0
    for left, right in zip(reversed(old), reversed(new)):
        if left != right:
            break
        tokens += lengths[left]
    return tokens


def length_counts(records, lengths):
    last = {}
    thresholds = (1, 10, 20, 30, 40)
    counts = Counter()
    for _, batch in groupby(records, key=lambda r: int(r["timestamp"])):
        pending = []
        for r in batch:
            most = -1
            for i, pid in enumerate(r["hash_ids"]["passages_ids"]):
                prefix = tuple(r["hash_ids"]["passages_ids"][:i])
                if pid in last:
                    most = max(most, matching_tokens(last[pid], prefix, lengths))
                pending.append((pid, prefix))
            if most >= 0:
                counts["seen"] += 1
                for t in thresholds:
                    counts[str(t)] += most >= t
        last.update(pending)
    counts["arrivals"] = len(records)
    return dict(counts)


def replica_length_counts(records, lengths, budget):
    # Each resident passage stores the context of the most recent simulated local hit.
    caches = [OrderedDict(), OrderedDict()]
    used = [0, 0]
    counts = Counter()
    arrival = 0
    for _, batch in groupby(records, key=lambda r: int(r["timestamp"])):
        updates = []
        for r in batch:
            passages = r["hash_ids"]["passages_ids"]
            contexts = {p: tuple(passages[:i]) for i, p in enumerate(passages)}
            hits = [set(contexts).intersection(cache) for cache in caches]
            equal = sum(lengths[p] for p in hits[0]) == sum(lengths[p] for p in hits[1])
            pairs = [tuple(matching_tokens(cache[p], ctx, lengths) for cache in caches)
                     for p, ctx in contexts.items()
                     if all(cache.get(p) is not None for cache in caches)]
            if pairs:
                counts["both_observed"] += 1
                counts["both_observed_equal_hits"] += equal
                for k in (10, 20, 30, 40):
                    one = any(max(pair) >= k for pair in pairs)
                    counts[f"either_at_least_{k}"] += one
                    counts[f"either_at_least_{k}_equal_hits"] += one and equal
                    counts[f"both_at_least_{k}"] += any(min(pair) >= k for pair in pairs)
            worker = arrival % 2
            updates.append((worker, contexts, hits[worker]))
            arrival += 1
        for worker, contexts, hits in updates:
            cache = caches[worker]
            for pid, prefix in contexts.items():
                if pid in hits and pid in cache:
                    cache[pid] = prefix
                    cache.move_to_end(pid)
                elif not hits and pid not in cache:
                    cache[pid] = None
                    used[worker] += lengths[pid]
                    while used[worker] > budget:
                        victim, _ = cache.popitem(last=False)
                        used[worker] -= lengths[victim]
    return dict(counts)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    data = p.parse_args().data
    paths = [data/"0_trace.jsonl", data/"2_passages.jsonl"]
    hashes = {path.name: sha256(path.read_bytes()).hexdigest() for path in paths}
    assert hashes == json.loads(Path("results/kv/e0.json").read_text())["sha256"]
    events = read_records(paths[0])
    lengths = {p["passage_id"]:p["token_length"] for p in read_records(paths[1])}
    assert min(lengths.values()) >= 0
    result = length_counts(events, lengths)
    check = summarize(events)
    assert result["seen"] == check["any_passage_seen"]
    reference = json.loads(Path("results/kv/e0_equal_hits.json").read_text())
    replicas = {}
    for budget, row in reference.items():
        replica = replica_length_counts(events, lengths, int(budget))
        assert replica["both_observed"] == row["observed_same"]
        assert replica["both_observed_equal_hits"] == row["observed_same_and_equal_tokens"]
        replicas[budget] = replica
    print(json.dumps(dict(sha256=hashes, counts=result, per_replica_budget=replicas),sort_keys=True,indent=2))
