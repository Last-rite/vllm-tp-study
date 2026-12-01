"""E0 extension: compare passage-token hit counts before round-robin dispatch."""
import argparse
import hashlib
from collections import Counter, OrderedDict
from itertools import groupby
import json
from pathlib import Path

from analysis.ragpulse_history_replay import read_records


def counts(records, lengths, budget):
    cache = [OrderedDict(), OrderedDict()]
    used = [0, 0]
    arrival_index = 0
    summary = Counter()
    for _, batch in groupby(records, key=lambda r: int(r["timestamp"])):
        updates = []
        for record in batch:
            passages = tuple(dict.fromkeys(record["hash_ids"]["passages_ids"]))
            hits = [set(passages).intersection(c) for c in cache]
            observed = [{p for p in hit if c[p]} for hit,c in zip(hits,cache)]
            n = [sum(lengths[p] for p in hit) for hit in hits]
            shared_obs = bool(observed[0] & observed[1])
            summary["arrivals"] += 1
            summary["resident_same"] += bool(hits[0] & hits[1])
            summary["observed_same"] += shared_obs
            summary["observed_either"] += bool(observed[0] | observed[1])
            summary["positive_equal_hit_tokens"] += n[0] == n[1] and n[0] > 0
            summary["observed_same_and_equal_tokens"] += shared_obs and n[0] == n[1]
            summary["observed_same_and_unequal_tokens"] += shared_obs and n[0] != n[1]
            owner = arrival_index % 2
            updates.append((owner, passages, hits[owner]))
            arrival_index += 1
        for owner, passages, hits in updates:
            c = cache[owner]
            for p in passages:
                if p in hits and p in c:
                    c[p] = True
                    c.move_to_end(p)
                elif not hits and p not in c:
                    c[p] = False
                    used[owner] += lengths[p]
                    while used[owner] > budget:
                        victim, _ = c.popitem(last=False)
                        used[owner] -= lengths[victim]
    return dict(summary)


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("data", type=Path)
    args.add_argument("--canonical", type=Path, default=Path("results/kv/e0.json"))
    a = args.parse_args()
    canonical = json.loads(a.canonical.read_text())
    for name,sha in canonical["sha256"].items():
        if hashlib.sha256((a.data/name).read_bytes()).hexdigest() != sha:
            raise ValueError("E0 source digest mismatch")
    records = read_records(a.data/"0_trace.jsonl")
    lengths = {r["passage_id"]: r["token_length"] for r in read_records(a.data/"2_passages.jsonl")}
    summary = {}
    for budget, ref in canonical["per_replica_passage_token_budgets"].items():
        row = counts(records, lengths, int(budget))
        if [row[k] for k in ("arrivals","resident_same","observed_same","observed_either")] != [
                canonical["arrivals"], ref["same_passage_resident_on_both"],
                ref["same_passage_observed_on_both"], ref["any_passage_observed_on_either"]]:
            raise ValueError("policy diverged from Appendix A")
        summary[budget] = row
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
