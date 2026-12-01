"""Arrival-level proxies for recurring context in the pinned RAGPulse passage-ID sequence."""
import argparse
from collections import Counter
from hashlib import sha256
from itertools import groupby
import json
from pathlib import Path

from analysis.ragpulse_history_replay import read_records


def summarize(records):
    previous = {}
    counts = Counter()
    for _, batch in groupby(records, key=lambda r: int(r["timestamp"])):
        pending = []
        for record in batch:
            passages = record["hash_ids"]["passages_ids"]
            flags = set()
            for i, passage in enumerate(passages):
                prefix = tuple(passages[:i])
                if passage in previous:
                    flags.add("any_passage_seen")
                    old = previous[passage]
                    if prefix and old and old[-1] == prefix[-1]:
                        flags.add("same_immediate_preceding_passage")
                        if old == prefix:
                            flags.add("same_entire_nonempty_preceding_passage_list")
                pending.append((passage, prefix))
            counts.update(flags)
        # A tie sees only earlier timestamps. Input order breaks ties for later lookups.
        previous.update(pending)
    return {"arrivals": len(records), **counts}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("trace", type=Path)
    path = p.parse_args().trace
    source_hash = sha256(path.read_bytes()).hexdigest()
    if source_hash != json.loads(Path("results/kv/e0.json").read_text())["sha256"][path.name]:
        raise ValueError("unexpected trace")
    print(json.dumps(dict(sha256=source_hash, **summarize(read_records(path))), sort_keys=True, indent=2))
