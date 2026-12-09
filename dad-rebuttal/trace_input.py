"""Read token-free cache observations. Block and span identities are local to a replay group."""

import gzip
import json
from pathlib import Path

TRACE = Path(__file__).resolve().parent / "inputs/trace.jsonl.gz"


def groups():
    with gzip.open(TRACE, "rt") as stream:
        for line in stream:
            yield json.loads(line)


def requests(group):
    from analysis.kv_cache_residency import Event

    parents = dict(group["parents"])
    result = {}
    for e, row in zip(group["clock"], group["events"], strict=True):
        if row is None:
            continue
        length, node, span = row
        chain = []
        while node:
            chain.append(node)
            node = parents.get(node, node - 1)
        if len(chain) != length // 16:
            raise ValueError("Invalid prefix-block chain")
        rid = e["record"], e["turn"]
        ev = Event(
            e["issue"], "native", length, tuple(reversed(chain)), rid, None, 0, True
        )
        observation = (
            None if span is None else ((e["issue"], span[0]), span[1], span[2])
        )
        result[rid] = ev, observation
    return result
