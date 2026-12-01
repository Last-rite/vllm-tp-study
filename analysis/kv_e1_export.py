"""Export the paired probe outputs with source-row identity and explicit simulated event times."""
import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from analysis.kv_e1_oracle import digest, summarize


def export(episodes, directory, output):
    seal = json.loads((directory/"freeze.json").read_text())
    if seal["episodes"] != digest(episodes) or seal["predictions"] != digest(directory/"predictions.jsonl"):
        raise ValueError("input provenance mismatch")
    tau = seal["fit"]["tau"]
    table = []
    for line in episodes.read_text().splitlines():
        ep = json.loads(line)
        rid = ep["request"]
        with np.load(directory/f"{rid}.prepare.npz") as shard:
            priors = shard["prior"]
            outcomes = shard["outcome"] if ep["split"] == "train" else None
        if outcomes is None:
            with np.load(directory/f"{rid}.reveal.npz") as shard:
                outcomes = shard["outcome"]
        for w, worker in enumerate("AB"):
            for stage, scores, ready, target in (("prime", priors[w], 1+2*w, ep["primes"][w]),
                                                 ("paired_target", outcomes[w], 5, ep["target"])):
                for i,(s,e,l1) in enumerate(scores):
                    table.append({"family": ep["family"], "split": ep["split"], "episode": rid,
                                  "request": ep["question_ids"][w] if stage == "prime" else rid,
                                  "worker": worker, "generation": f"{rid}-{worker}", "stage": stage,
                                  "source": ep["donors"][w]["start"]+i, "target": target["start"]+i,
                                  "s": float(s), "e": float(e), "mean_abs_drift": float(l1),
                                  "pass_bit": int(s <= tau), "logical_ready_tick": ready})
    pq.write_table(pa.Table.from_pylist(table), output, compression="zstd")
    print(f"{len(table)} rows")


def recheck(directory):
    """Rebuild the reported metrics from portable records without the checkpoint."""
    seal = json.loads((directory/"freeze.json").read_text())
    pred = directory/"predictions.jsonl"
    if digest(pred) != seal["predictions"]:
        raise ValueError("prediction digest mismatch")
    records = {"validation": [], "test": []}
    pairs = {}
    for r in pq.read_table(directory/"observations.parquet",
                           filters=[("stage", "=", "paired_target")]).to_pylist():
        key = (r["split"], r["family"], r["episode"], r["worker"])
        pairs.setdefault(key, []).append(r)
    for line in pred.read_text().splitlines():
        row = json.loads(line)
        raw = []
        for w in "AB":
            rows = sorted(pairs.pop((row["split"], row["family"], row["request"], w)),
                          key=lambda r: r["target"])
            if len({r["target"] for r in rows}) != row["matched_per_worker"] or len(rows) != row["matched_per_worker"]:
                raise ValueError("wrong number of verifier rows")
            raw.append([[r["s"], r["e"], r["mean_abs_drift"]] for r in rows])
        records[row["split"]].append((row, np.array(raw)))
    if any(split != "train" for split, *_ in pairs):
        raise ValueError("unpaired held-out observation")
    return {s: summarize(r, seal["fit"]["tau"]) for s,r in records.items()}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="stage", required=True)
    exp = commands.add_parser("export")
    for key in ("episodes","directory","output"):
        exp.add_argument(key, type=Path)
    commands.add_parser("recheck").add_argument("directory", type=Path)
    a = p.parse_args()
    if a.stage == "export":
        export(a.episodes, a.directory, a.output)
    else:
        print(json.dumps(recheck(a.directory), indent=2, allow_nan=False))
