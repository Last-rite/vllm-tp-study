"""Validate decoded tool names and arguments against the actual tool definitions for each issue."""

from collections import Counter
import json
import pyarrow.parquet as pq
from jsonschema import Draft7Validator
from analysis.kv_cache_residency import read, digest
from analysis.kv_openhands_inputs import WORK as RAW, nonnull
from analysis.kv_scale_frame import PUB, WORK
from analysis.kv_long_agent_external import keep
from harness.kv_four_arm_quality import identity


def validators():
    targets = {r["record"]: r for r in read(PUB / "snapshots.json")["rows"]}
    offset = 0
    schemas = {}
    for p in sorted(RAW.glob("*.parquet")):
        file = pq.ParquetFile(p)
        for g in range(file.metadata.num_row_groups):
            n = file.metadata.row_group(g).num_rows
            chosen = [ix for ix in targets if offset <= ix < offset + n]
            if chosen:
                block = file.read_row_group(
                    g, columns=["instance_id", "tools", "messages"]
                )
                for ix in chosen:
                    record = block.slice(ix - offset, 1).to_pylist()[0]
                    target = targets[ix]
                    name = target["id"]
                    assert name == record["instance_id"]
                    db = {}
                    for t in nonnull(record["tools"]):
                        f = t["function"]
                        s = f.get("parameters", {"type": "object", "maxProperties": 0})
                        if isinstance(s, str):
                            s = json.loads(s)
                        Draft7Validator.check_schema(s)
                        db[f["name"]] = Draft7Validator(s)
                    gold = [
                        m
                        for m in nonnull(record["messages"])
                        if m["role"] == "assistant"
                    ][target["turn"]]["tool_calls"]
                    gold = [
                        [
                            f["function"]["name"],
                            json.loads(f["function"]["arguments"])
                            if isinstance(f["function"]["arguments"], str)
                            else f["function"]["arguments"],
                        ]
                        for f in gold
                    ]
                    assert identity(gold) == target["gold"]
                    schemas[name] = db, valid(db, gold)
            offset += n
    assert len(schemas) == len(targets)
    return schemas


def valid(db, action):
    return bool(action) and all(
        name in db and db[name].is_valid(args) for name, args in action
    )


def report():
    dbs = validators()
    raw = read(WORK / "quality/result.json")
    decisions = read(PUB / "decisions.json")["rows"]
    frame = {r["id"]: r for r in decisions}
    by_arm = Counter()
    rows = []
    for card in raw["cards"]:
        for r in card["rows"]:
            i = r["id"]
            db, _ = dbs[i]
            ok = {k: valid(db, o["action"]) for k, o in r["outputs"].items()}
            rows.append(dict(id=i, valid=ok))
            for arm, a in dict(
                **frame[i]["actions"], ordinary=2 * frame[i]["native"]
            ).items():
                by_arm[arm] += ok[str(a)]
    assert len(rows) == len(frame)
    keep(
        PUB / "tool-schema-results.json",
        dict(
            raw=digest(WORK / "quality/result.json"),
            source=digest(PUB / "snapshots.json"),
            real_recorded_valid=sum(v for _, v in dbs.values()),
            declared_schema_valid=dict(by_arm),
            issues=rows,
        ),
    )


if __name__ == "__main__":
    import sys

    if "--check" in sys.argv:
        d = validators()
        print(
            "ground truth schema validation",
            sum(pass_ for _, pass_ in d.values()),
            "/",
            len(d),
        )
    else:
        report()
