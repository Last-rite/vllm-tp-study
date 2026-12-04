"""Validate a sealed C1 JSONL receipt and summarize paired physical service times."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, median


def summarize(panel_path, receipt):
    panel = json.loads(panel_path.read_bytes())
    events = [json.loads(line) for line in receipt.read_text().splitlines()]
    environment = events[0]
    assert environment["event"] == "environment"
    assert environment["panel_sha256"] == sha256(panel_path.read_bytes()).hexdigest()
    fixed = next((r["backend"] for r in events if r["event"] == "fixed_backend"), None)
    probes = []
    for row in events:
        if row["event"] != "probe_default":
            continue
        actions = row["times"]["default"]
        probes.append(
            dict(
                i=row["i"],
                tokens=row["tokens"],
                default_ms={a: median(v) for a, v in actions.items()},
                states=row["states"]["default"],
            )
        )

    def reported_trace(r):
        return {
            a: {
                op.removeprefix("aten::_scaled_dot_product_"): n
                for op, n in v["operators"].items()
                if op.startswith("aten::_scaled_dot_product_")
            }
            for a, v in r["actions"].items()
        }

    trace_summary = [
        dict(
            i=r["i"],
            tokens=r["tokens"],
            backend=r["backend"],
            operators=reported_trace(r),
        )
        for r in events
        if r["event"] == "trace"
    ]
    groups = defaultdict(list)
    mismatches = defaultdict(Counter)
    rows = [r for r in events if r["event"] == "case"]
    for i, r in enumerate(rows):
        assert r["row"] == panel["schedule"][i]
        group = r["row"]["group"]
        deltas = {}
        for backend in ["default", fixed]:
            times = r["times"][backend]
            assert all(
                len(v) == panel["timed_repeats"] and min(v) > 0 for v in times.values()
            )
            m = {a: median(v) for a, v in times.items()}
            deltas[backend] = {"local_minus_joint": m["local"] - m["joint"]}
            if group == "unlock":
                deltas[backend].update(
                    ordinary_gap=m["local"] - m["donor_ordinary"],
                    same_worker_reuse=m["donor_ordinary"] - m["joint"],
                )
        deltas["forced_minus_default"] = {
            k: deltas[fixed][k] - v for k, v in deltas["default"].items()
        }
        for a, st in r["states"]["default"].items():
            alt = r["states"][fixed][a]
            mismatches[group]["action_comparisons"] += 1
            mismatches[group]["top1_changes"] += int(st["top1"] != alt["top1"])
            if "mask" in st:
                mismatches[group]["verified_comparisons"] += 1
                mismatches[group]["mask_changes"] += int(st["mask"] != alt["mask"])
        groups[group].append(deltas)
    effects = {}
    for group, values in groups.items():
        effects[group] = {"n": len(values), "states": mismatches[group]}
        for b, cols in values[0].items():
            effects[group][b] = {k: mean(v[b][k] for v in values) for k in cols}
    failures = [
        {k: r[k] for k in ["i", "tokens", "backend", "action", "error"]}
        for r in events
        if r["event"] == "incompatible"
    ]
    return dict(
        environment=environment,
        receipt_sha256=sha256(receipt.read_bytes()).hexdigest(),
        selected=fixed,
        failures=failures,
        traces=trace_summary,
        probes=probes,
        groups=effects,
        stop=next((r for r in events if r["event"] == "stop"), None),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", type=Path)
    parser.add_argument("receipt", type=Path)
    a = parser.parse_args()
    print(json.dumps(summarize(a.panel, a.receipt), indent=2))
