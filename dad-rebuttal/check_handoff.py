"""Offline handoff checks. Uses only the Python standard library."""

import hashlib
import json
from pathlib import Path
from trace_input import groups

HERE = Path(__file__).resolve().parent


def main():
    for line in (HERE / "SHA256SUMS").read_text().splitlines():
        expected, name = line.split("  ")
        with (HERE / name).open("rb") as f:
            actual = hashlib.file_digest(f, "sha256").hexdigest()
        if actual != expected:
            raise SystemExit(f"Checksum mismatch: {name}")
    panel = json.loads((HERE / "baseline_timing_panel.json").read_text())
    states = json.loads((HERE / "inputs/baseline_states.json").read_text())
    ids = {r["id"] for s in panel for r in s["sample"]}
    verified = {r["id"] for s in panel if s["mode"] == "verify" for r in s["sample"]}
    sizes = (len(panel), len(ids), len(verified), sum(s["population"] for s in panel))
    if (
        sizes != (17, 192, 50, 41148)
        or ids != set(states)
        or verified != {k for k, v in states.items() if v["donor"]}
    ):
        raise SystemExit("Frozen panel/state mismatch")
    group_count = events = 0
    for group in groups():
        if len(group["events"]) != len(group["clock"]):
            raise SystemExit("Trace length mismatch")
        events += len(group["clock"])
        group_count += 1
    if (group_count, events) != (610, 114461):
        raise SystemExit("Incomplete source clock")
    print(
        "OK: 610 replay groups, 114461 source turns; E1 has 192 requests (142 ordinary, 50 verified), 17 strata, 41148 admissions."
    )


if __name__ == "__main__":
    main()
