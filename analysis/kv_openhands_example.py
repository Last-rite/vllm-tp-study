"""Export one self-contained pre-dispatch agent workload, in Qwen token IDs, for a local harness."""

import argparse
from pathlib import Path
from analysis.kv_cache_residency import digest, read
from analysis.kv_openhands_hardware import LOCK as MOCK, VIEWS as MOCK_VIEWS
from analysis.kv_openhands_natural_measure import LOCK as RECORDED
from analysis.kv_openhands_natural import VIEWS as RECORDED_VIEWS
from analysis.kv_overnight_screen import atomic_json, private_rows
from analysis.kv_recurrence_inputs import token_hash


def export(kind, issue, out):
    lock, views = (
        (MOCK, MOCK_VIEWS) if kind == "constructed" else (RECORDED, RECORDED_VIEWS)
    )
    rows = read(lock)["rows"]
    matches = [r for r in rows if issue is None or r["tag"] == issue]
    if not matches:
        raise ValueError("Available issues: " + ", ".join(r["tag"] for r in rows))
    r = matches[0]
    offered = [
        dict(
            worker=w,
            origin=d["origin"],
            previous=d["last"],
            previous_accepted_rows=r["estimates"][w]["past"],
        )
        for w, d in enumerate(r["ds"])
    ]
    hashes = {r["target"]} | {d[k] for d in offered for k in ("origin", "previous")}
    bank = private_rows(views / (r["tag"] + ".json.gz"))["views"]
    selected = {h: bank[h] for h in sorted(hashes)}
    assert all(token_hash(v["tokens"]) == h for h, v in selected.items())
    assert (
        len(
            {
                tuple(v["tokens"][v["start"] : v["start"] + 2048])
                for v in selected.values()
            }
        )
        == 1
    )
    data = dict(
        source_lock_sha256=digest(lock),
        kind=kind,
        issue=r["tag"],
        length=4096,
        reusable_rows=2048,
        wait_worker1_minus_worker0_ms=r.get("gap", 0),
        incoming=r["target"],
        donors=offered,
        views=selected,
    )
    if out.exists() and read(out) != data:
        raise FileExistsError(out)
    atomic_json(out, data)
    print(
        f"{kind}: {r['tag']}, {len(selected)} distinct prompts, two completed donor histories -> {out}"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("kind", choices=("recorded", "constructed"))
    p.add_argument("out", type=Path)
    p.add_argument("--issue")
    a = p.parse_args()
    export(a.kind, a.issue, a.out)
