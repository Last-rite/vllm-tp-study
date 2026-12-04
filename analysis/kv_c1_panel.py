"""Seal the issue-7 H100 panel using geometry and recorded actions only."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path


def select_panel(receivers):
    sources = []
    pools = {"unlock": [], "rank": []}
    eligible = []
    for j, directory in enumerate(receivers):
        file = directory / "packet.json.gz"
        data = file.read_bytes()
        packet = json.loads(gzip.decompress(data))
        sources.append(
            {"packet": hashlib.sha256(data).hexdigest(), "seal": packet["seal"]}
        )
        for task in packet["tasks"]:
            if task["n"] != 2048:
                continue
            i = task["i"]
            row = packet["views"][str(i)]
            a, b = [task["choices"][arm] for arm in ("A_plus", "B")]
            if task["group"] == "010-0to1":
                group = "unlock"
            elif (
                task["group"] == "010-1to1"
                and task["pre"][a // 2] == 16
                and task["pre"][b // 2] == 0
            ):
                group = "rank"
            else:
                continue
            record = {"i": i, "source": j, "group": group, "tokens": len(row["tokens"])}
            pools[group].append(record)
            if (
                group == "unlock"
                and row["start"] >= 16
                and sorted(task["pre"]) == [0, 16]
            ):
                eligible.append(record)
    assert [len(pools[g]) for g in pools] == [53, 93]
    for label, pool in pools.items():
        pool.sort(
            key=lambda r: hashlib.sha256(
                f"issue7-c1-v1/{label}/{r['i']}".encode()
            ).digest()
        )
    eligible.sort(key=lambda r: (r["tokens"], r["i"]))
    sequence = []
    for j in range(53):
        if j % 2 == 0 and j // 2 < 24:
            sequence.append(pools["rank"][j // 2])
        sequence.append(pools["unlock"][j])
    assert len({r["i"] for r in sequence}) == 77
    return dict(
        sources=sources,
        probe=[eligible[0], eligible[len(eligible) // 2], eligible[-1]],
        schedule=sequence,
        primary_counts={"rank": 24, "unlock": 53},
        hash_seed="issue7-c1-v1",
        timed_repeats=2,
        warmups=1,
        receiver_sources={
            f.name: hashlib.sha256(f.read_bytes()).hexdigest()
            for f in sorted(receivers[0].glob("*.py"))
        },
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("receivers", type=Path, nargs=2, metavar="RECEIVER")
    print(json.dumps(select_panel(ap.parse_args().receivers), indent=2))
