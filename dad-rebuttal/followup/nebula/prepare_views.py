"""Render only public turns with a marked span, from the hash-locked public inputs."""

import argparse
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq
from analysis.kv_scale_render import one_file
from prepare_e1 import assets
from trace_input import groups


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--fetch", action="store_true")
    args = p.parse_args()
    shards, tokenizer = assets(args.assets, args.fetch)
    args.out.mkdir(parents=True, exist_ok=False)
    want = defaultdict(set)
    for g in groups():
        for row, event in zip(g["clock"], g["events"], strict=True):
            if event and event[2]:
                want[row["record"]].add(row["turn"])
    base = 0
    for file in shards:
        end = base + pq.ParquetFile(file).metadata.num_rows
        part = {r: v for r, v in want.items() if base <= r < end}
        one_file((file, base, part, set()), args.out, tokenizer_dir=tokenizer)
        base = end
    assert len(list(args.out.glob("*.npz"))) == len(want)
    print(
        f"Rendered {sum(map(len, want.values()))} marked turns across {len(want)} records."
    )


if __name__ == "__main__":
    main()
