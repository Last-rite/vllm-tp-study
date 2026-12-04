"""Run the unmodified anchor-service receiver twice, once per allocated GPU."""

import gzip
import json
import os
from pathlib import Path
import subprocess
import sys

import torch


def case_order(rank, count):
    return [
        2 * i + (rank ^ phase ^ (i % 2)) for phase in range(2) for i in range(count)
    ]


def main():
    assert os.environ["SLURM_JOB_ID"] and torch.cuda.device_count() == 2
    root = Path.cwd()
    with gzip.open("probe.json.gz", "rt") as f:
        packet = json.load(f)
    count = len(packet["cases"]) // 2
    assert count and 2 * count == len(packet["cases"])
    devices = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    assert len(devices) == len(set(devices)) == 2
    uuids = [str(torch.cuda.get_device_properties(i).uuid) for i in range(2)]
    assert len(set(uuids)) == 2
    processes = []
    try:
        for rank, device in enumerate(devices):
            directory = root / f"replica-{rank}"
            directory.mkdir()
            (directory / "model").symlink_to(root / "model", target_is_directory=True)
            order = case_order(rank, count)
            arranged = dict(packet, cases=[packet["cases"][i] for i in order])
            with gzip.open(directory / "probe.json.gz", "wt") as f:
                json.dump(arranged, f)
            processes.append(
                subprocess.Popen(
                    [sys.executable, "-u", str(root / "kv_anchor_service.py")],
                    cwd=directory,
                    env=dict(os.environ, CUDA_VISIBLE_DEVICES=device),
                )
            )
        for process in processes:
            if process.wait() != 0:
                raise RuntimeError("Receiver failed")
    finally:
        for process in processes:
            if process.poll() is None:
                process.terminate()
                process.wait()
    cards = [
        json.loads((root / f"replica-{i}" / "anchor.json").read_text())
        for i in range(2)
    ]
    for i, card in enumerate(cards):
        assert (
            card["job"] == os.environ["SLURM_JOB_ID"]
            and card["design"] == packet["design"]
        )
        assert [r["id"] for r in card["rows"]] == [
            packet["cases"][j]["id"] for j in case_order(i, count)
        ]
        assert "H100" in card["device"]
    out = dict(
        design=packet["design"],
        job=cards[0]["job"],
        uuids=uuids,
        devices=[c["device"] for c in cards],
        rows=[
            dict(
                id=e["id"],
                cards=[next(r for r in c["rows"] if r["id"] == e["id"]) for c in cards],
            )
            for e in packet["cases"]
        ],
    )
    Path("crossover.json").write_text(json.dumps(out, allow_nan=False))


if __name__ == "__main__":
    main()
