"""Prepare the frozen E1 service packet on a workstation and stage the historical receiver."""

import argparse
from collections import defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np
import pyarrow.parquet as pq
from analysis.kv_openhands_inputs import HASHES
from analysis.kv_scale_render import one_file
from analysis.kv_selective_work import TAU

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
DATA_REV = "baf3a4e4bff514d48ddc08a93a2ade5c126212c7"
MODEL_REV = "b968826d9c46dd6066d109eabc6255188de91218"
PANEL_SHA = "742974983d35d3d3020008a5f66856fd9e370d2e4415e8643cb9f9a05d3e31ea"
PACKET_SHA = "c16d90d28b6ce4eff7948f1ef752e666dc59561eaeb924986dc90ebb7f0c7e61"
RECEIPT = REPO / "results/kv/openhands_final/inputs.sha256"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def assets(folder, fetch):
    from huggingface_hub import hf_hub_download

    shards = []
    for i, expected in enumerate(HASHES):
        name = f"train.raw-{i:05}-of-00003.parquet"
        file = folder / "data" / name
        if fetch and not file.exists():
            hf_hub_download(
                "SWE-Gym/OpenHands-Sampled-Trajectories",
                "data/" + name,
                repo_type="dataset",
                revision=DATA_REV,
                local_dir=folder,
            )
        if digest(file) != expected:
            raise ValueError(f"Unexpected dataset bytes in {file}")
        shards.append(file)
    tokenizer = folder / "tokenizer"
    for line in RECEIPT.read_text().splitlines():
        sha, name = line.split()
        if name not in {
            "model/config.json",
            "model/tokenizer_config.json",
            "model/tokenizer.json",
        }:
            continue
        file = tokenizer / Path(name).name
        if fetch and not file.exists():
            hf_hub_download(
                "Qwen/Qwen3-8B", file.name, revision=MODEL_REV, local_dir=tokenizer
            )
        if digest(file) != sha:
            raise ValueError(f"Unexpected tokenizer bytes in {file}")
    return shards, tokenizer


def render(states, dataset, tokenizer, views):
    wanted = defaultdict(set)
    for rid, state in states.items():
        for reference in [rid] + ([state["donor"]["id"]] if state["donor"] else []):
            rec, turn = map(int, reference.split("/"))
            wanted[rec].add(turn)
    base = 0
    for file in dataset:
        end = base + pq.ParquetFile(file).metadata.num_rows
        rows = {r: turns for r, turns in wanted.items() if base <= r < end}
        one_file((file, base, rows, set()), views, tokenizer_dir=tokenizer)
        base = end


def tokens(views, rid, sha, start, issue, *, truncate=False):
    rec, turn = rid.split("/")
    with np.load(views / (rec + ".npz"), allow_pickle=False) as store:
        info = json.loads(str(store["meta"]))[turn]
        ids = store[turn]
    if info["issue"] != issue or info["start"] != start:
        raise ValueError(f"Render metadata mismatch for {rid}")
    if truncate:
        ids = ids[: start + 2048]
    if hashlib.sha256(ids.astype("<u4", copy=False).tobytes()).hexdigest() != sha:
        raise ValueError(f"Token mismatch for {rid}")
    return ids.tolist()


def make_packet(views, states, panel):
    cases = []
    for stratum in panel:
        for row in stratum["sample"]:
            rid = row["id"]
            state = states[rid]
            target = tokens(views, rid, state["sha256"], state["start"], row["issue"])
            w = state["native"]
            workers = [dict(prefix=p, origin=None) for p in state["prefixes"]]
            donor = state["donor"]
            verify = stratum["mode"] == "verify"
            if (
                (donor is not None) != verify
                or len(target) != row["prompt"]
                or workers[w]["prefix"] != row["prefix"]
            ):
                raise ValueError(f"Baseline state mismatch for {rid}")
            if donor:
                pos = donor["start"]
                cut = tokens(
                    views,
                    donor["id"],
                    donor["sha256"],
                    pos,
                    row["issue"],
                    truncate=True,
                )
                start = state["start"]
                if (
                    target[start : start + 2048] != cut[pos:]
                    or len(cut[pos:]) != 2048
                    or row["prefix"] > start
                ):
                    raise ValueError(f"Invalid verified span for {rid}")
                workers[w]["origin"] = dict(tokens=cut, start=pos)
            cases.append(
                dict(
                    id=rid,
                    native=w,
                    actions={"A_plus": 2 * w + int(verify)},
                    tokens=target,
                    start=state["start"],
                    length=2048,
                    workers=workers,
                )
            )
    cases.sort(
        key=lambda c: hashlib.sha256(
            ("dad-rebuttal-e1-order-v1/" + c["id"]).encode()
        ).digest()
    )
    return dict(cases=cases, design=PANEL_SHA, tau=TAU)


def stage_receiver(out):
    for line in RECEIPT.read_text().splitlines():
        sha, name = line.split()
        if not name.endswith(".py") or name == "kv_openhands_final_receiver.py":
            continue
        src = HERE / "receiver" / name
        if not src.exists():
            src = REPO / "harness" / name
        if digest(src) != sha:
            raise ValueError(f"Original receiver hash mismatch for {name}")
        shutil.copyfile(src, out / name)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--assets",
        type=Path,
        required=True,
        help="data/ contains three shards, tokenizer/ contains three tokenizer files",
    )
    cli.add_argument(
        "--fetch",
        action="store_true",
        help="download missing assets on the workstation",
    )
    cli.add_argument(
        "--out",
        type=Path,
        required=True,
        help="new directory for private packet and receiver",
    )
    args = cli.parse_args()
    if args.out.exists():
        cli.error("--out must be a new directory")
    panel_file = HERE / "baseline_timing_panel.json"
    if digest(panel_file) != PANEL_SHA:
        raise ValueError("Frozen panel hash mismatch")
    states = json.loads((HERE / "inputs/baseline_states.json").read_text())
    dataset, tokenizer = assets(args.assets, args.fetch)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as scratch:
        scratch = Path(scratch)
        views = scratch / "views"
        views.mkdir()
        render(states, dataset, tokenizer, views)
        packet = make_packet(views, states, json.loads(panel_file.read_text()))
        out = scratch / "stage"
        out.mkdir()
        stage_receiver(out)
        path = out / "packet.json.gz"
        payload = json.dumps(packet, separators=(",", ":")).encode()
        if hashlib.sha256(payload).hexdigest() != PACKET_SHA:
            raise ValueError("Packet hash differs from the verified E1 reconstruction")
        with (
            path.open("wb") as f,
            gzip.GzipFile(filename="", mode="wb", fileobj=f, mtime=0) as g,
        ):
            g.write(payload)
        (out / "inputs.sha256").write_text(
            "".join(f"{digest(p)}  {p.name}\n" for p in sorted(out.iterdir()))
        )
        out.rename(args.out)
    cases = packet["cases"]
    print(
        f"Ready: {len(cases)} requests, {sum(c['actions']['A_plus'] % 2 for c in cases)} verified; {args.out}"
    )
    print(f"Uncompressed packet SHA-256 {hashlib.sha256(payload).hexdigest()}")


if __name__ == "__main__":
    main()
