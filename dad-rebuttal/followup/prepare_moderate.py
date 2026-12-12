"""Build four new paired ContractNLI moderate-load packets from pinned public inputs."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
from huggingface_hub import hf_hub_download
from analysis import kv_scrolls_input_screen as dataset
from analysis import rebuttal_e3_jobs as jobs
from analysis.kv_cache_residency import digest, read
from analysis.kv_local_mode_transfer import LOCK
from analysis.kv_overnight_screen import fingerprint
from analysis.rebuttal_e3_inputs import requests, build
from prepare_e1 import MODEL_REV, RECEIPT, stage_receiver

SEEDS = (73201, 73202, 73203, 73204)


def source(assets, fetch):
    dataset.WORK = assets
    dataset.TOKENIZER = assets / "tokenizer" / "tokenizer.json"
    for line in RECEIPT.read_text().splitlines():
        sha, name = line.split()
        if name not in {
            "model/config.json",
            "model/tokenizer_config.json",
            "model/tokenizer.json",
        }:
            continue
        path = dataset.TOKENIZER.parent / Path(name).name
        if fetch and not path.exists():
            hf_hub_download(
                "Qwen/Qwen3-8B", path.name, revision=MODEL_REV, local_dir=path.parent
            )
        if not path.exists() or digest(path) != sha:
            raise ValueError(f"Missing or mismatched tokenizer file {path}")
    path = assets / "contract_nli.zip"
    if fetch and not path.exists():
        hf_hub_download(
            "tau/scrolls",
            path.name,
            repo_type="dataset",
            revision=dataset.REV,
            local_dir=assets,
        )
    if not path.exists() or digest(path) != dataset.HASHES["contract_nli"]:
        raise ValueError(f"Missing or mismatched source {path}")


def add_warm(packet, cal):
    # Use exactly the training contract and six warm steps in rebuttal_e3_jobs.add_warm.
    by_key = {}
    for row in cal:
        if row["key"]:
            by_key.setdefault(row["key"], []).append(row)
    key = min(
        (k for k, v in by_key.items() if len(v) >= 4),
        key=lambda k: fingerprint("rebuttal-v1/e3-warm", k),
    )
    ordinary = sorted(
        (r for r in cal if r["key"] is None), key=lambda r: len(r["tokens"])
    )
    start = len(packet["requests"])
    packet["requests"].extend(
        [ordinary[-1], ordinary[len(ordinary) // 2], *by_key[key][:4]]
    )
    packet["warm"] = [[start + j, int(j >= 3)] for j in range(6)]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets", required=True, type=Path)
    p.add_argument("--fetch", action="store_true")
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args()
    if a.out.exists():
        p.error("--out must be new")
    source(a.assets, a.fetch)
    val, cal = requests("validation"), requests("train")
    assert not {r["doc"] for r in val} & {r["doc"] for r in cal}
    expected = read(jobs.PUB / "inputs.json")
    assert digest(LOCK) == expected["scorer"]
    for split, rows in (("measure", val), ("calibrate", cal)):
        assert (
            len(rows),
            len({r["doc"] for r in rows}),
            sum(r["key"] is not None for r in rows),
        ) == tuple(
            expected[split][k] for k in ("requests", "contracts", "span_candidates")
        )
    packet = jobs.base(build("measure", val))
    add_warm(packet, cal)
    calibration = read(jobs.PUB / "calibration.json")
    packet["service_fit"] = calibration["service_fit"]
    a.out.mkdir(parents=True)
    stage_receiver(a.out)
    import shutil

    shutil.copyfile(Path("harness/rebuttal_e3_live.py"), a.out / "rebuttal_e3_live.py")
    manifests = {}
    for j, seed in enumerate(SEEDS):
        stream = np.random.default_rng(seed).permutation(len(val)).tolist()[:300]
        # Cross load order and arm order in a 2-by-2 counterbalance.
        blocks = []
        for load in (0.5, 0.75) if j < 2 else (0.75, 0.5):
            rate = load * calibration["capacity_mean_rps"]
            arr = [
                int(x * 1e9)
                for x in jobs.poisson(rate, len(stream), seed + int(100 * load))
            ]
            order = (
                ("local", "joint")
                if (j % 2 == int(load == 0.75))
                else ("joint", "local")
            )
            for arm in order:
                blocks.append(
                    dict(
                        label=f"s{seed}-{int(100 * load)}-{arm}",
                        seed=seed,
                        arm=arm,
                        load=load,
                        rate=rate,
                        stream=stream,
                        arrival_ns=arr,
                        drain_s=40,
                        estimate_s=arr[-1] / 1e9 + 8,
                    )
                )
        from hashlib import sha256

        design = sha256(json.dumps(blocks, sort_keys=True).encode()).hexdigest()
        target = a.out / f"seed-{seed}.json.gz"
        with (
            target.open("wb") as dest,
            gzip.GzipFile(filename="", fileobj=dest, mode="wb", mtime=0) as gz,
        ):
            gz.write(
                json.dumps(
                    dict(packet, blocks=blocks, design=design),
                    separators=(",", ":"),
                    allow_nan=False,
                ).encode()
            )
        manifests[str(seed)] = {"design": design, "packet_sha256": digest(target)}
    (a.out / "seeds.json").write_text(json.dumps(manifests, indent=2) + "\n")
    print(
        f"Ready: {len(manifests)} seeds, 300 requests per arm per load, 50% and 75%; packets in {a.out}"
    )


if __name__ == "__main__":
    main()
