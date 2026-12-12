"""Create a new transfer bundle from verified local preparations. No network or Slurm calls."""

import argparse
import gzip
import hashlib
import json
import shutil
from pathlib import Path
from assets import digest, REPO

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("assets", "moderate", "openhands", "out"):
        parser.add_argument("--" + k, type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("--out must be a new directory")
    seed_lock = json.loads((HERE / "locks/moderate.json").read_text())
    seeds = json.loads((args.moderate / "seeds.json").read_text())
    for seed, item in seed_lock.items():
        path = args.moderate / f"seed-{seed}.json.gz"
        if (
            seeds[seed]["design"] != item["design"]
            or hashlib.sha256(gzip.decompress(path.read_bytes())).hexdigest()
            != item["payload_sha256"]
        ):
            raise ValueError(f"Wrong ContractNLI payload for {seed}")
    lock = json.loads((HERE / "locks/openhands.json").read_text())
    manifest = json.loads((args.openhands / "groups.json").read_text())
    if lock != manifest:
        raise ValueError("OpenHands groups differ from the sealed default panels")
    for item in manifest:
        if (
            hashlib.sha256(
                gzip.decompress((args.openhands / item["file"]).read_bytes())
            ).hexdigest()
            != item["sha256"]
        ):
            raise ValueError(f"OpenHands group {item['group']} checksum mismatch")
    receipt = (
        (REPO / "results/kv/openhands_final/inputs.sha256").read_text().splitlines()
    )
    hashes = {name: sha for sha, name in (l.split() for l in receipt)}
    out = args.out
    sources = {}
    for directory, source in (("mod", args.moderate), ("openhands", args.openhands)):
        for name, expected in hashes.items():
            if (
                name.startswith("kv_")
                and name.endswith(".py")
                and name != "kv_openhands_final_receiver.py"
            ):
                assert digest(source / name) == expected
                sources[directory + "/" + name] = source / name
    for name in ("openhands_live.py", "openhands_worker.py"):
        assert digest(args.openhands / name) == digest(HERE / name)
        sources["openhands/" + name] = HERE / name
    sources["mod/rebuttal_e3_live.py"] = REPO / "harness/rebuttal_e3_live.py"
    sources["openhands/groups.json"] = args.openhands / "groups.json"
    for item in manifest:
        sources["openhands/" + item["file"]] = args.openhands / item["file"]
    for seed in seed_lock:
        name = f"seed-{seed}.json.gz"
        sources["mod/" + name] = args.moderate / name
    sources["mod/seeds.json"] = args.moderate / "seeds.json"
    sources["run_gpu.sh"] = HERE / "run_gpu.sh"
    sources["model.sha256"] = args.assets / "model.sha256"
    assert sources["model.sha256"].read_text().splitlines() == [
        l for l in receipt if l.split()[1].startswith("model/")
    ]
    so = "runtime/dynamo/_core.abi3.so"
    sources[so] = args.assets / so
    assert (
        digest(sources[so])
        == (HERE / "locks/dynamo-core.sha256").read_text().split()[0]
    )
    out.mkdir(parents=True)
    for name, src in sources.items():
        dst = out / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
    lines = [f"{digest(out / name)}  {name}" for name in sorted(sources)]
    (out / "bundle.sha256").write_text("\n".join(lines) + "\n")
    print(
        f"Sealed {len(lines)} files in {out}. Bundle manifest SHA-256 {digest(out / 'bundle.sha256')}"
    )


if __name__ == "__main__":
    main()
