"""On a workstation, obtain the pinned Dynamo extension and optionally the pinned Qwen weights."""

import argparse
import hashlib
from pathlib import Path
import shutil
import subprocess
import zipfile

WHEEL = "ai_dynamo_runtime-1.6.0-cp310-abi3-manylinux_2_28_x86_64.whl"
SHA = "c70a3f0ed1a756fc199c44c1558314dd44cdab82233849d0b1e53f4f41267f0b"
MODEL = "b968826d9c46dd6066d109eabc6255188de91218"
REPO = Path(__file__).resolve().parents[2]


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--wheel", type=Path, help="optional existing wheel")
    p.add_argument(
        "--model",
        action="store_true",
        help="also download and verify all model files on this workstation",
    )
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    wheel = a.wheel or a.out / WHEEL
    if not a.wheel and not wheel.is_file():
        # PyPI's immutable file URL supports byte ranges. Preserve a partial download
        # across interrupted transfers and only publish a fully verified wheel.
        url = (
            "https://files.pythonhosted.org/packages/27/3d/a037456129fc9bb99f2857839502feb8345c2462b9ed0b5fb5b8dd249199/"
            + WHEEL
        )
        partial = wheel.with_suffix(".part")
        for attempt in range(5):
            result = subprocess.run(
                [
                    "curl",
                    "--fail",
                    "--silent",
                    "--show-error",
                    "--location",
                    "--connect-timeout",
                    "20",
                    "--speed-limit",
                    "1024",
                    "--speed-time",
                    "45",
                    "--continue-at",
                    "-",
                    "--output",
                    str(partial),
                    url,
                ]
            )
            if result.returncode == 0:
                break
            if attempt == 4:
                result.check_returncode()
        if digest(partial) != SHA:
            raise ValueError(
                f"Invalid wheel contents in {partial}. Use a new output directory or --wheel."
            )
        partial.replace(wheel)
    if digest(wheel) != SHA:
        raise ValueError("Dynamo runtime wheel checksum mismatch")
    ext = a.out / "runtime/dynamo/_core.abi3.so"
    ext.parent.mkdir(parents=True, exist_ok=True)
    with (
        zipfile.ZipFile(wheel) as z,
        z.open("dynamo/_core.abi3.so") as src,
        ext.open("wb") as dst,
    ):
        shutil.copyfileobj(src, dst)
    receipt = (
        (REPO / "results/kv/openhands_final/inputs.sha256").read_text().splitlines()
    )
    lines = [l for l in receipt if l.split()[1].startswith("model/")]
    (a.out / "model.sha256").write_text("\n".join(lines) + "\n")
    if a.model:
        from huggingface_hub import hf_hub_download

        for line in lines:
            sha, name = line.split()
            hf_hub_download(
                "Qwen/Qwen3-8B",
                Path(name).name,
                revision=MODEL,
                local_dir=a.out / "model",
            )
            if digest(a.out / name) != sha:
                raise ValueError(f"Model hash mismatch for {name}")
    print(
        "Dynamo verified. Add",
        ext.parents[1].resolve(),
        "to PYTHONPATH. Model receipt contains",
        len(lines),
        "files.",
    )


if __name__ == "__main__":
    main()
