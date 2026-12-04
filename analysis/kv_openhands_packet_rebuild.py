"""Rebuild check: regenerate the sealed OpenHands final packet on the workstation and match the
hash in results/kv/openhands_final/inputs.sha256 (commit b7c463a), before reusing its receiver.

Ian delegated the method (2026-12-04), so the sequence is the one committed in the repository:
  1. kv_openhands_inputs --full     public SWE-Gym shards -> ../kv-openhands-work/issues/*.npz
  2. kv_scale_frame                 -> ../kv-four-arm-work/scale/clock.json.gz, checked against the
                                       digest recorded in results/kv/four_arm_scale/snapshots.json
  3. kv_openhands_fresh_cpu render  -> ../kv-four-arm-work/openhands-fresh-cpu/views/*.npz
  4. kv_openhands_fresh_cpu clock   -> clock.json.gz (asserts against the step-2 snapshot)
  5. kv_openhands_final             -> packet.json.gz; keep() asserts panel.json is unchanged
The replay takes every native draw from the committed donor-decisions.json.gz, so the Dynamo
SelectionService is never called; it is still imported. Runtime: the official
ai_dynamo_runtime-1.6.0-cp310-abi3-manylinux_2_28_x86_64.whl (sha256 c70a3f0e..., the pin in
kv_four_arm_pilot.py) unpacked to ../kv-four-arm-work/runtime, which run() puts on PYTHONPATH.

  python3 -m analysis.kv_openhands_packet_rebuild preflight   # lists what is missing, no writes
  python3 -m analysis.kv_openhands_packet_rebuild run         # CPU only; hours on the full release
"""
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

from analysis.kv_cache_residency import digest

MANIFEST = Path("results/kv/openhands_final/inputs.sha256")
EXPECTED = "1c45b576b8d2aa2000cdc4806af254988aaa93cfaa597bfd871d8ab3682f5a32"
PACKET = Path("../kv-four-arm-work/openhands-final/packet.json.gz")
TOKENIZER_SHA = "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"
SHARDS = Path("../kv-openhands-work")
RUNTIME = Path("../kv-four-arm-work/runtime")
SCALE_CLOCK = Path("../kv-four-arm-work/scale/clock.json.gz")
WHEEL_CORE = "dynamo/_core.abi3.so"
STEPS = [
    ["analysis.kv_openhands_inputs", "--full"],
    ["analysis.kv_scale_frame"],
    ["analysis.kv_openhands_fresh_cpu", "render"],
    ["analysis.kv_openhands_fresh_cpu", "clock"],
    ["analysis.kv_openhands_final"],
]


def needs():
    """(label, ok, how to supply it) for every input that is not committed."""
    # Paths copied from kv_chronological_history, kv_openhands_inputs and kv_scale_frame, which
    # cannot be imported before the packages below are present.
    TOKENIZER = Path("../kv-e1-inputs/tokenizer.json")
    HASHES = ("29d038b0c34eb0e50a19730f3cf3daa5a156c2d7e9c871c01b568acbab6aae07",
              "64a5d435b777a47e2544de1cc3bf61e5452bab1237fc43e70220e13f2f901516",
              "1e388384f0dbf65421b53ef37d4f92c10e1e458f597bf61326fa047b8e21b597")
    shards = sorted(SHARDS.glob("*.parquet"))
    missing = [m for m in ("numpy", "pyarrow", "zmq", "tokenizers", "sklearn")
               if importlib.util.find_spec(m) is None]
    return [
        ("manifest names the expected packet", f"{EXPECTED}  packet.json.gz" in MANIFEST.read_text(), "repo"),
        ("python packages " + (", ".join(missing) or "numpy pyarrow zmq tokenizers"), not missing,
         "pip install into this environment (versions unpinned in the repo; Ian's .pilot-env)"),
        (f"Dynamo 1.6.0 runtime in {RUNTIME}", (RUNTIME / WHEEL_CORE).is_file() and core_matches_wheel(),
         "pip download --no-deps ai-dynamo-runtime==1.6.0 (cp310 abi3 manylinux_2_28) and unzip"),
        (f"tokenizer {TOKENIZER}", TOKENIZER.is_file() and digest(TOKENIZER) == TOKENIZER_SHA,
         "copy ~/cross-domain-tokenizer/tokenizer.json (same b968826 hash)"),
        (f"three SWE-Gym shards in {SHARDS}", tuple(map(digest, shards)) == HASHES,
         "link ~/cross-domain-inputs/openhands/data/*.parquet"),
        ("committed donor decisions", Path("results/kv/openhands_fresh_cpu/donor-decisions.json.gz").is_file(), "repo"),
    ]


def core_matches_wheel():
    import zipfile
    from hashlib import sha256
    # Same pin as analysis/kv_four_arm_pilot.py (not imported: it loads dynamo at import time).
    WHEEL = Path("../kv-four-arm-work/ai_dynamo_runtime-1.6.0-cp310-abi3-manylinux_2_28_x86_64.whl")
    WHEEL_SHA = "c70a3f0ed1a756fc199c44c1558314dd44cdab82233849d0b1e53f4f41267f0b"
    if not WHEEL.is_file() or digest(WHEEL) != WHEEL_SHA:
        return False
    with zipfile.ZipFile(WHEEL) as z:
        return digest(RUNTIME / WHEEL_CORE) == sha256(z.read(WHEEL_CORE)).hexdigest()


def preflight():
    rows = needs()
    for label, ok, how in rows:
        print(("PASS " if ok else "MISSING ") + label + ("" if ok else f"  <- {how}"))
    return all(ok for _, ok, _ in rows)


def run():
    assert preflight(), "inputs missing; nothing was run"
    assert not PACKET.exists(), f"{PACKET} exists; move it away so the check rebuilds from scratch"
    env = dict(os.environ, PYTHONPATH=f"{RUNTIME}:.", CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
               OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    for step in STEPS:
        print("==>", *step, flush=True)
        subprocess.run([sys.executable, "-m", *step], check=True, env=env)
        if step == ["analysis.kv_scale_frame"]:
            want = json.loads(Path("results/kv/four_arm_scale/snapshots.json").read_text())["clock"]
            assert digest(SCALE_CLOCK) == want, "scale-frame clock differs from the committed digest"
            print("scale-frame clock matches snapshots.json", flush=True)
    got = digest(PACKET)
    print(f"{got}  packet.json.gz", "MATCH" if got == EXPECTED else f"MISMATCH (expected {EXPECTED})")
    sys.exit(got != EXPECTED)


if __name__ == "__main__":
    {"preflight": lambda: sys.exit(not preflight()), "run": run}[sys.argv[1]]()
