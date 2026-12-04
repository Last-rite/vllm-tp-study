"""Materialize the identical closed snapshot on both cards with reversed run order."""
import ctypes
import gzip
import importlib.metadata as md
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import torch
from kv_cumulative_prefix import forward
from kv_executor import load_hf
from kv_matched_prefix_service import qualify, measure
from kv_stock_decode_repeat import math_decode


@torch.inference_mode()
def run_card(card, packet):
    assert torch.cuda.device_count() == 1
    model, _ = load_hf("model", "cuda", "bfloat16")
    cfg = model.config
    assert cfg.architectures == ["Qwen3ForCausalLM"] and cfg.max_position_embeddings == 40960
    rows = []
    for j, entry in enumerate(packet["cases"]):
        for phase in (0, 1):
            w = card ^ phase ^ (j % 2)
            worker = dict(prefix=entry["prefixes"][w], origin=entry["origin"])
            chk, prefix, base, teacher = qualify(model, entry, worker, decode=math_decode)
            row = dict(issue=entry["id"], worker=w, prefix=worker["prefix"], control=chk, teacher=teacher)
            if chk["passed"] and w == entry["rank"]:
                row["measurement"] = measure(model, entry, w ^ card, worker, prefix, base, teacher,
                                             packet["tau"], decode=math_decode)
            elif chk["passed"]:
                times = []
                tail = entry["tokens"][worker["prefix"]:]
                for rep in range(7):
                    torch.cuda.synchronize()
                    start = time.perf_counter_ns()
                    output = forward(model, tail, prefix)
                    torch.cuda.synchronize()
                    elapsed = (time.perf_counter_ns()-start)/1e6
                    assert output[1].get_seq_length() == len(entry["tokens"])
                    del output
                    if rep:
                        times.append(dict(ms=dict(prefix=elapsed)))
                row["measurement"] = dict(rounds=times)
            rows.append(row)
            print(card, entry["id"], w, chk["passed"], flush=True)
            del base, prefix, teacher
    Path(f"card-{card}.json").write_text(json.dumps(rows, allow_nan=False))


def inventory():
    driver = ctypes.CDLL("libcuda.so.1")
    version = ctypes.c_int()
    assert driver.cuInit(0) == 0 and driver.cuDriverGetVersion(ctypes.byref(version)) == 0
    packages = {}
    for name in ("torch","transformers","sglang","ai-dynamo-runtime","nebula"):
        try:
            packages[name] = md.version(name)
        except md.PackageNotFoundError:
            packages[name] = None
    return dict(cuda_driver_api=version.value, torch_cuda=torch.version.cuda, packages=packages,
                executables={n:shutil.which(n) for n in ("nsys","ncu","apptainer","singularity")})


if __name__ == "__main__":
    with gzip.open("inputs.json.gz","rt") as f:
        pkt = json.load(f)
    if len(sys.argv) == 2:
        run_card(int(sys.argv[1]),pkt)
    else:
        assert torch.cuda.device_count() == 2
        devs = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
        uuids = [str(torch.cuda.get_device_properties(i).uuid) for i in (0,1)]
        assert len(set(uuids)) == len(set(devs)) == 2
        data = dict(design=pkt["design"], job=os.environ["SLURM_JOB_ID"], uuids=uuids,
                    gpus=[torch.cuda.get_device_name(i) for i in (0,1)], environment=inventory())
        processes = []
        try:
            for i,d in enumerate(devs):
                processes.append(subprocess.Popen([sys.executable,__file__,str(i)],
                                 env=dict(os.environ,CUDA_VISIBLE_DEVICES=d)))
            for p in processes:
                if p.wait():
                    raise RuntimeError("replica failed")
        finally:
            for p in processes:
                if p.poll() is None:
                    p.terminate()
                    p.wait()
        data["cards"] = [json.loads(Path(f"card-{i}.json").read_text()) for i in (0,1)]
        Path("pilot.json").write_text(json.dumps(data,allow_nan=False))
