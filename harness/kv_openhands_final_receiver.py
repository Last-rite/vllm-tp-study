"""Two-card paired service and issue-matched tool decoding in one allocation."""

import gzip
import json
import multiprocessing as mp
import os
from pathlib import Path


def worker(card, device, barrier):
    os.environ["CUDA_VISIBLE_DEVICES"] = device
    from kv_scale_receiver import focal, load_hf, save
    import torch

    assert torch.cuda.device_count() == 1 and "H100" in torch.cuda.get_device_name(0)
    with gzip.open("packet.json.gz", "rt") as f:
        packet = json.load(f)
    cases = packet["cases"]
    assert len(cases) == 53 and sum(e["primary"] for e in cases) == 29
    with torch.inference_mode():
        model, tok = load_hf("model", "cuda", "bfloat16")
        head = dict(
            card=card,
            uuid=str(torch.cuda.get_device_properties(0).uuid),
            job=os.environ["SLURM_JOB_ID"],
            design=packet["design"],
            device=torch.cuda.get_device_name(0),
        )
        for mode in ("service", "quality"):
            barrier.wait(timeout=300)
            result = dict(**head, mode=mode, rows=[])
            for i, e in enumerate(cases):
                if mode == "quality" and (not e["primary"] or i % 2 != card):
                    continue
                result["rows"].append(
                    focal(model, tok, e, packet["tau"], mode, card, i)
                )
                save(Path(f"{mode}-{card}.json"), result)
            print(mode, card, len(result["rows"]), flush=True)


def main():
    devices = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    assert len(devices) == len(set(devices)) == 2
    ctx = mp.get_context("spawn")
    barrier = ctx.Barrier(2)
    children = [
        ctx.Process(target=worker, args=(i, dev, barrier))
        for i, dev in enumerate(devices)
    ]
    try:
        for child in children:
            child.start()
        from multiprocessing.connection import wait

        pending = {p.sentinel: p for p in children}
        while pending:
            for fd in wait(pending):
                p = pending.pop(fd)
                p.join()
                if p.exitcode:
                    raise RuntimeError(f"receiver {p.pid} exited with {p.exitcode}")
    finally:
        for p in children:
            if p.is_alive():
                p.terminate()
            if p.pid:
                p.join()


if __name__ == "__main__":
    main()
