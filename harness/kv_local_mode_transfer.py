"""Qualify a resident prefix, then measure a prior signal or a fixed-worker mode pair."""

import gzip
import json
import os
from pathlib import Path

import torch

import kv_executor as ref
from kv_cumulative_prefix import donor_state, fork_cache
from kv_packed_prefill import packed_prefill
from kv_full_prefix_precision import packed_attention
from kv_matched_prefix_service import measure, qualify
from kv_stock_decode_repeat import math_decode


@torch.inference_mode()
def main():
    with gzip.open("probe.json.gz", "rt") as f:
        packet = json.load(f)
    model, _ = ref.load_hf("model", "cuda", "bfloat16")
    device = torch.cuda.get_device_name()
    assert "H100" in device
    result = dict(
        job=os.environ["SLURM_JOB_ID"], design=packet["design"], device=device, rows=[]
    )
    for entry in packet["cases"]:
        worker = entry["workers"][0]
        check, prefix, base, teacher = qualify(model, entry, worker, decode=math_decode)
        row = dict(id=entry["id"], role=entry["phase"], control=check)
        if check["passed"] and entry["phase"] == "prior":
            n = entry["length"]
            kv, probe = donor_state(model, worker["origin"], n)
            case = dict(
                tokens=entry["tokens"],
                matched=list(range(entry["start"], entry["start"] + n)),
                anchors=list(range(len(entry["tokens"]) - 32, len(entry["tokens"]))),
            )
            shift = entry["start"] - worker["origin"]["start"]
            delta = torch.full((n,), shift, device=model.device, dtype=torch.long)
            adjusted = {
                i: (ref.rerotate(model, k, delta), v) for i, (k, v) in kv.items()
            }
            with packed_attention(model):
                logits, cache, _, _, scores = packed_prefill(
                    model,
                    case,
                    (adjusted, probe),
                    packet["tau"],
                    prefix_cache=fork_cache(prefix),
                )
            assert len(scores) == n and cache.get_seq_length() == len(entry["tokens"])
            row["failed"] = int((scores > packet["tau"]).sum())
            del kv, probe, adjusted, logits, cache, scores
        elif check["passed"]:
            row["measurement"] = measure(
                model,
                entry,
                entry["rank"],
                worker,
                prefix,
                base,
                teacher,
                packet["tau"],
                decode=math_decode,
            )
        result["rows"].append(row)
        tmp = Path("local-mode.part")
        tmp.write_text(json.dumps(result, allow_nan=False))
        tmp.replace("local-mode.json")
        print(entry["phase"], entry["id"][:10], check["passed"], flush=True)
        del prefix, base, teacher


if __name__ == "__main__":
    main()
