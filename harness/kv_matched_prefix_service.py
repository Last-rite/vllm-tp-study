"""Time resident-prefix prefill with and without verified interior reuse at the same split."""

from contextlib import nullcontext
import gzip
import json
import os
from pathlib import Path
import time

import torch

import kv_executor as reference
from kv_cumulative_prefix import difference, donor_state, fork_cache, forward
from kv_full_prefix_precision import (
    cache_comparison,
    packed_attention,
    prediction_path,
    unpacked_rows,
)
from kv_packed_prefill import packed_prefill


def qualify(model, entry, worker, decode=prediction_path):
    tokens = entry["tokens"]
    p = worker["prefix"]
    if p:
        _, prefix = forward(model, tokens[:p])
    else:
        from transformers import DynamicCache

        prefix = DynamicCache(config=model.config)
    ordinary, oc = forward(model, tokens[p:], prefix)
    matched = list(range(entry["start"], entry["start"] + entry["length"]))
    fresh, fc = unpacked_rows(model, tokens, matched, prefix)
    assert (
        len(tokens) == oc.get_seq_length() == fc.get_seq_length()
        and prefix.get_seq_length() == p
    )
    cache_max = {k: max(v) for k, v in cache_comparison(oc, fc, p).items()}
    base, teacher = decode(model, ordinary, oc, None)
    alt, _ = decode(model, fresh, fc, teacher)
    err = [float((a - b).abs().max()) for a, b in zip(base, alt, strict=True)]
    return (
        dict(
            cache_max=cache_max,
            logit_max=err,
            passed=all(v == 0 for v in [*err, *cache_max.values()]),
        ),
        prefix,
        base,
        teacher,
    )


def measure(
    model, entry, w, worker, prefix, base, teacher, tau, decode=prediction_path
):
    tokens = entry["tokens"]
    p = worker["prefix"]
    length = entry["length"]
    op = worker["origin"]
    assert (
        op["tokens"][op["start"] : op["start"] + length]
        == tokens[entry["start"] : entry["start"] + length]
    )
    kv, probe = donor_state(model, op, length)
    case = dict(
        tokens=tokens,
        matched=list(range(entry["start"], entry["start"] + length)),
        anchors=list(range(len(tokens) - 32, len(tokens))),
    )

    def verified():
        delta = entry["start"] - op["start"]
        shift = torch.full((length,), delta, device=model.device, dtype=torch.long)
        rotated = {
            i: (reference.rerotate(model, k, shift), v) for i, (k, v) in kv.items()
        }
        logits, cache, _, _, scores = packed_prefill(
            model, case, (rotated, probe), tau, prefix_cache=fork_cache(prefix)
        )
        return logits, cache, scores

    with packed_attention(model):
        logits, cache, scores = verified()
    n = int((scores <= tau).sum())
    actual, _ = decode(model, logits, cache, teacher)
    quality = [difference(a, b) for a, b in zip(base, actual, strict=True)]
    del cache, logits, scores
    rounds = []
    for k in range(-1, 6):
        kinds = ["prefix", "verified"] if (k + w) % 2 == 0 else ["verified", "prefix"]
        times = {}
        for mode in kinds:
            context = packed_attention(model) if mode == "verified" else nullcontext()
            with context:
                torch.cuda.synchronize()
                before = time.perf_counter_ns()
                result = (
                    verified()
                    if mode == "verified"
                    else forward(model, tokens[p:], prefix)
                )
                torch.cuda.synchronize()
                times[mode] = (time.perf_counter_ns() - before) / 1e6
                assert (
                    result[1].get_seq_length() == len(tokens)
                    and prefix.get_seq_length() == p
                )
                del result
        if k >= 0:
            rounds.append(dict(order=kinds, ms=times))
    return dict(accepted=n, quality=quality, rounds=rounds)


@torch.inference_mode()
def run_panel(model, packet, decode=prediction_path, diagnostic=None):
    device = torch.cuda.get_device_name()
    rows = [
        dict(id=c["id"], phase=c["phase"], workers=[], status="unvisited")
        for c in packet["cases"]
    ]
    observed = dict(
        job=os.environ["SLURM_JOB_ID"],
        design=packet["design"],
        device=device,
        rows=rows,
    )

    def checkpoint():
        tmp = Path("service.part")
        tmp.write_text(json.dumps(observed, allow_nan=False))
        tmp.replace("service.json")

    if diagnostic is not None:
        observed["decode_diagnostic"] = diagnostic
        if not diagnostic["passed"]:
            checkpoint()
            return
    for row, entry in zip(rows, packet["cases"], strict=True):
        for w, worker in enumerate(entry["workers"]):
            chk, prefix, base, teacher = qualify(model, entry, worker, decode)
            x = dict(worker=w, prefix=worker["prefix"], control=chk)
            row["workers"].append(x)
            if not chk["passed"]:
                row["status"] = "control_failed"
                checkpoint()
                print(entry["phase"], entry["id"][:12], w, "stopped", chk, flush=True)
                return
            if entry["phase"] == "holdout":
                x["measurement"] = measure(
                    model,
                    entry,
                    w,
                    worker,
                    prefix,
                    base,
                    teacher,
                    packet["tau"],
                    decode,
                )
            del prefix, base
        row["status"] = "complete"
        checkpoint()
        print(entry["phase"], entry["id"][:12], row["status"], flush=True)


@torch.inference_mode()
def main():
    with gzip.open("probe.json.gz", "rt") as stream:
        packet = json.load(stream)
    device = torch.cuda.get_device_name()
    assert "H100" in device
    model, _ = reference.load_hf("model", "cuda", "bfloat16")
    run_panel(model, packet)


if __name__ == "__main__":
    main()
