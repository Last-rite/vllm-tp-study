"""Measure pre-dispatch history, paired prefill, and bounded tool outputs in separate jobs."""

import gzip
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import torch
from transformers import DynamicCache
from torch.nn.attention import sdpa_kernel, SDPBackend
from kv_executor import load_hf, rerotate
from kv_cumulative_prefix import forward, fork_cache, donor_state
from kv_full_prefix_precision import packed_attention
from kv_matched_prefix_service import qualify
from kv_packed_prefill import packed_prefill
from kv_stock_decode_repeat import math_decode
from kv_four_arm_quality import tool_action, identity


def save(path, result):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, allow_nan=False))
    tmp.replace(path)


def cached_prefix(model, ids, p):
    if p == 0:
        return DynamicCache(config=model.config)
    return forward(model, ids[:p])[1]


def verified(model, entry, origin, donor, prefix, tau):
    n, lo = entry["length"], entry["start"]
    kv, probe = donor
    case = dict(
        tokens=entry["tokens"],
        matched=list(range(lo, lo + n)),
        anchors=list(range(len(entry["tokens"]) - 32, len(entry["tokens"]))),
    )
    delta = torch.full(
        (n,), lo - origin["start"], device=model.device, dtype=torch.long
    )
    rr = {i: (rerotate(model, k, delta), v) for i, (k, v) in kv.items()}
    with packed_attention(model):
        lg, cache, _, _, scores = packed_prefill(
            model, case, (rr, probe), tau, prefix_cache=fork_cache(prefix)
        )
    return lg, cache, scores


def historical(model, e, tau):
    if not e["prefix"]:
        return dict(id=e["id"], reason="no positive prior prefix", passed=False)
    check, prefix, _, _ = qualify(model, e, e, decode=math_decode)
    row = dict(id=e["id"], passed=check["passed"], control=check)
    if row["passed"]:
        d = donor_state(model, e["origin"], e["length"])
        _, cache, scores = verified(model, e, e["origin"], d, prefix, tau)
        assert len(scores) == e["length"] and cache.get_seq_length() == len(e["tokens"])
        row["failed"] = int((scores > tau).sum())
    return row


def generate(model, tok, logits, cache):
    emitted = []
    action = None
    reason = "cap"
    eos = {tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")}
    with sdpa_kernel(SDPBackend.MATH):
        for j in range(256):
            token = int(logits.argmax())
            emitted.append(token)
            if token in eos:
                reason = "eos"
                break
            action = tool_action(
                tok.decode(
                    emitted,
                    skip_special_tokens=False,
                    clean_up_tokenization_spaces=False,
                )
            )
            if action is not None:
                reason = "action"
                break
            if j < 255:
                logits, cache = forward(model, [token], cache)
    return dict(
        ids=emitted,
        stop=reason,
        action=action,
        action_hash=identity(action) if action else None,
    )


def focal(model, tok, e, tau, mode, card, idx):
    target = e["tokens"]
    chosen = set(e["actions"].values())
    if mode == "quality":
        chosen.add(2 * e["native"])
    options = sorted(chosen)
    prefixes = {}
    donors = {}
    controls = {}
    for w in sorted({a // 2 for a in options}):
        worker = e["workers"][w]
        p = worker["prefix"]
        if mode == "service" and 2 * w + 1 in chosen and p > 0:
            chk, prefix, _, _ = qualify(model, e, worker, decode=math_decode)
            controls[w] = chk
            prefixes[w] = prefix
        else:
            prefixes[w] = cached_prefix(model, target, p)
            if mode == "service" and 2 * w + 1 in chosen:
                controls[w] = dict(passed=False, reason="unqualified zero split")
        if 2 * w + 1 in chosen:
            assert worker["origin"] is not None and p <= e["start"]
            assert (
                worker["origin"]["tokens"][worker["origin"]["start"] :]
                == target[e["start"] : e["start"] + 2048]
            )
            donors[w] = donor_state(model, worker["origin"], e["length"])

    def execute(a):
        w = a // 2
        worker = e["workers"][w]
        if a % 2:
            return verified(model, e, worker["origin"], donors[w], prefixes[w], tau)
        return (*forward(model, target[worker["prefix"] :], prefixes[w]), None)

    if mode == "quality":
        outputs = {}
        for a in options:
            lg, cache, _ = execute(a)
            outputs[a] = generate(model, tok, lg, cache)
            del lg, cache
        return dict(id=e["id"], outputs=outputs)
    times = {a: [] for a in options}
    accepted = {}
    for rep in range(-1, 4):
        order = options if (rep + card + idx) % 2 == 0 else options[::-1]
        for a in order:
            torch.cuda.synchronize()
            t = time.perf_counter_ns()
            lg, cache, scores = execute(a)
            torch.cuda.synchronize()
            elapsed = (time.perf_counter_ns() - t) / 1e6
            assert cache.get_seq_length() == len(target)
            if scores is not None and rep == -1:
                accepted[a] = int((scores <= tau).sum())
            if rep >= 0:
                times[a].append(elapsed)
            del lg, cache, scores
    return dict(id=e["id"], ms=times, controls=controls, accepted=accepted)


@torch.inference_mode()
def card_work(mode, card, parallel):
    assert torch.cuda.device_count() == 1 and "H100" in torch.cuda.get_device_name()
    model, tok = load_hf("model", "cuda", "bfloat16")
    with gzip.open("packet.json.gz", "rt") as f:
        packet = json.load(f)
    cases = list(enumerate(packet["cases"]))
    if mode == "quality":
        cases = [(i, e) for i, e in cases if i % parallel == card]
    path = Path(f"card-{card}.json")
    result = dict(
        card=card,
        uuid=str(torch.cuda.get_device_properties(0).uuid),
        rows=[],
        job=os.environ["SLURM_JOB_ID"],
        design=packet["design"],
        device=torch.cuda.get_device_name(),
    )
    for i, e in cases:
        r = (
            historical(model, e, packet["tau"])
            if mode == "prior"
            else focal(model, tok, e, packet["tau"], mode, card, i)
        )
        result["rows"].append(r)
        save(path, result)
        print(mode, card, i, e["id"][:28], flush=True)


def main():
    mode = sys.argv[1]
    if len(sys.argv) > 2:
        card_work(mode, int(sys.argv[2]), int(sys.argv[3]))
        return
    ids = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    assert len(ids) == torch.cuda.device_count() == (1 if mode == "prior" else 2)
    procs = []
    try:
        for i, d in enumerate(ids):
            procs.append(
                subprocess.Popen(
                    [sys.executable, __file__, mode, str(i), str(len(ids))],
                    env=dict(os.environ, CUDA_VISIBLE_DEVICES=d),
                )
            )
        for p in procs:
            if p.wait():
                raise RuntimeError("card receiver failed")
    finally:
        for p in procs:
            if p.poll() is None:
                p.terminate()
                p.wait()
    cards = [json.loads(Path(f"card-{i}.json").read_text()) for i in range(len(ids))]
    assert len({c["uuid"] for c in cards}) == len(ids)
    save(Path("result.json"), dict(mode=mode, cards=cards))


if __name__ == "__main__":
    main()
