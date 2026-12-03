"""Paired, resident-cache service measurements on cumulative tool-use requests."""

import copy
import gzip
import json
import os
from pathlib import Path
import time

import torch
from transformers import DynamicCache

import kv_executor as ref
from kv_anchor_attention import anchor_attention
from kv_packed_prefill import FIRST_UPPER, packed_prefill, prepare_reference


def fork_cache(prefix):
    """DynamicLayer.update concatenates into a new tensor. Share the immutable old KV."""
    cache = copy.copy(prefix)
    cache.layers = [copy.copy(layer) for layer in prefix.layers]
    return cache


def forward(model, ids, prefix=None):
    cache = DynamicCache(config=model.config) if prefix is None else fork_cache(prefix)
    saved = model.config._attn_implementation
    model.config._attn_implementation = "sdpa"
    try:
        h = model.model(
            input_ids=torch.tensor([ids], device=model.device),
            past_key_values=cache,
            use_cache=True,
        ).last_hidden_state
        return model.lm_head(h[:, -1:])[0, 0].float(), cache
    finally:
        model.config._attn_implementation = saved


def donor_state(model, view, n):
    start = view["start"]
    _, cache = forward(model, view["tokens"][: start + n])
    span = slice(start, start + n)
    kv = {}
    for i in range(FIRST_UPPER, len(model.model.layers)):
        k, v = ref.layer_kv(cache, i)
        kv[i] = k[0, :, span, :].clone(), v[0, :, span, :].clone()
    _, probe = ref.layer_kv(cache, FIRST_UPPER - 1)
    return kv, probe[0, :, span, :].float().clone()


def hybrid(model, case, donor, prefix, delta, tau, forced=None):
    kv, probe = donor
    shift = torch.full((probe.shape[1],), delta, device=model.device, dtype=torch.long)
    adjusted = {i: (ref.rerotate(model, k, shift), v) for i, (k, v) in kv.items()}
    with anchor_attention(model):
        logits, cache, _, _, scores = packed_prefill(
            model,
            case,
            (adjusted, probe),
            tau,
            forced=forced,
            prefix_cache=fork_cache(prefix),
        )
    return logits, cache, scores


def difference(a, b):
    lp, lq = a.double().log_softmax(-1), b.double().log_softmax(-1)
    return dict(
        same_top=int(a.argmax()) == int(b.argmax()),
        max_abs=float((a - b).abs().max()),
        kl=float((lp.exp() * (lp - lq)).sum()),
    )


def compare_continuations(model, outputs):
    streams = dict(outputs)
    quality = {name: [] for name in streams}
    for t in range(4):
        logits = streams["dense"][0]
        for name, (current, _) in streams.items():
            quality[name].append(difference(logits, current))
        if t < 3:
            token = int(logits.argmax())
            streams = {
                name: forward(model, [token], cache)
                for name, (_, cache) in streams.items()
            }
    return quality


def run_case(model, entry, tau):
    tokens = entry["target"]["tokens"]
    start = entry["target"]["start"]
    n = entry["length"]
    size = len(tokens)
    case = dict(
        tokens=tokens,
        matched=list(range(start, start + n)),
        anchors=list(range(size - 32, size)),
    )
    rows = []
    for w, worker in enumerate(entry["workers"]):
        p = worker["prefix"]
        origin = worker["origin"]
        assert (
            0 < p <= start
            and origin["tokens"][origin["start"] : origin["start"] + n]
            == tokens[start : start + n]
        )
        _, prefix = forward(model, tokens[:p])
        donor = donor_state(model, origin, n)
        delta = start - origin["start"]

        def execute(mode):
            if mode == "dense":
                return forward(model, tokens)
            if mode == "prefix":
                return forward(model, tokens[p:], prefix)
            out = hybrid(
                model,
                case,
                donor,
                prefix,
                delta,
                tau,
                range(size) if mode == "forced_fresh" else None,
            )
            return out[0], out[1]

        # Include an all-fresh control through packed prefill, even when adaptive reuse passes no rows.
        verified, cache, scores = hybrid(model, case, donor, prefix, delta, tau)
        quality = compare_continuations(
            model,
            dict(
                dense=execute("dense"),
                prefix=execute("prefix"),
                forced_fresh=execute("forced_fresh"),
                combined=(verified, cache),
            ),
        )
        del cache
        accepted = int((scores <= tau).sum())
        passed = all(
            q["same_top"] and q["max_abs"] <= 0.5
            for name in ("prefix", "forced_fresh")
            for q in quality[name]
        )
        row = dict(
            worker=w,
            prefix=p,
            accepted=accepted,
            quality=quality,
            control_passed=passed,
        )
        if not passed:
            rows.append(row)
            return rows
        arms = ["dense", "prefix", "combined"]
        times = {a: [] for a in arms}
        for k in range(-1, 6):
            order = arms if k < 3 else arms[::-1]
            for j in range(3):
                mode = order[(j + k + w) % 3]
                torch.cuda.synchronize()
                before = time.perf_counter_ns()
                out, cache = execute(mode)
                torch.cuda.synchronize()
                elapsed = (time.perf_counter_ns() - before) / 1e6
                assert cache.get_seq_length() == size and prefix.get_seq_length() == p
                if k >= 0:
                    times[mode].append(elapsed)
                del out, cache
        rows.append(dict(row, timing=times))
    return rows


@torch.inference_mode()
def main():
    with gzip.open("probe.json.gz", "rt") as f:
        packet = json.load(f)
    prepare_reference()
    model, _ = ref.load_hf("model", "cuda", "bfloat16")
    device = torch.cuda.get_device_name()
    assert "H100" in device
    result = dict(
        job=os.environ["SLURM_JOB_ID"], design=packet["design"], device=device, rows=[]
    )
    for entry in packet["cases"]:
        workers = run_case(model, entry, packet["tau"])
        result["rows"].append(dict(id=entry["id"], workers=workers))
        out = Path("prefix.json")
        tmp = out.with_suffix(".part")
        tmp.write_text(json.dumps(result, allow_nan=False))
        tmp.replace(out)
        print(
            entry["id"][:12],
            [(w["prefix"], w["accepted"], w["control_passed"]) for w in workers],
            flush=True,
        )
        if not all(w["control_passed"] for w in workers):
            raise RuntimeError(
                "Prefix/dense correctness control failed; diagnostic saved"
            )


if __name__ == "__main__":
    main()
