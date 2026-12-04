"""Numerical isolation of stock split-prefill and the packed all-fresh path."""

from contextlib import contextmanager
import gc
import gzip
import json
import os
from pathlib import Path

import torch
import transformers
from transformers.models.qwen3 import modeling_qwen3 as qwen

import kv_executor as reference
from kv_anchor_attention import anchor_attention
from kv_cumulative_prefix import difference, fork_cache, forward
from kv_packed_prefill import packed_prefill, prepare_reference


@contextmanager
def packed_attention(model):
    attention = qwen.Qwen3Attention
    assert not getattr(attention, "_kvexec_patched", False)
    stock = attention.forward
    try:
        prepare_reference()
        with anchor_attention(model):
            yield
    finally:
        attention.forward = stock
        if "_kvexec_patched" in vars(attention):
            del attention._kvexec_patched


def prefill(model, call):
    residuals = []

    def capture(_module, _inputs, output):
        if isinstance(output, tuple):
            output = output[0]
        residuals.append(output[0, -1].detach().float().clone())

    handles = [layer.register_forward_hook(capture) for layer in model.model.layers]
    try:
        logits, cache = call()
    finally:
        for h in handles:
            h.remove()
    assert len(residuals) == len(handles)
    return logits, cache, torch.stack(residuals).cpu()


def unpacked_rows(model, tokens, positions, prefix):
    with packed_attention(model):
        logits, cache, kept, _, scores = packed_prefill(
            model,
            dict(
                tokens=tokens,
                matched=positions,
                anchors=list(range(len(tokens) - 32, len(tokens))),
            ),
            ({}, None),
            0.0,
            forced=range(len(tokens)),
            prefix_cache=fork_cache(prefix),
        )
    assert scores is None and torch.equal(
        kept, torch.arange(prefix.get_seq_length(), len(tokens), device=model.device)
    )
    return logits, cache


def prediction_path(model, logits, cache, teacher):
    values = [logits.cpu()]
    generated = []
    for t in range(3):
        token = int(logits.argmax()) if teacher is None else teacher[t]
        generated.append(token)
        logits, cache = forward(model, [token], cache)
        values.append(logits.cpu())
    return values, generated


def compare(predictions, residuals, a, b):
    delta = residuals[a] - residuals[b]
    return dict(
        logits=[
            difference(x, y)
            for x, y in zip(predictions[a], predictions[b], strict=True)
        ],
        last_token_residual_max_by_block=delta.abs().amax(-1).tolist(),
        last_token_residual_rms_by_block=delta.square().mean(-1).sqrt().tolist(),
    )


def cache_comparison(base, other, p):
    fields = {}
    for field in ("keys", "values"):
        for name, span in (("prefix", slice(None, p)), ("suffix", slice(p, None))):
            if name == "prefix" and p == 0:
                fields[name + "_" + field] = [0.0] * len(base.layers)
                continue
            maxima = []
            for left, right in zip(base.layers, other.layers, strict=True):
                x, y = getattr(left, field), getattr(right, field)
                assert x.shape == y.shape
                maxima.append(
                    (x[:, :, span, :].float() - y[:, :, span, :].float()).abs().max()
                )
            fields[name + "_" + field] = torch.stack(maxima).tolist()
    return fields


@torch.inference_mode()
def diagnose(model, entry, teacher=None):
    assert not getattr(qwen.Qwen3Attention, "_kvexec_patched", False)
    stock = qwen.Qwen3Attention.forward
    tokens, p = entry["tokens"], entry["prefix"]
    positions = list(range(entry["start"], entry["start"] + entry["length"]))
    assert 0 < p <= positions[0] and positions[-1] < len(tokens) - 32
    _, prefix = forward(model, tokens[:p])
    residuals, predictions = {}, {}

    def record(name, op):
        nonlocal teacher
        logits, cache, residuals[name] = prefill(model, op)
        assert cache.get_seq_length() == len(tokens) and prefix.get_seq_length() == p
        assert qwen.Qwen3Attention.forward is stock
        predictions[name], teacher = prediction_path(model, logits, cache, teacher)
        return cache

    record("dense", lambda: forward(model, tokens))
    record("repeat", lambda: forward(model, tokens))
    ordinary = record("prefix", lambda: forward(model, tokens[p:], prefix))
    packed = record("packed", lambda: unpacked_rows(model, tokens, positions, prefix))
    assert (
        prefix.get_seq_length() == p
        and ordinary.get_seq_length() == packed.get_seq_length() == len(tokens)
    )
    pairs = {
        a + "_vs_" + b: compare(predictions, residuals, a, b)
        for a, b in (
            ("dense", "repeat"),
            ("dense", "prefix"),
            ("prefix", "packed"),
            ("dense", "packed"),
        )
    }
    tops = {}
    for name, ys in predictions.items():
        tops[name] = []
        for y in ys:
            top, ids = y.topk(2)
            tops[name].append(
                dict(
                    ids=ids.tolist(),
                    top_logits=top.tolist(),
                    margin=float(top[0] - top[1]),
                    argmax=int(y.argmax()),
                )
            )
    return dict(
        teacher=teacher,
        tops=tops,
        pairs=pairs,
        cache_max_by_block=cache_comparison(ordinary, packed, p),
    ), predictions["dense"]


@torch.inference_mode()
def main():
    with gzip.open("probe.json.gz", "rt") as f:
        packet = json.load(f)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.cuda.get_device_name()
    assert "H100" in device
    result = dict(
        job=os.environ["SLURM_JOB_ID"],
        device=device,
        design=packet["design"],
        torch=str(torch.__version__),
        transformers=transformers.__version__,
        cuda=torch.version.cuda,
        allow_tf32=torch.backends.cuda.matmul.allow_tf32,
        rows=[],
    )
    row = dict(id=packet["case"]["id"], precision={})
    result["rows"].append(row)
    dense, teacher = {}, None
    for dtype in ("bfloat16", "float32"):
        torch.cuda.reset_peak_memory_stats()
        model, _ = reference.load_hf("model", "cuda", dtype)
        assert next(model.parameters()).dtype == getattr(torch, dtype)
        out, dense[dtype] = diagnose(model, packet["case"], teacher)
        teacher = out["teacher"]
        out["peak_gib"] = torch.cuda.max_memory_allocated() / (1024**3)
        row["precision"][dtype] = out
        print(
            dtype,
            {
                k: max(z["max_abs"] for z in v["logits"])
                for k, v in out["pairs"].items()
            },
            flush=True,
        )
        del model
        gc.collect()
        torch.cuda.empty_cache()
        if len(dense) == 2:
            row["dense_fp32_vs_bf16"] = [
                difference(x, y)
                for x, y in zip(dense["float32"], dense["bfloat16"], strict=True)
            ]
        tmp = Path("precision.part")
        tmp.write_text(json.dumps(result, allow_nan=False))
        tmp.replace("precision.json")


if __name__ == "__main__":
    main()
