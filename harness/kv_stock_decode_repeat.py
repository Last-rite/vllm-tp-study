"""Re-run the same stock cache and constrain only the diagnostic continuation backend."""

import gzip
import json

import torch
from torch.nn.attention import sdpa_kernel, SDPBackend

import kv_executor as reference
from kv_cumulative_prefix import forward
from kv_full_prefix_precision import cache_comparison, prediction_path, unpacked_rows
from kv_matched_prefix_service import run_panel


def math_decode(model, logits, cache, teacher):
    with sdpa_kernel(SDPBackend.MATH):
        return prediction_path(model, logits, cache, teacher)


def deltas(ref, actual):
    return [float((a - b).abs().max()) for a, b in zip(ref, actual, strict=True)]


@torch.inference_mode()
def incident(model, entry):
    p = entry["workers"][0]["prefix"]
    n = entry["tokens"]
    _, prefix = forward(model, n[:p])
    stock, oc = forward(model, n[p:], prefix)
    packed, fc = unpacked_rows(
        model, n, list(range(entry["start"], entry["start"] + entry["length"])), prefix
    )
    cache_max = {k: max(xs) for k, xs in cache_comparison(oc, fc, p).items()}
    first, teacher = prediction_path(model, stock, oc, None)
    results = {}
    for name, decoder in (("default", prediction_path), ("math", math_decode)):
        ref = first if name == "default" else decoder(model, stock, oc, teacher)[0]
        rows = []
        for label, lg, cache in (
            ("stock_repeat_1", stock, oc),
            ("packed", packed, fc),
            ("stock_repeat_2", stock, oc),
        ):
            values, _ = decoder(model, lg, cache, teacher)
            rows.append(
                dict(
                    arm=label,
                    delta=deltas(ref, values),
                    same_top=[
                        int(a.argmax()) == int(b.argmax())
                        for a, b in zip(ref, values, strict=True)
                    ],
                )
            )
        results[name] = rows
    passed = all(v == 0 for v in cache_max.values()) and all(
        max(r["delta"]) == 0 for r in results["math"]
    )
    return dict(
        id=entry["id"],
        worker=0,
        teacher=teacher,
        cache_max=cache_max,
        decoders=results,
        passed=passed,
    )


@torch.inference_mode()
def main():
    with gzip.open("probe.json.gz", "rt") as f:
        packet = json.load(f)
    assert "H100" in torch.cuda.get_device_name()
    model, _ = reference.load_hf("model", "cuda", "bfloat16")
    control = incident(model, packet["cases"][0])
    print("decoder repeat", control, flush=True)
    run_panel(model, packet, math_decode, control)


if __name__ == "__main__":
    main()
