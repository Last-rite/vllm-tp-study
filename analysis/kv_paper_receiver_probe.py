"""Trace ordinary and verified prefix splits on the same sealed contract receiver input."""

import argparse
from collections import Counter
from functools import partial
import gzip
import json
from pathlib import Path
from statistics import median
import sys
import time
from unittest.mock import patch


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "receiver", type=Path, help="prepared contract-validation/service directory"
    )
    ap.add_argument(
        "--model", type=Path, help="local BF16 Qwen3-8B directory for the H100"
    )
    ap.add_argument(
        "--cpu-shape-check", action="store_true", help="use small random weights on CPU"
    )
    args = ap.parse_args()
    if args.cpu_shape_check == bool(args.model):
        ap.error("choose --model or --cpu-shape-check")
    sys.path.insert(0, str(args.receiver.resolve()))
    import torch
    import torch.nn.functional as F
    import transformers
    from kv_executor import load_hf
    from kv_cumulative_prefix import donor_state, forward
    from kv_scale_receiver import cached_prefix, verified
    from transformers import Qwen3Config, Qwen3ForCausalLM

    packet = json.loads(
        gzip.decompress((args.receiver / "packet.json.gz").read_bytes())
    )
    task = next(
        t
        for t in packet["tasks"]
        if t["n"] == 2048
        and sorted(t["pre"]) == [0, 16]
        and t["group"] == "010-0to1"
        and packet["views"][str(t["i"])]["start"] >= 16
    )
    target = dict(packet["views"][str(task["i"])], length=task["n"])
    origin_id = task["orig"][task["choices"]["B"] // 2]
    origin = dict(packet["views"][str(origin_id)])
    origin["tokens"] = origin["tokens"][: origin["start"] + task["n"]]
    assert (
        origin["tokens"][origin["start"] :]
        == target["tokens"][target["start"] : target["start"] + task["n"]]
    )
    if args.cpu_shape_check:
        torch.set_num_threads(2)
        torch.manual_seed(0)
        config = Qwen3Config(
            vocab_size=max(max(v["tokens"]) for v in [target, origin]) + 1,
            hidden_size=64,
            intermediate_size=128,
            head_dim=16,
            num_attention_heads=4,
            num_key_value_heads=2,
            num_hidden_layers=6,
            attn_implementation="eager",
        )
        model = Qwen3ForCausalLM(config).eval()
        device = "CPU shape check, six layers with random weights"
    else:
        if not (torch.cuda.is_available() and "H100" in torch.cuda.get_device_name()):
            ap.error("the receiver timing comparison requires an allocated H100")
        model, _ = load_hf(str(args.model.resolve(strict=True)), "cuda", "bfloat16")
        device = torch.cuda.get_device_name()

    synchronize = (lambda: None) if args.cpu_shape_check else torch.cuda.synchronize
    result = dict(
        device=device,
        torch=torch.__version__,
        transformers=transformers.__version__,
        task=task["i"],
        packet_seal=packet["seal"],
        prompt_length=len(target["tokens"]),
        observations=[],
    )
    with torch.inference_mode():
        donor = donor_state(model, origin, task["n"])
        calls = {}
        for p in (0, 16):
            prefix = cached_prefix(model, target["tokens"], p)
            calls["ordinary", p] = partial(forward, model, target["tokens"][p:], prefix)
            calls["verified", p] = partial(
                verified, model, target, origin, donor, prefix, packet["tau"]
            )
            if args.cpu_shape_check:
                # Exercise the rectangular upper-layer mask even if random weights reject all rows.
                calls["verified-all-accepted-control", p] = partial(
                    verified, model, target, origin, donor, prefix, float("inf")
                )
        times = {key: [] for key in calls}
        for rep in range(0 if args.cpu_shape_check else 5):
            for key in list(calls) if rep % 2 == 0 else list(reversed(calls)):
                synchronize()
                start = time.perf_counter()
                output = calls[key]()
                synchronize()
                if rep:
                    times[key].append(1000 * (time.perf_counter() - start))
                del output
        sdpa = F.scaled_dot_product_attention
        for (mode, p), call in calls.items():
            seen = Counter()

            def observe(q, k, v, *args, **kwargs):
                mask = kwargs.get("attn_mask", args[0] if args else None)
                causal = kwargs.get("is_causal", args[2] if len(args) > 2 else False)
                seen[(q.shape[-2], k.shape[-2], mask is not None, bool(causal))] += 1
                return sdpa(q, k, v, *args, **kwargs)

            with patch.object(F, "scaled_dot_product_attention", observe):
                # ATen dispatch events are recorded on the host even for CUDA kernels.
                with torch.profiler.profile(
                    activities=[torch.profiler.ProfilerActivity.CPU]
                ) as prof:
                    out = call()
                    synchronize()
            operators = {
                e.key: e.count
                for e in prof.key_averages()
                if "scaled_dot_product" in e.key
            }
            assert seen and operators
            item = dict(
                mode=mode,
                prefix=p,
                sdpa=[
                    dict(q=q, k=k, explicit_mask=m, causal=c, layers=n)
                    for (q, k, m, c), n in seen.items()
                ],
                aten_operators=operators,
            )
            if not args.cpu_shape_check:
                item["unprofiled_median_ms"] = median(times[mode, p])
            if mode.startswith("verified"):
                tau = packet["tau"] if mode == "verified" else float("inf")
                item["accepted"] = int((out[2] <= tau).sum())
            result["observations"].append(item)
            del out
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
