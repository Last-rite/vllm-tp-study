"""Paired receiver backend experiment. Writes durable JSONL after every completed unit."""

import argparse
from collections import Counter
from contextlib import nullcontext
from functools import partial
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch


def run():
    start = time.monotonic()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("panel", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("receivers", nargs=2, type=Path)
    ap.add_argument("--model", type=Path)
    ap.add_argument("--cpu-smoke", action="store_true")
    ap.add_argument("--seconds", type=float, default=153)
    args = ap.parse_args()
    if bool(args.model) == args.cpu_smoke:
        ap.error("select --model or --cpu-smoke")
    panel = json.loads(args.panel.read_bytes())
    packets = []
    for source, folder in zip(panel["sources"], args.receivers, strict=True):
        data = (folder / "packet.json.gz").read_bytes()
        assert hashlib.sha256(data).hexdigest() == source["packet"]
        packet = json.loads(gzip.decompress(data))
        assert packet["seal"] == source["seal"]
        packets.append(packet)
    for name, h in panel["receiver_sources"].items():
        assert hashlib.sha256((args.receivers[0] / name).read_bytes()).hexdigest() == h
    tasks = [
        {t["i"]: t for t in packet["tasks"] if t["n"] == 2048} for packet in packets
    ]
    sys.path.insert(0, str(args.receivers[0].resolve()))
    import torch
    import torch.nn.functional as F
    import transformers
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from kv_cumulative_prefix import donor_state, forward
    from kv_scale_receiver import cached_prefix, verified
    from kv_executor import load_hf

    def budget():
        return time.monotonic() - start < args.seconds

    def record(event, **fields):
        stream.write(
            json.dumps(
                dict(event=event, elapsed=time.monotonic() - start, **fields),
                allow_nan=False,
            )
            + "\n"
        )
        stream.flush()
        os.fsync(stream.fileno())

    def scope(backend):
        return (
            nullcontext()
            if backend == "default"
            else sdpa_kernel(getattr(SDPBackend, backend))
        )

    def make(row, probe=False, short=False):
        source = row["source"]
        i = row["i"]
        t = tasks[source][i]
        packet = packets[source]
        view = packet["views"][str(i)]
        ids = view["tokens"][:500] if short else view["tokens"]
        entry = dict(tokens=ids, start=view["start"], length=t["n"])
        prefs = {}
        donors = {}
        actions = {}
        a, b = (t["choices"][z] for z in ("A_plus", "B"))
        if probe:
            options = [(f"ordinary{p}", p, None) for p in (0, 16)]
            if not short:
                options.extend((f"verify{p}", p, t["orig"][b // 2]) for p in (0, 16))
        else:
            options = [
                ("local", t["pre"][a // 2], t["orig"][a // 2] if a % 2 else None),
                ("joint", t["pre"][b // 2], t["orig"][b // 2]),
            ]
            if row["group"] == "unlock":
                options.append(("donor_ordinary", t["pre"][b // 2], None))
        for code, p, j in options:
            if p not in prefs:
                prefs[p] = cached_prefix(model, ids, p)
            if j is None:
                actions[code] = partial(forward, model, ids[p:], prefs[p])
                continue
            assert p <= entry["start"]
            if j not in donors:
                old = packet["views"][str(j)]
                origin = dict(
                    start=old["start"], tokens=old["tokens"][: old["start"] + t["n"]]
                )
                assert (
                    origin["tokens"][origin["start"] :]
                    == ids[entry["start"] : entry["start"] + t["n"]]
                )
                donors[j] = (origin, donor_state(model, origin, t["n"]))
            origin, state = donors[j]
            actions[code] = partial(
                verified, model, entry, origin, state, prefs[p], packet["tau"]
            )
        return actions, packet["tau"]

    def trace(call, backend, tau):
        seen = Counter()
        orig = F.scaled_dot_product_attention

        def observer(q, k, v, *a, **kw):
            mask = kw.get("attn_mask", a[0] if a else None)
            causal = kw.get("is_causal", a[2] if len(a) > 2 else False)
            seen[(q.shape[-2], k.shape[-2], mask is not None, bool(causal))] += 1
            return orig(q, k, v, *a, **kw)

        with scope(backend), patch.object(F, "scaled_dot_product_attention", observer):
            with torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU]
            ) as prof:
                res = call()
                sync()
        ops = {
            e.key: e.count for e in prof.key_averages() if "scaled_dot_product" in e.key
        }
        assert seen and ops
        expected = {
            "EFFICIENT_ATTENTION": "aten::_scaled_dot_product_efficient_attention",
            "CUDNN_ATTENTION": "aten::_scaled_dot_product_cudnn_attention",
            "MATH": "aten::_scaled_dot_product_attention_math",
        }
        if backend in expected and ops.get(expected[backend], 0) != sum(seen.values()):
            raise RuntimeError(
                f"Requested {backend}, observed {ops} for {sum(seen.values())} calls"
            )
        return dict(
            operators=ops,
            shapes=[list(v) + [n] for v, n in seen.items()],
            state=readout(res, tau),
        )

    def readout(out, tau):
        assert torch.isfinite(out[0]).all()
        state = dict(top1=int(out[0].argmax()))
        if len(out) == 3:
            assert torch.isfinite(out[2]).all()
            accepted = (out[2] <= tau).to(torch.uint8).cpu().numpy().tobytes()
            state.update(
                accepted=accepted.count(1), mask=hashlib.sha256(accepted).hexdigest()
            )
        return state

    def paired(actions, backends, tau, order_seed):
        labels = list(actions)
        # Delay the reverse pass to expose both drift directions at each condition.
        order = [
            (b, name)
            for j, b in enumerate(backends)
            for name in (labels if j % 2 == 0 else labels[::-1])
        ]
        if order_seed % 2:
            order.reverse()
        times = {b: {name: [] for name in labels} for b in backends}
        states = {b: {} for b in backends}
        for rep in range(-1, panel["timed_repeats"]):
            for b, name in order if rep % 2 == 0 else reversed(order):
                with scope(b):
                    sync()
                    tick = time.perf_counter()
                    out = actions[name]()
                    sync()
                    ms = 1000 * (time.perf_counter() - tick)
                if rep < 0:
                    states[b][name] = readout(out, tau)
                else:
                    times[b][name].append(ms)
                del out
        return dict(times=times, states=states)

    with args.output.open("x") as stream, torch.inference_mode():
        if args.cpu_smoke:
            torch.manual_seed(0)
            torch.set_num_threads(2)
            from transformers import Qwen3Config, Qwen3ForCausalLM

            model = Qwen3ForCausalLM(
                Qwen3Config(
                    vocab_size=160000,
                    hidden_size=64,
                    intermediate_size=128,
                    head_dim=16,
                    num_attention_heads=4,
                    num_key_value_heads=2,
                    num_hidden_layers=6,
                    attn_implementation="eager",
                )
            ).eval()
            candidates = ["MATH"]

            def sync():
                pass

            device = "CPU mock, six layers"
        else:
            assert os.environ.get("SLURM_JOB_ID") and torch.cuda.device_count() == 1
            device = torch.cuda.get_device_name()
            assert "H100" in device
            model, _ = load_hf(str(args.model.resolve(strict=True)), "cuda", "bfloat16")
            candidates = ["EFFICIENT_ATTENTION", "CUDNN_ATTENTION", "MATH"]
            sync = torch.cuda.synchronize
        record(
            "environment",
            device=device,
            torch=torch.__version__,
            transformers=transformers.__version__,
            job=os.environ.get("SLURM_JOB_ID"),
            panel_sha256=hashlib.sha256(args.panel.read_bytes()).hexdigest(),
        )
        probes = panel["probe"][:1] if args.cpu_smoke else panel["probe"]
        # Admission requires an identified kernel on every representative mode and geometry.
        probes_and_flags = [(probes[0], True)] + [(row, False) for row in probes]
        viable = candidates.copy()
        for row, short in probes_and_flags:
            if not budget():
                record("stop", reason="budget during compatibility checks")
                return
            actions, tau = make(row, probe=True, short=short)
            context = {"i": row["i"], "tokens": 500 if short else row["tokens"]}
            for b in ["default"] + viable.copy():
                traces = {}
                try:
                    for name, call in actions.items():
                        traces[name] = trace(call, b, tau)
                except (RuntimeError, NotImplementedError) as exc:
                    if b == "default":
                        raise
                    record(
                        "incompatible",
                        **context,
                        backend=b,
                        action=name,
                        error=str(exc)[:700],
                        completed=traces,
                    )
                    viable.remove(b)
                    continue
                record("trace", **context, backend=b, actions=traces)
            record(
                "probe_default",
                **context,
                **paired(actions, ["default"], tau, row["i"]),
            )
            del actions
        if not viable:
            record("stop", reason="no common SDPA backend")
            return
        selected = viable[0]
        record("fixed_backend", backend=selected)
        for j, row in enumerate(panel["schedule"]):
            if not budget() or (args.cpu_smoke and j >= 2):
                record(
                    "stop",
                    reason="cpu smoke complete"
                    if args.cpu_smoke
                    else "budget before next case",
                    completed=j,
                )
                return
            actions, tau = make(row)
            try:
                result = paired(actions, ["default", selected], tau, j)
            except (RuntimeError, NotImplementedError) as exc:
                record(
                    "stop",
                    reason="backend failed on panel input",
                    row=row,
                    completed=j,
                    error=str(exc)[:700],
                )
                return
            record("case", row=row, **result)
            del actions, result
        record("stop", reason="complete", completed=len(panel["schedule"]))


if __name__ == "__main__":
    run()
