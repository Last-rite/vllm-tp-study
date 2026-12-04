"""Replay sealed short-QA work on two H100s. Inputs and output traces are offline."""

import gzip
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from functools import lru_cache

import torch
from kv_cumulative_prefix import forward, donor_state
from kv_executor import load_hf
from kv_matched_prefix_service import qualify
from kv_scale_receiver import verified, cached_prefix, save, math_decode


@torch.inference_mode()
def measure(rank, mode):
    assert torch.cuda.device_count() == 1 and "H100" in torch.cuda.get_device_name()
    model, tokenizer = load_hf("model", "cuda", "bfloat16")
    with gzip.open("packet.json.gz", "rt") as f:
        packet = json.load(f)
    views = packet["views"]

    def view(ix):
        return views[str(ix)]

    @lru_cache(maxsize=6)
    def origin(ix, n):
        old = view(ix)
        cut = old["start"] + n
        data = dict(tokens=old["tokens"][:cut], start=old["start"])
        return data, donor_state(model, data, n)

    results = []
    out = dict(
        rank=rank,
        uuid=str(torch.cuda.get_device_properties(0).uuid),
        device=torch.cuda.get_device_name(),
        job=os.environ["SLURM_JOB_ID"],
        mode=mode,
        seal=packet["seal"],
        rows=results,
    )

    def record(row):
        results.append(row)
        if len(results) % 16 == 0:
            save(Path(f"card-{rank}.partial.json"), out)

    for j, t in enumerate(packet["tasks"]):
        if mode in ("past", "answer") and j % 2 != rank:
            continue
        i, n = t["i"], t["n"]
        v = view(i)
        e = dict(tokens=v["tokens"], start=v["start"], length=n)
        row = dict(i=i, n=n)

        def setup(w, verify):
            p = t["pre"][w]
            z = cached_prefix(model, e["tokens"], p)
            if verify:
                k = t["orig"][w]
                assert k < i and p <= e["start"]
                o, ds = origin(k, n)
                assert (
                    o["tokens"][o["start"] :]
                    == e["tokens"][e["start"] : e["start"] + n]
                )
                return z, o, ds
            return z, None, None

        if mode == "past":
            w = t["w"]
            z, o, ds = setup(w, True)
            if j % 32 in (0, 1):
                chk, _, _, _ = qualify(
                    model, e, dict(prefix=t["pre"][w]), decode=math_decode
                )
                row["control"] = chk["passed"]
            _, cache, scores = verified(model, e, o, ds, z, packet["tau"])
            assert (
                len(scores) == n
                and torch.isfinite(scores).all()
                and cache.get_seq_length() == len(e["tokens"])
            )
            row.update(failed=int((scores > packet["tau"]).sum()), w=w)
            del cache
        else:
            acts = sorted(set(t["choices"].values()))
            states = {
                w: setup(w, 2 * w + 1 in acts) for w in sorted({a // 2 for a in acts})
            }

            def execute(a):
                w = a // 2
                z, o, ds = states[w]
                if a % 2:
                    return verified(model, e, o, ds, z, packet["tau"])
                return (*forward(model, e["tokens"][t["pre"][w] :], z), None)

            if mode == "answer":
                from torch.nn.attention import sdpa_kernel, SDPBackend

                stop = {
                    tokenizer.eos_token_id,
                    tokenizer.convert_tokens_to_ids("<|im_end|>"),
                }
                answer_outputs = {}
                for a in acts:
                    lg, cache, _ = execute(a)
                    tokens = []
                    ended = False
                    with sdpa_kernel(SDPBackend.MATH):
                        for ix in range(64):
                            token = int(lg.argmax())
                            if token in stop:
                                ended = True
                                break
                            tokens.append(token)
                            if ix < 63:
                                lg, cache = forward(model, [token], cache)
                    answer_outputs[a] = dict(ids=tokens, ended=ended)
                    del lg, cache
                record(dict(i=i, n=n, outputs=answer_outputs))
                continue
            quality = {}
            for w, (z, _, _) in states.items():
                if 2 * w + 1 in acts:
                    p = t["pre"][w]
                    base, _ = forward(model, e["tokens"][p:], z)
                    ctrl = None
                    if rank == 0 and (p > 0 or packet.get("check_empty_prefix", False)):
                        chk, _, _, _ = qualify(
                            model, e, dict(prefix=p), decode=math_decode
                        )
                        ctrl = chk["passed"]
                    approx, cache, scores = execute(2 * w + 1)
                    assert cache.get_seq_length() == len(e["tokens"])
                    quality[w] = dict(
                        forced_fresh=ctrl,
                        accepted=int((scores <= packet["tau"]).sum()),
                        same=int(base.argmax()) == int(approx.argmax()),
                        maxlogit=float((base - approx).abs().max()),
                    )
                    del cache
            timed = sorted(set(acts) | {2 * (a // 2) for a in acts})
            answers = {}
            tops = {}
            times = {a: [] for a in timed}
            for rep in range(-1, 2):
                for a in timed if (rep + rank + j) % 2 else timed[::-1]:
                    torch.cuda.synchronize()
                    start = time.perf_counter_ns()
                    lg, cache, _ = execute(a)
                    torch.cuda.synchronize()
                    elapsed = (time.perf_counter_ns() - start) / 1e6
                    assert cache.get_seq_length() == len(e["tokens"])
                    if rep == -1:
                        tops[a] = int(lg.argmax())
                        if "label_readout" in packet:
                            readout = packet["label_readout"]
                            logits, _label_cache = forward(model, readout["cue"], cache)
                            selected = logits[readout["letters"]]
                            assert torch.isfinite(selected).all()
                            answers[a] = int(selected.argmax().item())
                            del logits, _label_cache
                    if rep >= 0:
                        times[a].append(elapsed)
                    del lg, cache
            row.update(
                **({"labels": answers} if answers else {}),
                ms={a: times[a] for a in acts},
                ordinary_ms={w: times[2 * w] for w in states},
                same_C={
                    name: tops[a] == tops[t["choices"]["C"]]
                    for name, a in t["choices"].items()
                },
                quality=quality,
            )
        record(row)
        if len(results) % 100 == 0:
            print(mode, rank, len(results), flush=True)
    save(Path(f"card-{rank}.json"), out)


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "replicate":
        assert torch.cuda.device_count() == 1
        measure(0, mode)
        save(
            Path("result.json"),
            dict(cards=[json.loads(Path("card-0.json").read_text())]),
        )
    elif len(sys.argv) > 2:
        measure(int(sys.argv[2]), mode)
    else:
        ids = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
        assert len(ids) == 2 and torch.cuda.device_count() == 2
        procs = []
        try:
            for i, d in enumerate(ids):
                procs.append(
                    subprocess.Popen(
                        [sys.executable, __file__, mode, str(i)],
                        env=dict(os.environ, CUDA_VISIBLE_DEVICES=d),
                    )
                )
            if any(p.wait() != 0 for p in procs):
                raise RuntimeError("receiver failed")
        finally:
            for p in procs:
                if p.poll() is None:
                    p.terminate()
                    p.wait()
        cards = [json.loads(Path(f"card-{i}.json").read_text()) for i in range(2)]
        assert len({x["uuid"] for x in cards}) == 2
        save(Path("result.json"), dict(cards=cards))
