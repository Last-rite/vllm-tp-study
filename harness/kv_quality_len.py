#!/usr/bin/env python3
"""Selective KV reuse on long passages: answer quality vs time, and shape-aware padding.

Executor: Last-rite's harness/kv_executor.py (kv/executor b520286), unchanged.
  quality  Reference.run (full-shape forward, matched rows not active take donor K/V in blocks >= 5) returns a
           decode-ready cache; greedy answer of up to --max-new tokens. The packed path computes the same math.
  timing   Reference.sparse (packed path, mask given), one untimed warm-up + --repeats timed calls.

Episodes (build, CPU): SQuAD 1.1 dev, one article per episode, reusable passage P = consecutive paragraphs cut to
L tokens; chat prompt as in N42: [header][Passage: prefix Z][Passage: P][Question: q][assistant tail].
Donor A = [header][Passage: prefix A][Passage: P]. Prefixes are 128-token excerpts of 8 held-out articles.

Reuse settings per episode (passage rows only; header, prefixes, question and tail always fresh):
  dense        nothing reused
  gate         reuse rows with layer-5 score s <= tau (tau 5.35e-4, Ian's N42 freeze)
  gate_norm    reuse rows with s * N / 640 <= tau (attention per row shrinks ~1/N; 640 = N42 prompt size)
  top15        recompute the 15% of passage rows with the highest s, reuse the rest (CacheBlend-style budget)
  rand15       recompute a random 15% of passage rows (control for the selection)
  reuse_all    reuse the whole passage
Padding (timing only): a per-row-count cost table of one upper block's GEMMs (projections + MLP, n = rows) is
measured first (calib). For each episode, the count with the largest predicted pad gain within +-48 rows of the
gate's active count, and its pad-up target (cheapest table count within +8), are timed on the real prompt, as are
the gate's own count and its pad-up target. Padding = recompute extra lowest-priority reused rows fresh.
"""
import argparse
import csv
import json
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
T0 = time.perf_counter()
TAU = 5.352537555154413e-4
NREF = 640


def log(msg):
    print(f"[qlen {time.perf_counter() - T0:7.1f}s] {msg}", flush=True)


def build(a):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(a.tokenizer)
    enc = lambda s: tok.encode(s, add_special_tokens=False).ids  # noqa: E731
    arts = sorted(json.load(open(a.squad))["data"], key=lambda x: x["title"])
    rng = random.Random(a.seed)
    rng.shuffle(arts)
    header = enc("<|im_start|>user\nAnswer the question using the passages below. "
                 "Reply with only a short answer (a few words).\n\nPassage: ")
    sep, qh = enc("\n\nPassage: "), enc("\n\nQuestion:")
    tail = enc("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
    pool = [enc(p["context"])[:128] for art in arts[-8:] for p in art["paragraphs"][:12]]
    body = arts[:-8]
    eps = []
    for li, L in enumerate(int(x) for x in a.lengths.split(",")):
        made = 0
        order = body[li * 7:] + body[:li * 7]                       # different starting article per length
        for art in order:
            if made >= a.per_length:
                break
            ids, spans = [], []
            for p in art["paragraphs"]:
                t = enc(" " + p["context"])
                spans.append((len(ids), len(ids) + len(t), p))
                ids += t
                if len(ids) >= L:
                    break
            if len(ids) < L:
                continue
            P = ids[:L]
            inside = [p for s0, s1, p in spans if s1 <= L and p["qas"]]
            if not inside:
                continue
            qa = rng.choice(rng.choice(inside[-3:])["qas"])
            pa, pb, pz = rng.sample(pool, 3)
            q = enc(" " + qa["question"])

            def prompt(prefix, question=None):
                toks = header + prefix + sep
                start = len(toks)
                toks = toks + P
                qpos = []
                if question:
                    toks = toks + qh + question
                    qpos = list(range(len(toks) - len(question), len(toks)))
                    toks = toks + tail
                return {"tokens": toks, "start": start, "question": qpos}
            eps.append({"family": art["title"], "split": "test", "request": f"L{L}-{qa['id']}", "length": L,
                        "passage_len": L, "question_ids": [qa["id"]] * 3, "question": qa["question"],
                        "answers": [x["text"] for x in qa["answers"]], "donors": [prompt(pa), prompt(pb)],
                        "primes": [], "target": prompt(pz, q), "n42_episode": len(eps)})
            made += 1
    with open(a.out, "w") as f:
        for e in eps:
            f.write(json.dumps(e) + "\n")
    from collections import Counter
    log(f"{len(eps)} episodes {dict(Counter(e['length'] for e in eps))}, "
        f"articles {len({e['family'] for e in eps})}")


def calib(model, lo, hi, reps):
    """Cost of one upper block's GEMMs (q,k,v,o projections + MLP) for every row count n in [lo, hi]."""
    import torch
    layer = model.model.layers[5]
    at = layer.self_attn
    hid = model.config.hidden_size
    qdim = at.q_proj.out_features
    dev, dt = model.device, model.dtype
    xs = torch.randn(1, hi, hid, device=dev, dtype=dt)
    os_ = torch.randn(1, hi, qdim, device=dev, dtype=dt)
    ev = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    table = {}
    with torch.inference_mode():
        for n in range(lo, hi + 1):
            x, o = xs[:, :n], os_[:, :n]
            ts = []
            for r in range(reps + 1):
                ev[0].record()
                at.q_proj(x), at.k_proj(x), at.v_proj(x), at.o_proj(o), layer.mlp(x)
                ev[1].record()
                ev[1].synchronize()
                if r:
                    ts.append(ev[0].elapsed_time(ev[1]))
            table[n] = sorted(ts)[len(ts) // 2]
    return table


def run(a):
    import torch
    from transformers import AutoTokenizer
    import kv_executor as kx
    kx.patch_qwen3()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = kx.load_hf(a.model, dev, a.dtype)
    tok = AutoTokenizer.from_pretrained(a.model)
    eos = {tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id}
    ref = kx.Reference(model, 5)
    eps = kx.read_episodes(a.episodes)
    gpu = torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu"
    table = {}
    if (dev.type == "cuda" or os.environ.get("QL_TEST_CALIB")) and a.calib_hi > 0:
        table = calib(model, a.calib_lo, a.calib_hi, a.calib_reps)
        log(f"calib: {len(table)} counts {a.calib_lo}-{a.calib_hi}")
    pad = lambda n, N: min(range(n, min(n + 8, N) + 1), key=lambda m: table.get(m, 1e9))  # noqa: E731
    gain = lambda n, N: table.get(n, 0) - table.get(pad(n, N), 0)  # noqa: E731
    lengths = sorted({int(e["length"]) for e in eps})
    by_len = {L: [e for e in eps if int(e["length"]) == L] for L in lengths}
    order = [e for i in range(max(map(len, by_len.values()))) for L in lengths if i < len(by_len[L]) for e in [by_len[L][i]]]
    qrows, trows, done = [], [], 0
    rng = random.Random(a.seed)

    def timed(case, act, kv, name, N, L, extra):
        ref.sparse(case, act, kv)
        for rep in range(a.repeats):
            r = ref.sparse(case, act, kv)
            trows.append(dict(request=case["request"], family=case["family"], passage_len=L, n_tokens=N, config=name,
                              active_rows=len(r["active"]) if kv is not None else N, repeat=rep,
                              sparse_ms=round(r.get("sparse_ms", float("nan")), 4),
                              upper_ms=round(r.get("upper_ms", float("nan")), 4), **extra))

    for e in order:
        if time.perf_counter() - T0 > a.time_budget:
            log(f"time budget reached after {done} episodes")
            break
        case = kx.episode_case(e)
        N, L = len(case["tokens"]), len(case["matched"])
        kv, vp = ref.donor_kv(case, "A")
        s, _, _ = ref.gate(case, vp)
        s = [float(x) for x in s]
        rank = [t for _, t in sorted(zip(s, case["matched"]))]                  # lowest score first
        matched = set(case["matched"])
        k15 = int(round(0.15 * L))
        reuse = {"dense": set(),
                 "gate": {t for x, t in zip(s, case["matched"]) if x <= TAU},
                 "gate_norm": {t for x, t in zip(s, case["matched"]) if x * N / NREF <= TAU},
                 "top15": set(rank[:L - k15]),
                 "rand15": matched - set(rng.sample(case["matched"], k15)),
                 "reuse_all": set(matched)}
        for name, R in reuse.items():
            act = sorted(set(range(N)) - R)
            if a.skip_quality:
                if name != "rand15":
                    timed(case, act if R else list(range(N)), kv if R else None, name, N, L, {})
                continue
            out = ref.run(case, act, kv if R else None, record_keys=False)
            first = int(out["logits"].argmax())
            ids = kx.greedy_after(model, out["cache"], first, a.max_new, eos)
            text = tok.decode([t for t in ids if t not in eos], skip_special_tokens=True).strip()
            qrows.append(dict(request=case["request"], family=case["family"], passage_len=L, n_tokens=N, config=name,
                              reused_rows=len(R), active_rows=len(act), answer=text,
                              answers=json.dumps(e["answers"]), question=e.get("question", "")))
            if name in ("dense", "gate", "gate_norm", "top15", "reuse_all"):
                timed(case, act if R else list(range(N)), kv if R else None, name, N, L, {})
        if table:                                                              # padding on the real prompt
            base = sorted(set(range(N)) - matched)
            n0 = N - len(reuse["gate"])
            def act_for(n):
                r_ = len(base) + L - n
                return sorted(set(base) | (matched - set(rank[:r_])))
            cand = [n for n in range(max(len(base) + 1, n0 - 48), min(N, n0 + 48) + 1)]
            nbad = max(cand, key=lambda n: gain(n, N))
            for tag, n in (("pad_gate_n", n0), ("pad_gate_padded", pad(n0, N)),
                           ("pad_worst_n", nbad), ("pad_worst_padded", pad(nbad, N))):
                timed(case, act_for(n), kv, tag, N, L, dict(pred_ms=round(table.get(n, float("nan")), 5)))
        done += 1
        dq = {r["config"]: r["answer"] for r in qrows if r["request"] == case["request"]} or dict.fromkeys(reuse, "-")
        log(f"ep {done}: L={L} N={N} reuse gate {len(reuse['gate'])} norm {len(reuse['gate_norm'])} | "
            f"dense '{dq['dense'][:30]}' gate '{dq['gate'][:30]}' norm '{dq['gate_norm'][:30]}'")
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    meta = dict(model=a.model, gpu=gpu, episodes=a.episodes, done=done, tau=TAU, nref=NREF, repeats=a.repeats,
                   max_new=a.max_new, dtype=a.dtype, calib_table={str(k): round(v, 5) for k, v in table.items()},
                   executor="harness/kv_executor.py (Last-rite, kv/executor b520286)",
                   slurm_job_id=os.environ.get("SLURM_JOB_ID"), step=os.environ.get("VTP_STEP"),
                   peak_mem_mb=torch.cuda.max_memory_allocated(dev) / 2**20 if dev.type == "cuda" else None)
    json.dump(meta, open(a.out + ".json", "w"))                               # first: holds the calib table
    for suffix, rows in (("_quality.csv", qrows), ("_timing.csv", trows)):
        if rows:
            fields = list(dict.fromkeys(k for r in rows for k in r))           # union (pad rows add pred_ms)
            with open(a.out + suffix, "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=fields)
                w.writeheader()
                w.writerows(rows)
    log(f"wrote {a.out}_quality.csv ({len(qrows)}), _timing.csv ({len(trows)}), {done} episodes")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--squad", default="data_ext/e1_assets/dev-v1.1.json")
    b.add_argument("--tokenizer", default="data_ext/e1_assets/tokenizer.json")
    b.add_argument("--lengths", default="512,1024,2048,4096")
    b.add_argument("--per-length", type=int, default=16)
    b.add_argument("--seed", type=int, default=20261204)
    b.add_argument("--out", default="data_ext/quality_len_episodes.jsonl")
    r = sub.add_parser("run")
    r.add_argument("--model", required=True)
    r.add_argument("--episodes", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--repeats", type=int, default=3)
    r.add_argument("--max-new", type=int, default=24)
    r.add_argument("--dtype", default="bfloat16")
    r.add_argument("--seed", type=int, default=7)
    r.add_argument("--calib-lo", type=int, default=256)
    r.add_argument("--calib-hi", type=int, default=4352)
    r.add_argument("--calib-reps", type=int, default=3)
    r.add_argument("--time-budget", type=float, default=330)
    r.add_argument("--skip-quality", action="store_true", help="timing and padding only (no answer decoding)")
    a = ap.parse_args()
    {"build": build, "run": run}[a.cmd](a)


if __name__ == "__main__":
    main()
