#!/usr/bin/env python3
"""Proposals 2 and 3: how good is a cached copy of a passage, computed in another context?

Selective KV reuse (CacheBlend/KVShare style, the team's gate): layers 1..5 run fresh for every
row; at layer 5 (index 4) a reused row i is scored
    s_i = (1/H) * sum_h a_{i,h} * || V5_fresh[i, g(h)] - V5_copy[i, g(h)] ||_1
(a = attention from the question rows to row i, averaged over question rows; g(h) = KV head of
query head h). Rows with s_i < tau reuse the copy's K/V in layers 6..L; others are recomputed.

Key observation used here: a and V5_fresh depend only on the target request, and a copy's V5 is
the fresh V5 of the request that created it. One 5-layer pass per request therefore gives the
exact pass count for EVERY (copy, target) pair.

Sub-commands
  trace    (CPU, needs pyarrow + tokenizer) build the request trace from HotpotQA (distractor dev)
  probe    (GPU) 5-layer pass over the whole trace -> pair table (npz) + thresholds (json)
  quality  (GPU) full model on a subset: dense answer vs answers with copied KV at each tau
  selftest (CPU ok) checks of the KV-swap path on a small model
"""
import argparse
import json
import math
import os
import random
import re
import string
import sys
import time
from collections import Counter, defaultdict

T0 = time.perf_counter()
PASS_LEVELS = [0.95, 0.85, 0.70, 0.50]      # fraction of candidate rows that pass, globally


def log(msg):
    print(f"[kvreuse {time.perf_counter() - T0:7.1f}s] {msg}", flush=True)


# ------------------------------------------------------------------------------------------
# trace
# ------------------------------------------------------------------------------------------
def build_trace(a):
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    tab = pq.read_table(a.parquet).to_pylist()
    rng = random.Random(a.seed)
    rng.shuffle(tab)

    def ptext(title, sents):
        body = " ".join(x.strip() for x in sents) if a.join_space else "".join(sents)
        return f"\n\nPassage: {title}\n" + body.strip()

    marker = "<<PASSAGES>>"
    msgs = [{"role": "user", "content": "Answer the question using the passages below. "
                                         "Reply with only a short answer (a few words)." + marker}]
    tmpl = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                   enable_thinking=False)
    head, tail = tmpl.split(marker)
    head_ids = tok(head, add_special_tokens=False)["input_ids"]
    tail_ids = tok(tail, add_special_tokens=False)["input_ids"]

    passages = {}          # text -> id
    ptoks = []             # id -> token ids (truncated)
    ptitle = []

    def pid(title, sents):
        t = ptext(title, sents)
        if t not in passages:
            ids = tok(t, add_special_tokens=False)["input_ids"][:a.max_passage_tokens]
            passages[t] = len(ptoks)
            ptoks.append(ids)
            ptitle.append(title)
        return passages[t]

    questions = []
    for ex in tab[:a.n_questions]:
        titles = ex["context"]["title"]
        sents = ex["context"]["sentences"]
        gold_t = set(ex["supporting_facts"]["title"])
        gold = [pid(t, s) for t, s in zip(titles, sents) if t in gold_t]
        if len(gold) != 2:
            continue
        questions.append(dict(qid=ex["id"], question=ex["question"], answer=ex["answer"], gold=gold))
    pool = []
    for ex in tab[a.n_questions:a.n_questions + 400]:
        gold_t = set(ex["supporting_facts"]["title"])
        for t, s in zip(ex["context"]["title"], ex["context"]["sentences"]):
            if t not in gold_t:
                pool.append(pid(t, s))
    pool = list(dict.fromkeys(pool))
    rng.shuffle(pool)
    pool = pool[:a.pool]
    zw_pool = [1.0 / (i + 1) ** a.zipf_pool for i in range(len(pool))]
    zw_q = [1.0 / (i + 1) ** a.zipf_q for i in range(len(questions))]

    reqs = []
    for r in range(a.n_req):
        q = questions[rng.choices(range(len(questions)), weights=zw_q)[0]]
        dist = []
        while len(dist) < a.n_distractors:
            d = pool[rng.choices(range(len(pool)), weights=zw_pool)[0]]
            if d not in dist and d not in q["gold"]:
                dist.append(d)
        plist = q["gold"] + dist
        rng.shuffle(plist)
        ids = list(head_ids)
        segs = []
        for p in plist:
            segs.append([p, len(ids), len(ptoks[p])])
            ids += ptoks[p]
        q_ids = tok("\n\nQuestion: " + q["question"], add_special_tokens=False)["input_ids"]
        qstart = len(ids)
        ids += q_ids
        ids += tail_ids
        anchors = list(range(max(qstart, qstart + len(q_ids) - 32), qstart + len(q_ids)))
        reqs.append(dict(r=r, qid=q["qid"], question=q["question"], answer=q["answer"],
                         gold=q["gold"], segs=segs, anchors=anchors, ids=ids))
    meta = dict(n_req=len(reqs), n_questions=len(questions), pool=len(pool), n_passages=len(ptoks),
                zipf_q=a.zipf_q, zipf_pool=a.zipf_pool, n_distractors=a.n_distractors,
                max_passage_tokens=a.max_passage_tokens, seed=a.seed, tokenizer=a.tokenizer,
                mean_len=sum(len(x["ids"]) for x in reqs) / len(reqs),
                dataset=os.path.basename(a.parquet))
    with open(a.out, "w") as f:
        json.dump(dict(meta=meta, ptitle=ptitle, plen=[len(x) for x in ptoks], reqs=reqs), f)
    occ = Counter(p for x in reqs for p, _, _ in x["segs"])
    log(f"trace: {meta} ; passages occurring >=2 times: {sum(1 for v in occ.values() if v >= 2)}, "
        f"max occurrences {max(occ.values())}")


# ------------------------------------------------------------------------------------------
# model helpers: capture layer-5 V and question attention, and swap K/V rows
# ------------------------------------------------------------------------------------------
class Hooks:
    capture_layer = None      # layer index whose V and anchor attention are captured
    anchors = None            # list of query positions
    captured = {}
    swap = None               # dict layer -> (idx LongTensor, K [kv,n,d], V [kv,n,d]); prefill only


def patch_qwen3():
    import torch
    from transformers.models.qwen3 import modeling_qwen3 as mq
    orig = mq.Qwen3Attention.forward

    def forward(self, hidden_states, position_embeddings, attention_mask, past_key_values=None, **kw):
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)
        q = self.q_norm(self.q_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        k = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        v = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        cos, sin = position_embeddings
        q, k = mq.apply_rotary_pos_emb(q, k, cos, sin)
        prefill = hidden_states.shape[1] > 1
        if prefill and Hooks.swap is not None and self.layer_idx in Hooks.swap:
            idx, ks, vs = Hooks.swap[self.layer_idx]
            k = k.clone()
            v = v.clone()
            k[0, :, idx, :] = ks.to(k.dtype)
            v[0, :, idx, :] = vs.to(v.dtype)
        if prefill and Hooks.capture_layer == self.layer_idx:
            anc = torch.tensor(Hooks.anchors, device=q.device)
            qa = q[0, :, anc, :].float()                                   # [H, A, d]
            kk = k[0].float().repeat_interleave(self.num_key_value_groups, 0)  # [H, N, d]
            sc = torch.einsum("had,hnd->han", qa, kk) * self.scaling
            n = kk.shape[1]
            mask = torch.arange(n, device=q.device)[None, :] > anc[:, None]   # causal
            sc = sc.masked_fill(mask[None], float("-inf"))
            att = sc.softmax(-1).mean(1)                                    # [H, N]
            Hooks.captured = dict(v=v[0].detach(), att=att.detach())        # v: [kv, N, d]
        if past_key_values is not None:
            k, v = past_key_values.update(k, v, self.layer_idx)
        fn = mq.ALL_ATTENTION_FUNCTIONS.get_interface(self.config._attn_implementation,
                                                      mq.eager_attention_forward)
        out, w = fn(self, q, k, v, attention_mask, dropout=0.0, scaling=self.scaling,
                    sliding_window=self.sliding_window, **kw)
        out = out.reshape(*input_shape, -1).contiguous()
        return self.o_proj(out), w

    mq.Qwen3Attention.forward = forward
    return orig


def load_model(path, device, dtype_name="bfloat16"):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    dtype = getattr(torch, dtype_name)
    m = AutoModelForCausalLM.from_pretrained(path, dtype=dtype, attn_implementation="sdpa").to(device)
    m.eval()
    return m, AutoTokenizer.from_pretrained(path)


def gate_scores(v_t, att_t, v_c, groups):
    """v_t, v_c: [kv, L, d] (target fresh, copy); att_t: [H, L]. Returns s [L], mse [L]."""
    d = (v_t.float() - v_c.float())
    l1 = d.abs().sum(-1)                                                  # [kv, L]
    H = att_t.shape[0]
    ag = att_t.float().view(H // groups, groups, -1).sum(1)              # [kv, L]
    s = (ag * l1).sum(0) / H
    mse = (d * d).mean(-1).mean(0)
    return s, mse


# ------------------------------------------------------------------------------------------
# probe: one 5-layer pass per request, then all (copy, target) pairs
# ------------------------------------------------------------------------------------------
def probe(a):
    import numpy as np
    import torch
    patch_qwen3()
    tr = json.load(open(a.trace))
    reqs = tr["reqs"]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model, _ = load_model(a.model, dev, a.dtype)
    cfg = model.config
    groups = cfg.num_attention_heads // cfg.num_key_value_heads
    Lp = a.probe_layer
    full_layers = model.model.layers
    model.model.layers = full_layers[:Lp + 1]          # run layers 0..Lp only
    log(f"model loaded ({cfg.num_hidden_layers} layers, running {Lp + 1}); {len(reqs)} requests")
    occ_v = defaultdict(list)     # passage -> list of V5 rows [kv, L, d] (fp16, on device)
    occ_a = defaultdict(list)     # passage -> list of att [H, L]
    occ_req = defaultdict(list)   # passage -> list of (req, start)
    Hooks.capture_layer = Lp
    t_pass = time.perf_counter()
    with torch.inference_mode():
        for x in reqs:
            if time.perf_counter() - T0 > a.time_budget * 0.6:
                log(f"time budget: stopping 5-layer passes at request {x['r']}")
                break
            Hooks.anchors = x["anchors"]
            ids = torch.tensor([x["ids"]], device=dev)
            model.model(input_ids=ids, use_cache=False)
            v, att = Hooks.captured["v"], Hooks.captured["att"]
            for p, st, L in x["segs"]:
                occ_v[p].append(v[:, st:st + L, :].to(torch.float16))
                occ_a[p].append(att[:, st:st + L].to(torch.float16))
                occ_req[p].append((x["r"], st))
    n_done = x["r"] + 1 if time.perf_counter() - T0 <= a.time_budget * 0.6 else x["r"]
    if dev == "cuda":
        torch.cuda.synchronize()
    t_pass = time.perf_counter() - t_pass
    log(f"5-layer passes done: {n_done} requests in {t_pass:.1f}s")

    # thresholds: global quantiles of s over a sample of pairs
    rngs = torch.Generator().manual_seed(0)
    sample = []
    for p, vs in occ_v.items():
        if len(vs) < 2:
            continue
        for j in torch.randint(1, len(vs), (min(8, len(vs) - 1),), generator=rngs).tolist():
            i = torch.randint(0, j, (1,), generator=rngs).item()
            s, _ = gate_scores(vs[j], occ_a[p][j], vs[i], groups)
            sample.append(s)
    sample = torch.cat(sample).float()
    taus = [torch.quantile(sample[torch.randperm(len(sample))[:200000]].cpu(), q).item() for q in PASS_LEVELS]
    log(f"thresholds (pass fraction -> tau): {dict(zip(PASS_LEVELS, taus))}")
    tau_t = torch.tensor(taus, device=dev)

    out = defaultdict(list)
    t_pairs = time.perf_counter()
    for p, vs in occ_v.items():
        k = len(vs)
        if k < 2:
            continue
        V = torch.stack(vs)                          # [k, kv, L, d]
        A = torch.stack(occ_a[p])                    # [k, H, L]
        for j in range(1, k):
            lo = max(0, j - a.window)
            vc = V[lo:j]                             # copies
            d = (V[j][None].float() - vc.float())    # [m, kv, L, d]
            l1 = d.abs().sum(-1)                     # [m, kv, L]
            H = A.shape[1]
            ag = A[j].float().view(H // groups, groups, -1).sum(1)   # [kv, L]
            s = (ag[None] * l1).sum(1) / H           # [m, L]
            mse = (d * d).mean(-1).mean(1)           # [m, L]
            npass = (s[:, :, None] < tau_t[None, None, :]).sum(1)    # [m, 4]
            m = s.shape[0]
            out["passage"].append(torch.full((m,), p, dtype=torch.int32))
            out["c_req"].append(torch.tensor([occ_req[p][i][0] for i in range(lo, j)], dtype=torch.int32))
            out["r_req"].append(torch.full((m,), occ_req[p][j][0], dtype=torch.int32))
            out["c_pos"].append(torch.tensor([occ_req[p][i][1] for i in range(lo, j)], dtype=torch.int32))
            out["r_pos"].append(torch.full((m,), occ_req[p][j][1], dtype=torch.int32))
            out["npass"].append(npass.to(torch.int16).cpu())
            out["mean_s"].append(s.mean(1).cpu())
            out["mean_logm"].append(torch.log(s.clamp_min(1e-12) / taus[1]).mean(1).cpu())
            out["mean_mse"].append(mse.mean(1).cpu())
    log(f"pair table built in {time.perf_counter() - t_pairs:.1f}s")
    arrs = {kk: torch.cat(vv).numpy() for kk, vv in out.items()}
    arrs["plen"] = np.array(tr["plen"], dtype=np.int32)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    np.savez_compressed(a.out + ".npz", **arrs)
    meta = dict(model=a.model, probe_layer_index=Lp, pass_levels=PASS_LEVELS, taus=taus,
                n_req_probed=n_done, n_pairs=int(len(arrs["c_req"])), window=a.window,
                t_5layer_pass_s=t_pass, trace=a.trace, trace_meta=tr["meta"], device=dev,
                gpu=torch.cuda.get_device_name(0) if dev == "cuda" else "cpu",
                step=os.environ.get("VTP_STEP"), slurm_job_id=os.environ.get("SLURM_JOB_ID"),
                git_commit=os.environ.get("VTP_GIT"))
    json.dump(meta, open(a.out + ".json", "w"), indent=2)
    log(f"wrote {a.out}.npz ({meta['n_pairs']} pairs)")


# ------------------------------------------------------------------------------------------
# quality: answers with copied KV
# ------------------------------------------------------------------------------------------
def normalize_answer(s):
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def f1(pred, gold):
    p, g = normalize_answer(pred).split(), normalize_answer(gold).split()
    if not p or not g:
        return float(p == g)
    common = Counter(p) & Counter(g)
    ns = sum(common.values())
    if ns == 0:
        return 0.0
    pr, rc = ns / len(p), ns / len(g)
    return 2 * pr * rc / (pr + rc)


def rerotate(model, k, delta):
    """k: [kv, n, d] keys rotated for positions p; returns keys for positions p + delta."""
    import torch
    rot = model.model.rotary_emb
    inv = rot.inv_freq.to(k.device).float()
    ang = delta * inv
    emb = torch.cat([ang, ang])
    scale = getattr(rot, "attention_scaling", 1.0)
    cos, sin = emb.cos() * scale, emb.sin() * scale
    kf = k.float()
    half = kf.shape[-1] // 2
    rh = torch.cat([-kf[..., half:], kf[..., :half]], -1)
    return (kf * cos + rh * sin).to(k.dtype)


def prefill_cache(model, ids):
    import torch
    from transformers import DynamicCache
    cache = DynamicCache(config=model.config)
    model(input_ids=torch.tensor([ids], device=model.device), past_key_values=cache, use_cache=True)
    return cache


def cache_kv(cache, layer):
    lay = cache.layers[layer]
    return lay.keys, lay.values


def greedy(model, ids, n_new, eos):
    import torch
    from transformers import DynamicCache
    cache = DynamicCache(config=model.config)
    x = torch.tensor([ids], device=model.device)
    out = []
    with torch.inference_mode():
        logits = model(input_ids=x, past_key_values=cache, use_cache=True).logits[:, -1]
        Hooks.swap = None
        for _ in range(n_new):
            t = int(logits.argmax(-1))
            if t in eos:
                break
            out.append(t)
            logits = model(input_ids=torch.tensor([[t]], device=model.device),
                           past_key_values=cache, use_cache=True).logits[:, -1]
    return out


def quality(a):
    import torch
    patch_qwen3()
    tr = json.load(open(a.trace))
    reqs = tr["reqs"]
    pmeta = json.load(open(a.probe_meta))
    taus = pmeta["taus"]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model, tok = load_model(a.model, dev, a.dtype)
    cfg = model.config
    groups = cfg.num_attention_heads // cfg.num_key_value_heads
    NL, Lp = cfg.num_hidden_layers, a.probe_layer
    eos = {tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id}
    # subset: requests (in [start, end)) with >= 2 passages that have an earlier occurrence
    last = {}
    cand = []
    for x in reqs:
        prev = [(p, st, L, last[p]) for p, st, L in x["segs"] if p in last]
        if x["r"] >= a.start and len(prev) >= 2:
            cand.append((x, prev))
        for p, st, L in x["segs"]:
            last[p] = (x["r"], st)
    rng = random.Random(a.seed)
    rng.shuffle(cand)
    cand = cand[a.offset:a.offset + a.n]
    log(f"quality subset: {len(cand)} requests (taus {taus})")
    rows = []
    tau_of = dict(zip(PASS_LEVELS, taus))
    variants = []        # (name, mode, tau, first swapped layer)
    for v in a.variants.split(","):
        if v.startswith("pass"):
            variants.append((v, "gate", tau_of[float(v[4:])], Lp + 1))
        elif v.startswith("rand"):           # same number of rows per passage as the gate, random rows
            variants.append((v, "rand", tau_of[float(v[4:])], Lp + 1))
        elif v.startswith("worst"):          # same number of rows, the HIGHEST-scored rows (inverse gate)
            variants.append((v, "worst", tau_of[float(v[5:])], Lp + 1))
        elif v == "reuse_all":
            variants.append((v, "gate", float("inf"), Lp + 1))
        elif v == "naive_all":               # reuse every candidate row in every layer (no fresh early layers)
            variants.append((v, "gate", float("inf"), 0))
        else:
            raise SystemExit(f"unknown variant {v}")
    first_layer = min(v[3] for v in variants)
    vrng = torch.Generator().manual_seed(a.seed)
    for x, prev in cand:
        if time.perf_counter() - T0 > a.time_budget:
            log("time budget reached")
            break
        ids = x["ids"]
        with torch.inference_mode():
            Hooks.capture_layer, Hooks.anchors, Hooks.swap = Lp, x["anchors"], None
            dense = greedy(model, ids, a.new_tokens, eos)
            v_t, att_t = Hooks.captured["v"], Hooks.captured["att"]
            Hooks.capture_layer = None
            # copies: dense prefill of each copy's source request (grouped by source)
            by_src = defaultdict(list)
            for p, st, L, (src, cst) in prev:
                by_src[src].append((p, st, L, cst))
            copyrows = []          # (st, L, s[L], {layer: (K, V)})
            for src, items in by_src.items():
                cache = prefill_cache(model, reqs[src]["ids"])
                for p, st, L, cst in items:
                    kv = {}
                    for l in range(first_layer, NL):
                        K, V = cache_kv(cache, l)
                        kv[l] = (rerotate(model, K[0, :, cst:cst + L, :], st - cst), V[0, :, cst:cst + L, :])
                    _, V4 = cache_kv(cache, Lp)
                    s, mse = gate_scores(v_t[:, st:st + L], att_t[:, st:st + L], V4[0, :, cst:cst + L], groups)
                    copyrows.append((st, L, s, kv, float(mse.mean())))
                del cache
        dense_txt = tok.decode(dense, skip_special_tokens=True).strip()
        base = dict(r=x["r"], qid=x["qid"], answer=x["answer"], n_copies=len(copyrows),
                    copy_rows=sum(c[1] for c in copyrows), prompt_len=len(ids))
        rows.append(dict(base, variant="dense", reused_rows=0, pred=dense_txt,
                         f1_gold=f1(dense_txt, x["answer"]), f1_dense=1.0))
        for name, mode, tau, l0 in variants:
            idx_all, swap = [], {}
            for st, L, s, kv, _ in copyrows:
                ok = (s < tau).nonzero().flatten()
                if mode == "rand" and len(ok):
                    ok = torch.randperm(L, generator=vrng)[:len(ok)].sort().values.to(s.device)
                elif mode == "worst" and len(ok):
                    ok = s.argsort(descending=True)[:len(ok)].sort().values
                if len(ok):
                    idx_all.append((st + ok, ok, kv))
            reused = sum(len(o) for _, o, _ in idx_all)
            if reused:
                for l in range(l0, NL):
                    idx = torch.cat([g for g, _, _ in idx_all])
                    K = torch.cat([kv[l][0][:, o, :] for _, o, kv in idx_all], 1)
                    V = torch.cat([kv[l][1][:, o, :] for _, o, kv in idx_all], 1)
                    swap[l] = (idx, K, V)
            Hooks.swap = swap or None
            pred = greedy(model, ids, a.new_tokens, eos)
            Hooks.swap = None
            txt = tok.decode(pred, skip_special_tokens=True).strip()
            rows.append(dict(base, variant=name, reused_rows=reused, pred=txt,
                             f1_gold=f1(txt, x["answer"]), f1_dense=f1(txt, dense_txt)))
        log(f"r={x['r']} copies={len(copyrows)} dense='{dense_txt[:40]}' gold='{x['answer'][:30]}' "
            + " ".join(f"{rr['variant']}:{rr['reused_rows']}/{rr['f1_dense']:.2f}" for rr in rows[-len(variants):]))
    import csv
    with open(a.out + ".csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    json.dump(dict(model=a.model, taus=taus, n=len(rows), probe_meta=a.probe_meta,
                   slurm_job_id=os.environ.get("SLURM_JOB_ID"), git_commit=os.environ.get("VTP_GIT")),
              open(a.out + ".json", "w"), indent=2)
    log(f"wrote {a.out}.csv ({len(rows)} rows)")


# ------------------------------------------------------------------------------------------
# selftest (small model, CPU): swap path must reproduce dense logits when copy == itself
# ------------------------------------------------------------------------------------------
def selftest(a):
    import torch
    patch_qwen3()
    model, tok = load_model(a.model, "cpu", "float32")
    cfg = model.config
    NL = cfg.num_hidden_layers
    ids = tok("The quick brown fox jumps over the lazy dog. " * 6, add_special_tokens=False)["input_ids"]
    x = torch.tensor([ids])
    with torch.inference_mode():
        ref = model(input_ids=x).logits[0, -1]
        cache = prefill_cache(model, ids)
        st, L = 10, 20
        swap = {}
        for l in range(5, NL):
            K, V = cache_kv(cache, l)
            swap[l] = (torch.arange(st, st + L), K[0, :, st:st + L], V[0, :, st:st + L])
        Hooks.swap = swap
        got = model(input_ids=x).logits[0, -1]
        Hooks.swap = None
        print("1) swap with own KV: max |dlogit| =", float((ref - got).abs().max()))
        # re-rotation: keys at positions p, rotated by +7, equal keys computed at p+7
        K, _ = cache_kv(cache, 3)
        k_src = K[0, :, 0:20]
        pad = [ids[0]] * 7
        cache2 = prefill_cache(model, pad + ids)
        K2, _ = cache_kv(cache2, 0)
        K1, _ = cache_kv(cache, 0)
        rot = rerotate(model, K1[0, :, 0:20], 7)
        # layer-0 keys depend only on token + position, so they must match exactly
        print("2) re-rotation (layer 0, +7 positions): max |dk| =",
              float((rot - K2[0, :, 7:27]).abs().max()), " (scale", float(K2.abs().max()), ")")
        # gate on identical copies is 0
        Hooks.capture_layer, Hooks.anchors = 4, list(range(len(ids) - 5, len(ids)))
        model(input_ids=x)
        v, att = Hooks.captured["v"], Hooks.captured["att"]
        s, mse = gate_scores(v[:, :20], att[:, :20], v[:, :20], cfg.num_attention_heads // cfg.num_key_value_heads)
        print("3) gate on identical copy: max s =", float(s.max()), " att rows sum ~1:",
              float(att.sum(-1).mean()))
        # greedy with and without swap
        Hooks.capture_layer = None
        g0 = greedy(model, ids, 5, {tok.eos_token_id})
        Hooks.swap = swap
        g1 = greedy(model, ids, 5, {tok.eos_token_id})
        print("4) greedy same with self-swap:", g0 == g1, g0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("trace")
    t.add_argument("--parquet", required=True)
    t.add_argument("--tokenizer", required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--n-questions", type=int, default=500)
    t.add_argument("--n-req", type=int, default=2000)
    t.add_argument("--pool", type=int, default=300)
    t.add_argument("--n-distractors", type=int, default=4)
    t.add_argument("--zipf-q", type=float, default=0.8)
    t.add_argument("--zipf-pool", type=float, default=1.0)
    t.add_argument("--max-passage-tokens", type=int, default=200)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--join-space", action="store_true", help="join sentences with spaces (2WikiMultiHopQA)")
    p = sub.add_parser("probe")
    p.add_argument("--model", required=True)
    p.add_argument("--trace", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--probe-layer", type=int, default=4)
    p.add_argument("--window", type=int, default=256)
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--time-budget", type=float, default=300)
    q = sub.add_parser("quality")
    q.add_argument("--model", required=True)
    q.add_argument("--trace", required=True)
    q.add_argument("--probe-meta", required=True)
    q.add_argument("--out", required=True)
    q.add_argument("--probe-layer", type=int, default=4)
    q.add_argument("--n", type=int, default=60)
    q.add_argument("--offset", type=int, default=0)
    q.add_argument("--start", type=int, default=200)
    q.add_argument("--variants", default="pass0.85,pass0.70,pass0.50,reuse_all",
                   help="pass<lvl>, rand<lvl>, worst<lvl>, reuse_all, naive_all")
    q.add_argument("--new-tokens", type=int, default=16)
    q.add_argument("--dtype", default="bfloat16")
    q.add_argument("--seed", type=int, default=0)
    q.add_argument("--time-budget", type=float, default=280)
    s = sub.add_parser("selftest")
    s.add_argument("--model", required=True)
    a = ap.parse_args()
    dict(trace=build_trace, probe=probe, quality=quality, selftest=selftest)[a.cmd](a)


if __name__ == "__main__":
    main()
