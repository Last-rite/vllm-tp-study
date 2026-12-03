#!/usr/bin/env python3
"""Selective KV reuse under tensor parallelism: Last-rite's packed sparse executor split over 2 GPUs.

Launch (one process per GPU):
  python -m torch.distributed.run --standalone --nproc_per_node=2 harness/kv_tp2.py \
      --model PATH --episodes data_ext/breakeven_episodes.jsonl --out results/raw/kvtp2_h100_qwen3-8b

Same algorithm as kv_executor.Reference.sparse (branch kv/executor, b520286): blocks 0-4 compute every
row; blocks 5-35 compute only the active rows, with the reused rows' donor K/V (re-rotated to the target
positions) placed in per-block K/V buffers once; attention over all N keys. Megatron-style split per rank:
  q_proj / k_proj / v_proj   own heads (query heads r*H/2.., KV heads r*KV/2..; groups stay on one rank)
  o_proj                     matching input columns, then all-reduce (sum) before the residual add
  MLP gate/up                own half of the intermediate rows; down_proj matching columns, all-reduce
  embeddings, norms, lm_head replicated; donor K/V and the probe V sliced to the rank's KV heads.
In-path gate: each rank scores the matched rows over its own heads; one all-reduce (sum) of the per-row
score gives both ranks the same total, so both keep the same active rows (required by the split MLP).
The swap/active index sets are built on the GPU from the keep mask (no per-row host sync, unlike the
b520286 in-path branch).

Per episode and config (dense, reuse_all, reuse_half, gate_n42 in-path) the script times, after one untimed
warm-up per setting, --repeats calls on TP=2 (both ranks, barrier before each call) and then the same code with
world size 1 on rank 0 alone (TP=1 reference, same implementation). Checks: TP=2 vs TP=1 last-row logits
(max |diff|, same argmax), identical active rows on both ranks, first token vs a reference HF dense prefill.
Writes <out>.csv (rank 0, one row per timed call) and <out>.json.
"""
import argparse
import csv
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
T0 = time.perf_counter()
TAU_N42 = 5.352537555154413e-4
COMPONENTS = ("probe_ms", "gate_ms", "assembly_ms", "upper_ms", "head_ms", "sparse_ms")


def log(msg):
    if int(os.environ.get("RANK", "0")) == 0:
        print(f"[kvtp2 {time.perf_counter() - T0:7.1f}s] {msg}", flush=True)


class Shard:
    """Per-rank weights for the split layers (views/copies of the full model's weights)."""

    def __init__(self, model, rank, world, group=None):
        import torch.distributed as dist
        cfg = model.config
        self.m, self.rank, self.world, self.group = model, rank, world, group
        self.dist = dist if world > 1 else None
        self.hd = cfg.head_dim if getattr(cfg, "head_dim", None) else cfg.hidden_size // cfg.num_attention_heads
        self.nh, self.nkv = cfg.num_attention_heads, cfg.num_key_value_heads
        assert self.nh % world == 0 and self.nkv % world == 0 and cfg.intermediate_size % world == 0
        self.groups = self.nh // self.nkv
        qh, kh, im = self.nh // world, self.nkv // world, cfg.intermediate_size // world
        self.kv_slice = slice(rank * kh, (rank + 1) * kh)
        qs = slice(rank * qh * self.hd, (rank + 1) * qh * self.hd)
        ks = slice(rank * kh * self.hd, (rank + 1) * kh * self.hd)
        ims = slice(rank * im, (rank + 1) * im)
        self.W = []
        for layer in model.model.layers:
            at, mlp = layer.self_attn, layer.mlp

            def b(lin, s):
                return None if lin.bias is None else lin.bias[s].contiguous()
            if world == 1:  # TP=1 reference: the full weights, no copies
                w = dict(q=at.q_proj.weight, k=at.k_proj.weight, v=at.v_proj.weight, o=at.o_proj.weight,
                         qb=at.q_proj.bias, kb=at.k_proj.bias, vb=at.v_proj.bias, ob=at.o_proj.bias,
                         g=mlp.gate_proj.weight, u=mlp.up_proj.weight, d=mlp.down_proj.weight)
            else:
                w = dict(q=at.q_proj.weight[qs].contiguous(), k=at.k_proj.weight[ks].contiguous(),
                         v=at.v_proj.weight[ks].contiguous(), o=at.o_proj.weight[:, qs].contiguous(),
                         qb=b(at.q_proj, qs), kb=b(at.k_proj, ks), vb=b(at.v_proj, ks),
                         ob=None if at.o_proj.bias is None else at.o_proj.bias,
                         g=mlp.gate_proj.weight[ims].contiguous(), u=mlp.up_proj.weight[ims].contiguous(),
                         d=mlp.down_proj.weight[:, ims].contiguous())
            self.W.append(w)

    def allreduce(self, x):
        if self.dist is not None:
            self.dist.all_reduce(x, group=self.group)
        return x


def sparse_tp(sh, case, active, kv, timing=True, gate=None, first=5):
    """kv_executor.Reference.sparse with the layer weights of `sh` (any world size). `kv` = (KS, VS) stacked
    donor K/V for the upper blocks, already sliced to this rank's KV heads; gate=dict(vp=<probe V slice>, tau)."""
    import torch
    import torch.nn.functional as F
    from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb
    m = sh.m
    dev = m.device
    N = len(case["tokens"])
    L = len(m.model.layers)
    hd, groups = sh.hd, sh.groups
    mrows = torch.tensor(case["matched"], device=dev)
    pos_in_matched = torch.full((N,), -1, dtype=torch.long, device=dev)
    pos_in_matched[mrows] = torch.arange(len(case["matched"]), device=dev)
    ev = [torch.cuda.Event(enable_timing=True) for _ in range(6)] if (dev.type == "cuda" and timing) else None
    tw = [0.0] * 6

    def mark(i):
        if ev:
            ev[i].record()
        else:
            tw[i] = time.perf_counter()

    def qkv(l, h, c, s_):
        layer, w = m.model.layers[l], sh.W[l]
        at, n = layer.self_attn, h.shape[1]
        hn = layer.input_layernorm(h)
        q = at.q_norm(F.linear(hn, w["q"], w["qb"]).view(1, n, -1, hd)).transpose(1, 2)
        k = at.k_norm(F.linear(hn, w["k"], w["kb"]).view(1, n, -1, hd)).transpose(1, 2)
        v = F.linear(hn, w["v"], w["vb"]).view(1, n, -1, hd).transpose(1, 2)
        q, k = apply_rotary_pos_emb(q, k, c, s_)
        return at, q, k, v

    def finish(l, h, o):
        layer, w = m.model.layers[l], sh.W[l]
        a = sh.allreduce(F.linear(o.transpose(1, 2).reshape(1, h.shape[1], -1), w["o"]))
        if w["ob"] is not None:
            a = a + w["ob"]
        h = h + a
        hn = layer.post_attention_layernorm(h)
        x = F.linear(layer.mlp.act_fn(F.linear(hn, w["g"])) * F.linear(hn, w["u"]), w["d"])
        return h + sh.allreduce(x)

    with torch.inference_mode():
        mark(0)
        x = m.model.embed_tokens(torch.tensor([case["tokens"]], device=dev))
        cos, sin = m.model.rotary_emb(x, torch.arange(N, device=dev)[None])
        for l in range(first):                                               # probe blocks: every row
            at, q, k, v = qkv(l, x, cos, sin)
            if gate is not None and l == first - 1:
                probe = (at, q, k, v)
            o = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=at.scaling, enable_gqa=True)
            x = finish(l, x, o)
        mark(1)
        if gate is not None:                                                 # verifier, split over heads
            at, q, k, v = probe
            anc = torch.tensor(case["anchors"], device=dev)
            kk = k[0].float().repeat_interleave(groups, 0)
            sc = torch.einsum("had,hnd->han", q[0][:, anc].float(), kk) * at.scaling
            sc = sc.masked_fill(torch.arange(N, device=dev)[None, None, :] > anc[None, :, None], float("-inf"))
            att = sc.softmax(-1).mean(1)                                     # [H_rank, N]
            d_ = v[0][:, mrows].float() - gate["vp"].to(dev)                 # [KV_rank, n, d]
            nh_r = att.shape[0]
            ag = att[:, mrows].view(nh_r // groups, groups, -1).sum(1)
            s = sh.allreduce((ag * d_.abs().sum(-1)).sum(0) / sh.nh)          # same total on every rank
            keep = torch.ones(N, dtype=torch.bool, device=dev)
            keep[mrows] = s > gate["tau"]
            act = keep.nonzero().flatten()
            sw = mrows[~keep[mrows]] if kv is not None else mrows[:0]
        else:
            act = torch.tensor(active, device=dev)
            sw = None
            if kv is not None:
                keep = torch.zeros(N, dtype=torch.bool, device=dev)
                keep[act] = True
                sw = mrows[~keep[mrows]]
        mark(2)
        h = x[:, act]
        ca, sa = cos[:, act], sin[:, act]
        mask = torch.arange(N, device=dev)[None, :] <= act[:, None]
        if kv is not None:
            KS, VS = kv
            jj = pos_in_matched[sw]
            Kbuf = torch.empty((KS.shape[0], KS.shape[1], N, KS.shape[3]), dtype=x.dtype, device=dev)
            Vbuf = torch.empty_like(Kbuf)
            Kbuf[:, :, sw] = KS[:, :, jj].to(x.dtype)
            Vbuf[:, :, sw] = VS[:, :, jj].to(x.dtype)
        mark(3)
        for i, l in enumerate(range(first, L)):                              # upper blocks: active rows
            at, q, k, v = qkv(l, h, ca, sa)
            if kv is not None:
                Kbuf[i][:, act] = k[0]
                Vbuf[i][:, act] = v[0]
                K, V = Kbuf[i][None], Vbuf[i][None]
            else:
                K, V = k, v
            o = F.scaled_dot_product_attention(q, K, V, attn_mask=mask, scale=at.scaling, enable_gqa=True)
            h = finish(l, h, o)
        mark(4)
        logits = m.lm_head(m.model.norm(h[:, -1:]))[0, -1].float()
        mark(5)
        if ev:
            ev[5].synchronize()
            t = [ev[0].elapsed_time(ev[i]) for i in range(6)]
        else:
            t = [(tw[i] - tw[0]) * 1e3 for i in range(6)]
    n_act = int(act.numel())
    comp = dict(probe_ms=t[1] - t[0], gate_ms=t[2] - t[1], assembly_ms=t[3] - t[2], upper_ms=t[4] - t[3],
                head_ms=t[5] - t[4], sparse_ms=t[5] - t[0])
    return dict(logits=logits, n_active=n_act, act_sum=int(act.sum()), **comp)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--episodes", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lengths", default="512,1024,2048,4096")
    ap.add_argument("--per-length", type=int, default=8)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--device", default=None, help="cpu for the gloo test; default cuda:<local rank>")
    ap.add_argument("--time-budget", type=float, default=200, help="stop starting new episodes after this (s)")
    ap.add_argument("--no-tp1", action="store_true", help="skip the rank-0 TP=1 reference timing")
    a = ap.parse_args()

    import torch
    import torch.distributed as dist
    import kv_executor as kx
    rank, world, lrank = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1)), int(os.environ.get("LOCAL_RANK", 0))
    cuda = a.device != "cpu" and torch.cuda.is_available()
    dev = torch.device(f"cuda:{lrank}" if cuda else "cpu")
    if cuda:
        torch.cuda.set_device(dev)
    try:
        dist.init_process_group("nccl" if cuda else "gloo", **({"device_id": dev} if cuda else {}))
    except TypeError:                                          # older torch without device_id
        dist.init_process_group("nccl" if cuda else "gloo")
    kx.patch_qwen3()
    model, _ = kx.load_hf(a.model, dev, a.dtype)
    ref = kx.Reference(model, 5)
    sh2 = Shard(model, rank, world)
    sh1 = Shard(model, 0, 1) if rank == 0 and not a.no_tp1 else None
    gpu = torch.cuda.get_device_name(dev) if cuda else "cpu"
    want = {int(x) for x in a.lengths.split(",")}
    eps, cnt = [], {}
    for e in kx.read_episodes(a.episodes):
        L = int(e.get("passage_len", e.get("length")))
        if L in want and cnt.get(L, 0) < a.per_length:
            eps.append(e)
            cnt[L] = cnt.get(L, 0) + 1
    seen = {}
    for e in eps:                                              # interleave lengths so every length is reached early
        L = int(e.get("passage_len", e.get("length")))
        e["_k"] = (seen.get(L, 0), L)
        seen[L] = seen.get(L, 0) + 1
    eps.sort(key=lambda e: e["_k"])
    log(f"world {world} on {gpu}; {len(eps)} episodes {dict(sorted(cnt.items()))}; repeats {a.repeats}")

    def bcast_flag(v):
        t = torch.tensor([v], device=dev)
        dist.broadcast(t, 0)
        return int(t.item())

    rows, done, checks = [], 0, []
    for e in eps:
        if not bcast_flag(int(time.perf_counter() - T0 <= a.time_budget)):
            log(f"time budget reached after {done} episodes")
            break
        case = kx.episode_case(e)
        N, L = len(case["tokens"]), len(case["matched"])
        lg, _, _ = kx.prefill(model, case["tokens"])
        dense_ft = int(lg.argmax())
        kvd, vp = ref.donor_kv(case, "A")                      # full model, untimed
        s, _, _ = ref.gate(case, vp)
        order_rows = [t for _, t in sorted(zip(s, case["matched"]))]
        base_fresh = sorted(set(case["unmatched"]) | set(case["mandatory"]))
        KS, VS = kvd.stack
        kv_full = (KS, VS)
        kv_rank = (KS[:, sh2.kv_slice].contiguous(), VS[:, sh2.kv_slice].contiguous())
        vp_rank = vp[sh2.kv_slice].contiguous()
        half = set(order_rows[:L // 2])
        configs = [("dense", list(range(N)), False, None),
                   ("reuse_all", base_fresh, True, None),
                   ("reuse_half", sorted(set(base_fresh) | (set(case["matched"]) - half)), True, None),
                   ("gate_n42", None, True, TAU_N42)]
        base = dict(request=case["request"], family=case["family"], passage_len=L, n_tokens=N,
                    pass_rows_n42=sum(x <= TAU_N42 for x in s))
        logit2 = {}
        for name, act, use_kv, tau in configs:
            gk = dict(vp=vp_rank, tau=tau) if tau is not None else None
            sparse_tp(sh2, case, act, kv_rank if use_kv else None, gate=gk)          # warm-up
            for rep in range(a.repeats):
                if cuda:
                    torch.cuda.synchronize(dev)
                dist.barrier()
                r = sparse_tp(sh2, case, act, kv_rank if use_kv else None, gate=gk)
                agree = torch.tensor([r["n_active"], r["act_sum"]], device=dev)
                both = [torch.zeros_like(agree) for _ in range(world)]
                dist.all_gather(both, agree)
                same = int(all(bool((b == both[0]).all()) for b in both))
                logit2[name] = r["logits"]
                if rank == 0:
                    rows.append(dict(base, tp=world, config=name, repeat=rep, active_rows=r["n_active"], ranks_agree=same,
                                     first_token_matches_dense=int(int(r["logits"].argmax()) == dense_ft),
                                     **{c: round(r[c], 4) for c in COMPONENTS}))
        dist.barrier()
        if sh1 is not None:                                     # TP=1 reference, same code, rank 0 only
            for name, act, use_kv, tau in configs:
                gk = dict(vp=vp, tau=tau) if tau is not None else None
                sparse_tp(sh1, case, act, kv_full if use_kv else None, gate=gk)
                for rep in range(a.repeats):
                    if cuda:
                        torch.cuda.synchronize(dev)
                    r = sparse_tp(sh1, case, act, kv_full if use_kv else None, gate=gk)
                    d2 = (r["logits"] - logit2[name]).abs()
                    rows.append(dict(base, tp=1, config=name, repeat=rep, active_rows=r["n_active"], ranks_agree=1,
                                     first_token_matches_dense=int(int(r["logits"].argmax()) == dense_ft),
                                     **{c: round(r[c], 4) for c in COMPONENTS}))
                    if rep == 0:
                        checks.append(dict(request=case["request"], config=name, tp1_vs_tp2_max_abs_logit=float(d2.max()),
                                           same_argmax=int(int(r["logits"].argmax()) == int(logit2[name].argmax())),
                                           logit_scale=float(r["logits"].abs().max())))
        dist.barrier()
        done += 1
        if rank == 0:
            def med(tp, c):
                v = sorted(x["sparse_ms"] for x in rows if x["request"] == case["request"] and x["tp"] == tp and x["config"] == c)
                return round(v[len(v) // 2], 2) if v else None
            log(f"ep {done}: L={L} N={N} TP2 dense {med(world, 'dense')} reuse_all {med(world, 'reuse_all')} gate {med(world, 'gate_n42')} | "
                f"TP1 dense {med(1, 'dense')} reuse_all {med(1, 'reuse_all')} gate {med(1, 'gate_n42')} | "
                f"agree {min(x['ranks_agree'] for x in rows if x['request'] == case['request'])} "
                f"maxdiff {max((c['tp1_vs_tp2_max_abs_logit'] for c in checks if c['request'] == case['request']), default=None)}")
    if rank == 0 and rows:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        with open(a.out + ".csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        json.dump(dict(model=a.model, gpu=gpu, world=world, episodes=a.episodes, done=done, repeats=a.repeats, dtype=a.dtype,
                       executor="harness/kv_tp2.py sparse_tp (kv_executor.Reference.sparse split over ranks)",
                       checks=checks, slurm_job_id=os.environ.get("SLURM_JOB_ID"), step=os.environ.get("VTP_STEP"),
                       peak_mem_mb=torch.cuda.max_memory_allocated(dev) / 2**20 if cuda else None),
                  open(a.out + ".json", "w"), indent=2)
        log(f"wrote {a.out}.csv ({len(rows)} rows, {done} episodes)")
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
