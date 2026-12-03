#!/usr/bin/env python3
"""KV executor (workstream B): full-shape reference, forced masks and the stock LMCache smoke.

Conventions follow tests/fixtures/kv_handoff.json: zero-based rows and blocks, "layer 5" is
block 4 (the probe), blocks 5..L-1 are the upper layers where donor K/V may replace fresh K/V.
A row passes the gate when s <= tau (inclusive, as in the fixture).

Sub-commands
  selftest  CPU, tiny random Qwen3: all-fresh == dense, identical-donor null, causal keys, fixture masks
  ref       HF transformers (team venv): dense repeats -> BF16 tolerance, all-fresh vs dense,
            --sparse adds the packed executor (only active rows enter blocks >= first) with
            CUDA-event times for probe / upper blocks / head and its gap to the full-shape logits,
            forced masks for both fixture donors (or --gate for measured layer-5 masks),
            fresh K/V rows per upper block and the keys each fresh query attends to -> runs CSV + JSON
  e3        paired timing on frozen N42 episodes: packed all-fresh baseline, both donors' measured masks
            in alternating order and a same-donor null, CUDA-event component times per repeat
  smoke     stock LMCache in-process blending in vLLM (needs VENV=$STORE/venv-lmc and the
            vLLM patch in env/patches/): warm passages, new prefix, same passages again;
            records the rows that entered attention inside LMCBlender.process_qkv per layer

Full-shape reference: every row is computed in every block, and at blocks >= --first-swap-layer
the K/V of reused rows are overwritten with the donor's K/V (keys re-rotated to the target
position). Swap logic adapted from harness/kvreuse_probe.py (branch hengliao/p1-p3-routing-results).

Examples
  python harness/kv_executor.py selftest
  python harness/kv_executor.py ref --model Qwen/Qwen3-0.6B --fixture tests/fixtures/kv_handoff.json
  python harness/kv_executor.py ref --model "$MODEL" --case real --gate --tau 0.05
  bash scripts/nano5/steps.sh K0        (stock smoke, venv-lmc)
"""
import argparse
import csv
import hashlib
import json
import os
import socket
import sys
import time
from datetime import datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "results" / "kv" / "executor"
T0 = time.perf_counter()
FILLER = {"A": list(range(200, 260)), "B": list(range(300, 360))}


def log(msg):
    print(f"[kvexec {time.perf_counter() - T0:7.1f}s] {msg}", flush=True)


def pkg(name):
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def run_meta(extra=None):
    m = dict(
        created=datetime.now().isoformat(timespec="seconds"), host=socket.gethostname(),
        job_id=os.environ.get("SLURM_JOB_ID", "local"), step=os.environ.get("VTP_STEP", "adhoc"),
        git=os.environ.get("VTP_GIT", "unknown"), venv=os.environ.get("VENV", sys.prefix),
        python=sys.version.split()[0], argv=sys.argv[1:],
        versions={p: pkg(p) for p in ("torch", "transformers", "vllm", "lmcache", "lmcache_inprocess")},
    )
    if extra:
        m.update(extra)
    return m


def write_outputs(kind, rows, report, meta):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stem = f"{kind}_{datetime.now():%Y%m%d-%H%M%S}_{meta['job_id']}"
    if rows:
        fields = []
        for r in rows:
            fields += [k for k in r if k not in fields]
        with open(OUT_DIR / f"runs_{stem}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
    (OUT_DIR / f"runs_{stem}.meta.json").write_text(json.dumps(meta, indent=1, default=str))
    (OUT_DIR / f"{stem}.json").write_text(json.dumps(dict(meta=meta, report=report), indent=1, default=str))
    log(f"wrote {OUT_DIR}/runs_{stem}.csv, runs_{stem}.meta.json and {stem}.json")


# ------------------------------------------------------------------------------------------
# HF hooks: capture probe-block V and anchor attention, swap K/V rows, record attention weights
# ------------------------------------------------------------------------------------------
class H:
    swap = None          # {block: (idx LongTensor[n], K[kv,n,d], V[kv,n,d])}, prefill only
    capture_layer = None
    anchors = None
    captured = {}
    record = None        # {block: [query positions]} -> max-over-heads attention rows in H.attn
    attn = {}


def patch_qwen3():
    import torch
    from transformers.models.qwen3 import modeling_qwen3 as mq
    if getattr(mq.Qwen3Attention, "_kvexec_patched", False):
        return

    def forward(self, hidden_states, position_embeddings, attention_mask, past_key_values=None, **kw):
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)
        q = self.q_norm(self.q_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        k = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        v = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        cos, sin = position_embeddings
        q, k = mq.apply_rotary_pos_emb(q, k, cos, sin)
        prefill = hidden_states.shape[1] > 1
        if prefill and H.swap and self.layer_idx in H.swap:
            idx, ks, vs = H.swap[self.layer_idx]
            k, v = k.clone(), v.clone()
            k[0, :, idx, :] = ks.to(k.dtype)
            v[0, :, idx, :] = vs.to(v.dtype)
        if past_key_values is not None:
            k, v = past_key_values.update(k, v, self.layer_idx)
        fn = mq.ALL_ATTENTION_FUNCTIONS.get_interface(self.config._attn_implementation,
                                                      mq.eager_attention_forward)
        out, w = fn(self, q, k, v, attention_mask, dropout=0.0, scaling=self.scaling,
                    sliding_window=self.sliding_window, **kw)
        if prefill and w is not None:
            if H.capture_layer == self.layer_idx:
                anc = torch.tensor(H.anchors, device=w.device)
                H.captured = dict(v=v[0].detach().float(), att=w[0][:, anc, :].float().mean(1).detach())
            if H.record and self.layer_idx in H.record:
                pos = torch.tensor(H.record[self.layer_idx], device=w.device)
                H.attn[self.layer_idx] = w[0][:, pos, :].float().amax(0).detach().cpu()   # [nq, N]
        out = out.reshape(*input_shape, -1).contiguous()
        return self.o_proj(out), w

    mq.Qwen3Attention.forward = forward
    mq.Qwen3Attention._kvexec_patched = True


def rerotate(model, k, delta):
    """k [kv, n, d] rotated for source positions; delta [n] = target - source. Per-row shifts."""
    import torch
    rot = model.model.rotary_emb
    inv = rot.inv_freq.to(k.device).float()
    ang = delta.to(k.device).float()[:, None] * inv[None, :]
    emb = torch.cat([ang, ang], -1)
    scale = getattr(rot, "attention_scaling", 1.0)
    cos, sin = emb.cos() * scale, emb.sin() * scale
    kf = k.float()
    half = kf.shape[-1] // 2
    rh = torch.cat([-kf[..., half:], kf[..., :half]], -1)
    return (kf * cos + rh * sin).to(k.dtype)


def layer_kv(cache, layer):
    if hasattr(cache, "layers"):
        return cache.layers[layer].keys, cache.layers[layer].values
    return cache.key_cache[layer], cache.value_cache[layer]


def prefill(model, ids, use_cache=True):
    """Returns (last-row logits fp32, cache, ms)."""
    import torch
    from transformers import DynamicCache
    dev = model.device
    cache = None
    if use_cache:
        try:
            cache = DynamicCache(config=model.config)
        except TypeError:          # older transformers
            cache = DynamicCache()
    x = torch.tensor([ids], device=dev)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    t = time.perf_counter()
    with torch.inference_mode():
        out = model(input_ids=x, past_key_values=cache, use_cache=use_cache)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    return out.logits[0, -1].float(), cache, (time.perf_counter() - t) * 1e3


def greedy_after(model, cache, first, n_new, eos):
    import torch
    out, t = [first], first
    with torch.inference_mode():
        for _ in range(n_new - 1):
            if t in eos:
                break
            logits = model(input_ids=torch.tensor([[t]], device=model.device),
                           past_key_values=cache, use_cache=True).logits[0, -1]
            t = int(logits.argmax())
            out.append(t)
    return out


# ------------------------------------------------------------------------------------------
# cases: the handoff fixture, or a short real-text case with two dense-origin donors
# ------------------------------------------------------------------------------------------
def fixture_case(path):
    """Fixture tokens with two donors built so that source_rows hold the target's matched tokens
    after different filler prefixes (A-03 and B-09 are distinct dense-origin copies)."""
    fx = json.loads(Path(path).read_text())
    req = fx["request"]
    T, matched = req["token_ids"], req["matched_positions"]
    donors = {}
    for w in ("A", "B"):
        pd = fx["pre_dispatch"][w]
        src = pd["source_rows"]
        toks = [FILLER[w][k % len(FILLER[w])] for k in range(max(src) + 1)]
        for t, s in zip(matched, src):
            toks[s] = T[t]
        donors[w] = dict(generation=pd["generation"], tokens=toks, map=dict(zip(matched, src)))
    return dict(
        request=req["id"], tokens=T, matched=matched, unmatched=req["unmatched"],
        mandatory=req["mandatory_fresh"], anchors=req["anchor_positions"], donors=donors,
        tau=fx["sealed_offline_outcomes"]["tau"],
        expected={w: fx["expected"][w]["actual_active_upper_rows"] for w in ("A", "B")},
        source=f"fixture:{path}")


REAL = dict(
    passage=("The Mekong River rises on the Tibetan Plateau and flows about 4,900 kilometres through "
             "China, Myanmar, Laos, Thailand, Cambodia and Vietnam before reaching the South China Sea. "
             "Its delta in southern Vietnam supports one of the most productive rice-growing regions in Asia."),
    prefix=dict(
        A="Notes on European rivers: the Danube crosses ten countries and ends in the Black Sea.",
        B="Background reading for a geography quiz about deserts, mountains and coastal climates.",
        Z="Answer the question using the documents below. Be brief."),
    question="Into which sea does the Mekong River flow?")


def real_case(tok):
    """[X][P] on A, [Y][P] on B, target [Z][P][question]. Token equality of P is checked."""
    def enc(s):
        return tok.encode(s, add_special_tokens=False)
    sys_ids = enc("<|im_start|>user\n")
    tail = enc("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
    P = enc("\n\n" + REAL["passage"])
    donors = {}
    for w, gen in (("A", "A-real"), ("B", "B-real")):
        head = sys_ids + enc(REAL["prefix"][w])
        donors[w] = dict(generation=gen, tokens=head + P, start=len(head))
    head = sys_ids + enc(REAL["prefix"]["Z"])
    q = enc("\n\nQuestion: " + REAL["question"])
    tokens = head + P + q + tail
    p0 = len(head)
    matched = list(range(p0, p0 + len(P)))
    for d in donors.values():
        assert d["tokens"][d["start"]:d["start"] + len(P)] == tokens[p0:p0 + len(P)], "passage tokens differ"
        d["map"] = {t: d["start"] + (t - p0) for t in matched}
    qpos = list(range(p0 + len(P), p0 + len(P) + len(q)))
    anchors = qpos[-32:]
    mandatory = sorted(set(anchors) | {len(tokens) - 1})
    unmatched = [i for i in range(len(tokens)) if i not in set(matched) and i not in set(mandatory)]
    return dict(request="real-mekong", tokens=tokens, matched=matched, unmatched=unmatched,
                mandatory=mandatory, anchors=anchors, donors=donors, tau=None, expected=None,
                source="builtin:real")


# ------------------------------------------------------------------------------------------
# the executor reference
# ------------------------------------------------------------------------------------------
class DonorKV(dict):
    """{block: (K, V)} for the matched rows, plus .stack = (K, V) stacked over upper blocks."""
    stack = None


class Reference:
    def __init__(self, model, first_swap):
        cfg = model.config
        self.m = model
        self.L = cfg.num_hidden_layers
        self.first = first_swap
        self.probe = first_swap - 1
        self.groups = cfg.num_attention_heads // cfg.num_key_value_heads
        if not 1 <= first_swap < self.L:
            raise SystemExit(f"--first-swap-layer must be in 1..{self.L - 1}")

    def donor_kv(self, case, w):
        """Dense prefill of the donor; returns ({block: (K, V)} for its matched source rows with keys
        re-rotated to the target positions, the donor's probe-block V on those rows)."""
        import torch
        d = case["donors"][w]
        _, cache, _ = prefill(self.m, d["tokens"])
        tgt = torch.tensor(case["matched"])
        src = torch.tensor([d["map"][t] for t in case["matched"]])
        kv = {}
        for l in range(self.first, self.L):
            K, V = layer_kv(cache, l)
            s = src.to(K.device)
            kv[l] = (rerotate(self.m, K[0][:, s, :], tgt - src), V[0][:, s, :])
        _, Vp = layer_kv(cache, self.probe)
        kv = DonorKV(kv)
        kv.stack = (torch.stack([kv[l][0] for l in range(self.first, self.L)]),
                    torch.stack([kv[l][1] for l in range(self.first, self.L)]))     # [L_up, kv, n, d]
        return kv, Vp[0][:, src.to(Vp.device), :].float()

    def run(self, case, active, kv, record_keys=True):
        """Full-shape forward: matched rows not in `active` take donor K/V at blocks >= first."""
        import torch
        N = len(case["tokens"])
        active = set(active)
        swap_rows = [t for t in case["matched"] if t not in active] if kv is not None else []
        pos = {t: j for j, t in enumerate(case["matched"])}
        H.swap = None
        if swap_rows:
            j = torch.tensor([pos[t] for t in swap_rows])
            idx = torch.tensor(swap_rows, device=self.m.device)
            H.swap = {l: (idx, K[:, j.to(K.device), :], V[:, j.to(V.device), :]) for l, (K, V) in kv.items()}
        fresh = [i for i in range(N) if i not in set(swap_rows)]
        H.record = {l: fresh for l in range(self.first, self.L)} if record_keys else None
        H.attn = {}
        logits, cache, ms = prefill(self.m, case["tokens"])
        H.swap = None
        per_layer, causal_ok, keys = {}, True, {}
        for l in range(self.first, self.L):
            per_layer[l] = len(fresh)
            if record_keys and l in H.attn:
                a = H.attn[l]
                for r, qp in enumerate(fresh):
                    vis = (a[r] > 0).nonzero().flatten().tolist()
                    if any(k > qp for k in vis):
                        causal_ok = False
                    if l == self.first:
                        keys[qp] = vis
        H.record, H.attn = None, {}
        return dict(logits=logits, cache=cache, ms=ms, fresh=fresh, swapped=swap_rows,
                    per_layer=per_layer, causal_ok=causal_ok, keys_first_layer=keys)

    def gate(self, case, vp_donor):
        """Measured probe-block scores for one donor on the matched rows (KVShare-style, s <= tau)."""
        import torch
        H.capture_layer, H.anchors = self.probe, case["anchors"]
        prefill(self.m, case["tokens"], use_cache=False)
        H.capture_layer = None
        v_t, att = H.captured["v"], H.captured["att"]                       # [kv,N,d], [H,N]
        rows = torch.tensor(case["matched"], device=v_t.device)
        d = v_t[:, rows, :] - vp_donor.to(v_t.device)
        l1 = d.abs().sum(-1)                                                  # [kv, n]
        nh = att.shape[0]
        ag = att[:, rows].view(nh // self.groups, self.groups, -1).sum(1)     # query head h -> kv head h // groups
        s = (ag * l1).sum(0) / nh
        e = (d * d).mean(-1).mean(0)
        mad = d.abs().mean(-1).mean(0)
        return s.cpu().tolist(), e.cpu().tolist(), mad.cpu().tolist()


    def sparse(self, case, active, kv, timing=True, gate=None):
        """Packed executor. Blocks < first compute every row. Then the active rows are gathered once
        (packed hidden states), the reused rows' donor K/V are placed into per-block K/V buffers once
        (assembly), and blocks >= first compute only the active rows (QKV, MLP), write their fresh K/V
        into the buffers and attend over all N keys. CUDA events time probe, assembly, upper and head.
        gate=dict(vp=<donor probe-block V on matched rows>, tau=...) runs the verifier inside the timed
        path: anchor attention and V deviation at the probe block, s <= tau decides the active rows on
        the GPU, and the per-row (s, e) feedback is copied to the host (gate_ms, feedback_ms)."""
        import torch
        import torch.nn.functional as F
        from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb
        m, dev = self.m, self.m.device
        N = len(case["tokens"])
        matched = set(case["matched"])
        if gate is None:
            active = sorted(set(active) | {t for t in range(N) if t not in matched}) if kv is not None else list(range(N))
            swap = [t for t in case["matched"] if t not in set(active)] if kv is not None else []
            if N - 1 not in active:
                raise ValueError("the final prompt row must stay active")
        ev = [torch.cuda.Event(enable_timing=True) for _ in range(7)] if (dev.type == "cuda" and timing) else None
        # Record on this model's device stream. A bare Event.record() uses the *current* device's stream,
        # which is cuda:0 in a two-GPU process, so cuda:1 work would be timed by cuda:0's (idle) stream.
        cs = torch.cuda.current_stream(dev) if ev else None
        feedback = None
        rows_in = {}

        def qkv(layer, h, c, s_):
            at = layer.self_attn
            n, hd = h.shape[1], at.head_dim
            hn = layer.input_layernorm(h)
            q = at.q_norm(at.q_proj(hn).view(1, n, -1, hd)).transpose(1, 2)
            k = at.k_norm(at.k_proj(hn).view(1, n, -1, hd)).transpose(1, 2)
            v = at.v_proj(hn).view(1, n, -1, hd).transpose(1, 2)
            q, k = apply_rotary_pos_emb(q, k, c, s_)
            return at, q, k, v

        def finish(layer, at, h, o):
            h = h + at.o_proj(o.transpose(1, 2).reshape(1, h.shape[1], -1))
            return h + layer.mlp(layer.post_attention_layernorm(h))

        with torch.inference_mode():
            if ev:
                ev[0].record(cs)
            x = m.model.embed_tokens(torch.tensor([case["tokens"]], device=dev))
            cos, sin = m.model.rotary_emb(x, torch.arange(N, device=dev)[None])
            layers = m.model.layers
            for l in range(self.first):                                          # probe blocks: every row
                rows_in[l] = N
                at, q, k, v = qkv(layers[l], x, cos, sin)
                if gate is not None and l == self.probe:
                    probe_qkv = (at, q, k, v)
                o = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=at.scaling, enable_gqa=True)
                x = finish(layers[l], at, x, o)
            if ev:
                ev[1].record(cs)
            if gate is not None:                                                 # verifier on the GPU
                at, q, k, v = probe_qkv
                anc = torch.tensor(case["anchors"], device=dev)
                mrows = torch.tensor(case["matched"], device=dev)
                kk = k[0].float().repeat_interleave(self.groups, 0)              # [H, N, d]
                sc = torch.einsum("had,hnd->han", q[0][:, anc].float(), kk) * at.scaling
                sc = sc.masked_fill(torch.arange(N, device=dev)[None, None, :] > anc[None, :, None], float("-inf"))
                att = sc.softmax(-1).mean(1)                                     # [H, N], mean over anchors
                d_ = v[0][:, mrows].float() - gate["vp"].to(dev)                 # [kv, n, d]
                nh = att.shape[0]
                ag = att[:, mrows].view(nh // self.groups, self.groups, -1).sum(1)
                s_gpu = (ag * d_.abs().sum(-1)).sum(0) / nh
                e_gpu = (d_ * d_).mean(-1).mean(0)
                keep = torch.ones(N, dtype=torch.bool, device=dev)
                keep[mrows] = s_gpu > gate["tau"]                                # failing rows stay active
                if gate.get("pad"):                                              # shape-aware padding
                    need = (-int(keep.sum())) % gate["pad"]
                    reused = (~keep[mrows]).nonzero().flatten()
                    need = min(need, reused.numel())
                    if need:                                                     # recompute the rows closest to tau
                        keep[mrows[reused[s_gpu[reused].topk(need).indices]]] = True
                act = keep.nonzero().flatten()
                if ev:
                    ev[2].record(cs)
                feedback = torch.stack([s_gpu, e_gpu]).cpu()                     # compact per-row (s, e) to host
                if ev:
                    ev[3].record(cs)
                has_swap = kv is not None and act.numel() < N                    # shape known after nonzero
            else:
                if ev:
                    ev[2].record(cs)
                    ev[3].record(cs)
                act = torch.tensor(active, device=dev)                           # assembly
                has_swap = bool(swap)
            h = x[:, act]
            ca, sa = cos[:, act], sin[:, act]
            mask = torch.arange(N, device=dev)[None, :] <= act[:, None]
            if has_swap:
                # Place every matched row's donor K/V; the upper blocks overwrite the active rows with
                # fresh K/V, so no per-row index list (and no host sync) is needed here.
                KS, VS = kv.stack
                mr = torch.tensor(case["matched"], device=dev)
                Kbuf = torch.empty((KS.shape[0], KS.shape[1], N, KS.shape[3]), dtype=x.dtype, device=dev)
                Vbuf = torch.empty_like(Kbuf)
                Kbuf[:, :, mr] = KS.to(x.dtype)
                Vbuf[:, :, mr] = VS.to(x.dtype)
            if ev:
                ev[4].record(cs)
            for i, l in enumerate(range(self.first, self.L)):                    # upper blocks: active rows
                rows_in[l] = h.shape[1]
                at, q, k, v = qkv(layers[l], h, ca, sa)
                if has_swap:
                    Kbuf[i][:, act] = k[0]
                    Vbuf[i][:, act] = v[0]
                    K, V = Kbuf[i][None], Vbuf[i][None]
                else:
                    K, V = k, v
                o = F.scaled_dot_product_attention(q, K, V, attn_mask=mask, scale=at.scaling, enable_gqa=True)
                h = finish(layers[l], at, h, o)
            if ev:
                ev[5].record(cs)
            logits = m.lm_head(m.model.norm(h[:, -1:]))[0, -1].float()
            if ev:
                ev[6].record(cs)
                ev[6].synchronize()
        t = dict(probe_ms=ev[0].elapsed_time(ev[1]), gate_ms=ev[1].elapsed_time(ev[2]),
                 feedback_ms=ev[2].elapsed_time(ev[3]), assembly_ms=ev[3].elapsed_time(ev[4]),
                 upper_ms=ev[4].elapsed_time(ev[5]), head_ms=ev[5].elapsed_time(ev[6]),
                 sparse_ms=ev[0].elapsed_time(ev[6])) if ev else {}
        if gate is not None:                                                     # host lists, after timing
            kh = keep.cpu()
            active = kh.nonzero().flatten().tolist()
            swap = [t for t in case["matched"] if not bool(kh[t])] if kv is not None else []
        return dict(logits=logits, active=active, swapped=swap, rows_in=rows_in, feedback=feedback, **t)


def load_hf(path, device, dtype):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    kw = dict(attn_implementation="eager")
    try:
        m = AutoModelForCausalLM.from_pretrained(path, dtype=getattr(torch, dtype), **kw)
    except TypeError:              # older transformers
        m = AutoModelForCausalLM.from_pretrained(path, torch_dtype=getattr(torch, dtype), **kw)
    m = m.to(device)
    m.eval()
    return m, AutoTokenizer.from_pretrained(path)


def cmd_ref(a):
    import torch
    patch_qwen3()
    dev = torch.device(a.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model, tok = load_hf(a.model, dev, a.dtype)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    case = fixture_case(a.fixture) if a.case == "fixture" else real_case(tok)
    tau = a.tau if a.tau is not None else case["tau"]
    ref = Reference(model, a.first_swap_layer)
    eos = {tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")}
    gpu = torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu"
    meta = run_meta(dict(model=a.model, device=str(dev), gpu=gpu, case=case["source"], request=case["request"],
                         first_swap_layer=a.first_swap_layer, probe_block=ref.probe, tau=tau,
                         n_tokens=len(case["tokens"]), executor="full-shape reference (HF eager)"))
    log(f"case {case['request']}: {len(case['tokens'])} tokens, {len(case['matched'])} matched, {a.model} on {dev}")
    report = dict(case={k: case[k] for k in ("request", "matched", "unmatched", "mandatory", "anchors")},
                  note="full-shape reference: every row is computed in every block; fresh_kv_rows_per_block "
                       "counts rows whose K/V stay fresh at blocks >= first_swap_layer (no sparse timing)")
    base = dict(run_id=f"{meta['job_id']}-{meta['created']}", request=case["request"], physical_device=gpu)
    rows = []

    # 1. dense repeats -> BF16 repeatability
    dense = []
    for r in range(a.repeats):
        lg, _, ms = prefill(model, case["tokens"])
        dense.append(lg)
        rows.append(dict(base, mode="dense", repeat=r, order=0, prefill_ms=round(ms, 3),
                         first_token=int(lg.argmax()), status="ok"))
    tol = max(float((d - dense[0]).abs().max()) for d in dense)
    report["bf16_repeat_max_abs_logit_diff"] = tol
    first_dense = int(dense[0].argmax())
    _, cache, _ = prefill(model, case["tokens"])
    report["dense_answer"] = tok.decode(greedy_after(model, cache, first_dense, a.new_tokens, eos))
    log(f"dense repeat tolerance {tol:.3g}; answer {report['dense_answer']!r}")

    # 2. all rows fresh through the executor path
    res = ref.run(case, active=range(len(case["tokens"])), kv=None)
    err = float((res["logits"] - dense[0]).abs().max())
    report["all_fresh_max_abs_logit_err"] = err
    report["all_fresh_ok"] = err <= tol
    rows.append(dict(base, mode="all_fresh", repeat=0, order=0, prefill_ms=round(res["ms"], 3),
                     first_token=int(res["logits"].argmax()), max_abs_logit_err_vs_dense=err,
                     bf16_tol=tol, causal_ok=res["causal_ok"], status="ok" if err <= tol else "FAIL"))
    log(f"all-fresh vs dense: max |dlogit| {err:.3g} (tolerance {tol:.3g})")

    # 2b. packed path with every row fresh: cross-kernel noise floor and the dense timing baseline
    sparse_tol = a.sparse_tol
    if a.sparse:
        ref.sparse(case, range(len(case["tokens"])), None)              # warm-up
        spd = ref.sparse(case, range(len(case["tokens"])), None)
        noise = float((spd["logits"] - dense[0]).abs().max())
        sparse_tol = max(a.sparse_tol, a.noise_mult * noise)
        report.update(sparse_all_fresh_vs_dense=noise, sparse_tol_used=sparse_tol)
        rows.append(dict(base, mode="sparse_all_fresh", repeat=0, order=0,
                         sparse_ms=round(spd.get("sparse_ms", float("nan")), 3),
                         probe_ms=round(spd.get("probe_ms", float("nan")), 3),
                         upper_ms=round(spd.get("upper_ms", float("nan")), 3),
                         head_ms=round(spd.get("head_ms", float("nan")), 3),
                         first_token=int(spd["logits"].argmax()), max_abs_logit_err_vs_dense=noise,
                         status="ok" if int(spd["logits"].argmax()) == first_dense else "SPARSE_MISMATCH"))
        log(f"packed all-fresh vs dense: max |dlogit| {noise:.3g} (same math, different kernels); "
            f"sparse tolerance {sparse_tol:.3g}; {spd.get('sparse_ms', float('nan')):.1f} ms "
            f"(probe {spd.get('probe_ms', float('nan')):.1f}, upper {spd.get('upper_ms', float('nan')):.1f})")

    # 3. both donors: forced masks and/or measured gate masks; order alternates per pair
    donors = {w: ref.donor_kv(case, w) for w in ("A", "B")}
    report["workers"] = {}
    for rep in range(a.pairs):
        for o, w in enumerate(("A", "B") if rep % 2 == 0 else ("B", "A")):
            kv, vp = donors[w]
            gen = case["donors"][w]["generation"]
            modes = []
            if a.gate:
                s, e, mad = ref.gate(case, vp)
                fail = [t for t, si in zip(case["matched"], s) if not si <= tau]
                act = sorted(set(case["unmatched"]) | set(case["mandatory"]) | set(fail))
                modes.append(("gate", act, dict(s=s, e=e, mean_abs_drift=mad,
                                                pass_bits=[int(si <= tau) for si in s])))
            want = a.active.get(w) or (case["expected"] or {}).get(w)
            if want is not None:
                modes.append(("forced", sorted(set(want) | set(case["mandatory"]) | set(case["unmatched"])), {}))
            for mode, act, extra in modes:
                res = ref.run(case, act, kv)
                err = float((res["logits"] - dense[0]).abs().max())
                ft = int(res["logits"].argmax())
                ans = tok.decode(greedy_after(model, res["cache"], ft, a.new_tokens, eos))
                status = "ok"
                if not res["causal_ok"]:
                    status = "CAUSAL_FAIL"
                elif mode == "forced" and res["fresh"] != act:
                    status = "MASK_MISMATCH"
                sp = {}
                if a.sparse:
                    ref.sparse(case, act, kv)                       # warm the packed shapes once
                    spr = ref.sparse(case, act, kv)
                    sp_err = float((spr["logits"] - res["logits"]).abs().max())
                    upper_rows = sorted({n for l, n in spr["rows_in"].items() if l >= ref.first})
                    sp = dict(sparse_ms=round(spr.get("sparse_ms", float("nan")), 3),
                              probe_ms=round(spr.get("probe_ms", float("nan")), 3),
                              assembly_ms=round(spr.get("assembly_ms", float("nan")), 3),
                              upper_ms=round(spr.get("upper_ms", float("nan")), 3),
                              head_ms=round(spr.get("head_ms", float("nan")), 3),
                              sparse_rows_per_upper_block=json.dumps(upper_rows),
                              sparse_first_token=int(spr["logits"].argmax()),
                              sparse_vs_full_max_abs_logit_err=sp_err)
                    if status == "ok" and (sp["sparse_first_token"] != ft or sp_err > sparse_tol
                                           or upper_rows != [len(res["fresh"])]):
                        status = "SPARSE_MISMATCH"
                rows.append(dict(base, mode=mode, worker=w, generation=gen, logical_donor=gen, repeat=rep,
                                 order=o, mask_ref=json.dumps(act), fresh_rows=len(res["fresh"]),
                                 fresh_kv_rows_per_block=json.dumps(sorted(set(res["per_layer"].values()))),
                                 prefill_ms=round(res["ms"], 3), first_token=ft, answer=ans,
                                 max_abs_logit_err_vs_dense=err, bf16_tol=tol, causal_ok=res["causal_ok"],
                                 **sp, status=status))
                if rep == 0:
                    info = dict(generation=gen, fresh_positions=res["fresh"], swapped_rows=res["swapped"],
                                fresh_kv_rows_per_block={str(k): v for k, v in res["per_layer"].items()},
                                visible_keys_first_upper_block={str(k): v for k, v in res["keys_first_layer"].items()},
                                causal_ok=res["causal_ok"], logit_err_vs_dense=err, answer=ans, **sp, **extra)
                    if case["expected"] and mode == "forced":
                        info["matches_fixture"] = res["fresh"] == sorted(case["expected"][w])
                    report["workers"].setdefault(w, {})[mode] = info
                    shown = res["fresh"] if len(res["fresh"]) <= 16 else f"{len(res['fresh'])} rows"
                    fx = f" fixture match {info['matches_fixture']}" if "matches_fixture" in info else ""
                    spx = (f"; sparse rows/upper block {sp['sparse_rows_per_upper_block']}, "
                           f"sparse-vs-full {sp['sparse_vs_full_max_abs_logit_err']:.3g}, "
                           f"{sp['sparse_ms']} ms (probe {sp['probe_ms']}, upper {sp['upper_ms']})") if sp else ""
                    log(f"{w} {gen} {mode}: fresh {shown}{fx}; causal {res['causal_ok']}; "
                        f"err {err:.3g}{spx}; answer {ans!r}")
    if dev.type == "cuda":
        report["peak_mem_mb"] = torch.cuda.max_memory_allocated(dev) / 2**20
    write_outputs(f"ref-{case['request']}", rows, report, meta)
    return 0 if report["all_fresh_ok"] and all(r["status"] == "ok" for r in rows) else 1


# ------------------------------------------------------------------------------------------
# CPU selftest on a tiny random Qwen3 (no download, no GPU)
# ------------------------------------------------------------------------------------------
def cmd_selftest(a):
    import torch
    from transformers import Qwen3Config, Qwen3ForCausalLM
    patch_qwen3()
    torch.manual_seed(0)
    cfg = Qwen3Config(vocab_size=512, hidden_size=64, intermediate_size=128, num_hidden_layers=8,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=256)
    cfg._attn_implementation = "eager"
    m = Qwen3ForCausalLM(cfg).float().eval()
    ref = Reference(m, 5)
    case = fixture_case(a.fixture)
    fails = []

    def check(name, cond, detail=""):
        print(f"  {'PASS' if cond else 'FAIL'}  {name} {detail}")
        if not cond:
            fails.append(name)

    dense, _, _ = prefill(m, case["tokens"])
    res = ref.run(case, range(8), kv=None)
    check("all-fresh equals dense", float((res["logits"] - dense).abs().max()) == 0.0)
    for w in ("A", "B"):
        kv, _ = ref.donor_kv(case, w)
        res = ref.run(case, case["expected"][w], kv)
        check(f"{w}: fresh rows", res["fresh"] == case["expected"][w], res["fresh"])
        check(f"{w}: per-block count", set(res["per_layer"].values()) == {len(case["expected"][w])})
        check(f"{w}: causal", res["causal_ok"])
        check(f"{w}: query 2 sees keys 0-2", res["keys_first_layer"].get(2) == [0, 1, 2], res["keys_first_layer"].get(2))
        check(f"{w}: final row 7 stays fresh", 7 in res["fresh"])
        check(f"{w}: donor changes logits", float((res["logits"] - dense).abs().max()) > 0)
    # identical-donor null: donor = target tokens at the same positions -> donor K/V == fresh K/V
    same = dict(case, donors={"S": dict(generation="S", tokens=list(case["tokens"]),
                                        map={t: t for t in case["matched"]})})
    kv, _ = ref.donor_kv(same, "S")
    res = ref.run(same, case["mandatory"] + case["unmatched"], kv)
    check("identical donor reproduces dense", float((res["logits"] - dense).abs().max()) < 1e-4)
    # RoPE re-rotation: shifting by d1 then d2 equals shifting by d1 + d2; a zero shift is identity
    k = torch.randn(2, 5, 16)
    d1, d2 = torch.tensor([3, -1, 0, 7, 2]), torch.tensor([-3, 4, 5, 1, 0])
    check("re-rotation composes",
          float((rerotate(m, rerotate(m, k, d1), d2) - rerotate(m, k, d1 + d2)).abs().max()) < 1e-4)
    check("zero shift is identity", float((rerotate(m, k, torch.zeros(5, dtype=torch.long)) - k).abs().max()) < 1e-6)
    s, e, mad = ref.gate(case, ref.donor_kv(case, "A")[1])
    check("gate: one score per matched row", len(s) == len(case["matched"]) == len(e) == len(mad))
    s0, _, _ = ref.gate(same, ref.donor_kv(same, "S")[1])
    check("gate: identical donor scores zero", max(abs(x) for x in s0) < 1e-5)
    # packed sparse executor == full-shape reference under the same mask
    spd = ref.sparse(case, range(8), None, timing=False)
    check("sparse all-fresh equals dense", float((spd["logits"] - dense).abs().max()) < 1e-4)
    for w in ("A", "B"):
        kv, _ = ref.donor_kv(case, w)
        full = ref.run(case, case["expected"][w], kv)
        spr = ref.sparse(case, case["expected"][w], kv, timing=False)
        upper = {n for l, n in spr["rows_in"].items() if l >= 5}
        check(f"{w}: sparse rows entering blocks 5-7", upper == {len(case["expected"][w])}, sorted(upper))
        check(f"{w}: sparse equals full-shape", float((spr["logits"] - full["logits"]).abs().max()) < 1e-4)
        kv, vp = ref.donor_kv(case, w)
        s_hf, _, _ = ref.gate(case, vp)
        ss = sorted(s_hf)
        tau = (ss[len(ss) // 2 - 1] + ss[len(ss) // 2]) / 2               # between two scores: no ties
        want = sorted(set(case["unmatched"]) | set(case["mandatory"]) |
                      {t for t, si in zip(case["matched"], s_hf) if not si <= tau})
        gp = ref.sparse(case, None, kv, timing=False, gate=dict(vp=vp, tau=tau))
        check(f"{w}: in-path gate mask equals HF gate mask", gp["active"] == want, (gp["active"], want))
        check(f"{w}: feedback has (s, e) per matched row", tuple(gp["feedback"].shape) == (2, len(case["matched"])))
        pp = ref.sparse(case, None, kv, timing=False, gate=dict(vp=vp, tau=tau, pad=4))
        extra = sorted(set(pp["active"]) - set(want))
        reused = [t for t in case["matched"] if t not in set(want)]
        near = sorted(reused, key=lambda t: -s_hf[case["matched"].index(t)])[:len(extra)]
        check(f"{w}: padding rounds up with the reused rows nearest tau",
              set(want) <= set(pp["active"]) and (len(pp["active"]) % 4 == 0 or not set(reused) - set(pp["active"]))
              and sorted(near) == extra, (pp["active"], want))
    # no matched rows at all: the executor must fall back to computing every row
    nomatch = dict(case, matched=[], unmatched=[t for t in range(8) if t not in case["mandatory"]])
    kvA, _ = ref.donor_kv(case, "A")
    z = ref.sparse(nomatch, [7], kvA, timing=False)
    check("zero matches: every row computed", set(z["rows_in"].values()) == {8})
    print("selftest", ("FAILED: " + ", ".join(fails)) if fails else "OK")
    return 1 if fails else 0


# ------------------------------------------------------------------------------------------
# stock LMCache in-process blending smoke (vLLM)
# ------------------------------------------------------------------------------------------
SMOKE_PASSAGES = [
    "The Mekong River rises on the Tibetan Plateau and flows through six countries before it reaches the "
    "South China Sea. Its delta in southern Vietnam is one of the most productive rice regions in Asia. ",
    "Mount Kilimanjaro in Tanzania is a dormant volcano with three cones: Kibo, Mawenzi and Shira. "
    "Its glaciers have shrunk by more than eighty percent since the early twentieth century. ",
    "The Atacama Desert in northern Chile is among the driest places on Earth. Some weather stations "
    "there have never recorded rain, and the clear skies attract large astronomical observatories. ",
]


def cmd_smoke(a):
    os.environ.update({
        "LMCACHE_CHUNK_SIZE": "256", "LMCACHE_ENABLE_BLENDING": "True",
        "LMCACHE_BLEND_SPECIAL_STR": a.sep, "LMCACHE_USE_LAYERWISE": "True",
        "LMCACHE_BLEND_CHECK_LAYERS": str(a.check_layer), "LMCACHE_BLEND_RECOMPUTE_RATIOS": str(a.ratio),
        "LMCACHE_LOCAL_CPU": "True", "LMCACHE_MAX_LOCAL_CPU_SIZE": "5",
        # keep the engine in this process so the blender instrumentation below sees the worker
        "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
    })
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.config import KVTransferConfig

    trace = []
    try:
        from lmcache.inprocess.v1.compute.blend.blender import LMCBlender
        orig_qkv, orig_blend = LMCBlender.process_qkv, LMCBlender.blend_layer

        def process_qkv(self, *args, **kw):
            q = args[0] if args else kw["q"]
            layer_id = kw["layer_id"] if "layer_id" in kw else args[4]
            n_in = int(q.shape[0])
            out = orig_qkv(self, *args, **kw)
            trace.append(dict(event="layer", layer=int(layer_id), rows_in=n_in, rows_out=int(out[0].shape[0])))
            return out

        def blend_layer(self, tokens, mask=None, **kw):
            trace.append(dict(event="blend", tokens=int(len(tokens)),
                              retrieve_mask=None if mask is None else int(mask.sum())))
            yield from orig_blend(self, tokens, mask, **kw)

        LMCBlender.process_qkv, LMCBlender.blend_layer = process_qkv, blend_layer
        instrumented = True
    except Exception as ex:   # keep the smoke running; LMCache's own log lines remain
        log(f"WARNING: blender instrumentation unavailable: {ex!r}")
        instrumented = False

    tok = AutoTokenizer.from_pretrained(a.model)

    def enc(s):
        return tok.encode(s, add_special_tokens=False)
    sep = enc(a.sep)
    chunks = [enc(p * a.repeat_passage) for p in SMOKE_PASSAGES]
    tail = enc("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")

    def prompt(lead, order, question):
        ids = enc(f"<|im_start|>user\n{lead}")
        for i in order:
            ids += sep + chunks[i]
        return ids + sep + enc(question) + tail

    reqs = [
        ("warmup", enc("Nice to meet you. " * 200)),
        ("first", prompt("Read the passages.", [0, 1, 2], "Which river flows into the South China Sea?")),
        ("second_new_prefix", prompt("You are a geography tutor. Answer briefly.", [1, 0, 2],
                                     "How many cones does Kilimanjaro have?")),
        ("third", prompt("You are a geography tutor. Answer briefly.", [1, 0, 2],
                         "Which desert is among the driest places on Earth?")),
    ]
    ktc = KVTransferConfig(kv_connector="LMCacheConnectorV1Dynamic", kv_role="kv_both",
                           kv_connector_module_path="lmcache.inprocess.integration.vllm.lmcache_connector_v1")
    t = time.perf_counter()
    # pass engine options directly: vLLM 0.32 rejects the None-valued fields that
    # asdict(EngineArgs(...)) would forward (e.g. cudagraph_capture_sizes)
    llm = LLM(model=a.model, kv_transfer_config=ktc, max_model_len=a.max_model_len,
              gpu_memory_utilization=0.7, enable_prefix_caching=False, enforce_eager=True)
    startup = time.perf_counter() - t
    log(f"engine ready in {startup:.1f}s")
    sp = SamplingParams(temperature=0, max_tokens=a.new_tokens)
    meta = run_meta(dict(model=a.model, connector=ktc.kv_connector, connector_module=ktc.kv_connector_module_path,
                         cache_location="LMCache local CPU backend (5 GB)", engine_startup_s=startup,
                         instrumented=instrumented,
                         lmcache_env={k: v for k, v in os.environ.items() if k.startswith("LMCACHE_")}))
    results, rows = [], []
    for name, ids in reqs:
        n0 = len(trace)
        t = time.perf_counter()
        out = llm.generate(prompts={"prompt_token_ids": ids}, sampling_params=sp)
        ms = (time.perf_counter() - t) * 1e3
        ev = trace[n0:]
        layers = [x for x in ev if x["event"] == "layer"]
        blends = [x for x in ev if x["event"] == "blend"]
        rows_per_layer = {x["layer"]: x["rows_out"] for x in layers}
        selective = [l for l, n in rows_per_layer.items() if n < len(ids)]
        r = dict(request=name, prompt_tokens=len(ids), wall_ms=round(ms, 1), text=out[0].outputs[0].text,
                 blend_calls=blends, layers_seen=len(layers), rows_per_layer=rows_per_layer,
                 selective_layers=len(selective))
        results.append(r)
        rows.append(dict(run_id=f"{meta['job_id']}-{meta['created']}", request=name, mode="stock_smoke",
                         worker="single", physical_device="cuda:0", prompt_tokens=len(ids), wall_ms=round(ms, 1),
                         blend_calls=len(blends), layers_seen=len(layers), selective_layers=len(selective),
                         min_rows=min(rows_per_layer.values()) if rows_per_layer else None,
                         answer=r["text"], status="ok"))
        log(f"{name}: {len(ids)} tokens, {ms:.0f} ms, blend calls {len(blends)}, layers seen {len(layers)}, "
            f"layers with fewer rows than the prompt {len(selective)}; text {r['text']!r}")
    verdict = dict(
        second_request_blended=bool(results[2]["blend_calls"]) and results[2]["selective_layers"] > 0,
        note="also confirm in the log: the connector module path, a non-zero 'LMCache hit tokens' on the "
             "second request, and no LMCacheMPConnector")
    log(f"verdict: {verdict}")
    write_outputs("smoke", rows, dict(results=results, verdict=verdict), meta)
    return 0 if verdict["second_request_blended"] else 2


# ------------------------------------------------------------------------------------------
# E3: paired service timing of both logical donors on one GPU (frozen episodes)
# ------------------------------------------------------------------------------------------
def episode_case(e, max_anchors=32):
    """One N42 donor episode (workload owner's format): target [Z][P][question][tail], donors A=[X][P],
    B=[Y][P]. Matched rows are the passage P; question, chat tail and final row stay fresh."""
    t, L = e["target"], e["length"]
    toks, p0, q = t["tokens"], t["start"], t["question"]
    N = len(toks)
    matched = list(range(p0, p0 + L))
    donors = {}
    for w, d in zip(("A", "B"), e["donors"]):
        if d["tokens"][d["start"]:d["start"] + L] != toks[p0:p0 + L]:
            raise ValueError(f"{e['request']}: donor {w} passage tokens differ from the target")
        donors[w] = dict(generation=f"n42-{e['n42_episode']}-{w}", tokens=d["tokens"],
                         map={i: d["start"] + (i - p0) for i in matched})
    mandatory = sorted(set(q) | set(range(q[-1] + 1, N)) | {N - 1})
    unmatched = [i for i in range(N) if i not in set(matched) and i not in set(mandatory)]
    return dict(request=e["request"], family=e["family"], split=e["split"], episode=e["n42_episode"],
                identical=bool(e.get("identical_donors")), tokens=toks, matched=matched, unmatched=unmatched,
                mandatory=mandatory, anchors=q[-max_anchors:], donors=donors, tau=None, expected=None,
                source="n42")


def read_episodes(path):
    import gzip
    op = gzip.open if str(path).endswith(".gz") else open
    with op(path, "rt") as f:
        return [json.loads(line) for line in f if line.strip()]


def cmd_e3(a):
    """For each episode: dense first token, both donors' measured masks (s <= tau), then per repeat the
    packed all-fresh baseline, both donors in rotating order and a same-donor null, with CUDA-event
    component times. With --devices cuda:0,cuda:1 (T13) each GPU holds a replica and copies of both
    donors; repeats 0-1 place A on GPU 0 and B on GPU 1, repeats 2-3 swap them, and the baseline runs
    on both. Raw rows only; selection, bootstrap and regret belong to the analysis."""
    import torch
    patch_qwen3()
    devs = [torch.device(d) for d in (a.devices.split(",") if a.devices else [a.device or "cuda"])]
    loaded = [load_hf(a.model, d, a.dtype) for d in devs]
    tok = loaded[0][1]
    refs = [Reference(m, a.first_swap_layer) for m, _ in loaded]
    names = [f"{i}:{torch.cuda.get_device_name(d) if d.type == 'cuda' else 'cpu'}" for i, d in enumerate(devs)]
    eps = [e for e in read_episodes(a.episodes) if e["split"] in a.splits.split(",")]
    eps = eps[a.offset:a.offset + a.n] if a.n else eps[a.offset:]
    meta = run_meta(dict(model=a.model, devices=[str(d) for d in devs], gpus=names, episodes=a.episodes,
                         splits=a.splits, offset=a.offset, requested=len(eps), tau=a.tau, repeats=a.repeats,
                         dtype=a.dtype, first_swap_layer=a.first_swap_layer, time_budget_s=a.time_budget,
                         inpath_gate=a.inpath_gate, pad_multiple=a.pad_multiple,
                         executor="packed sparse (blocks < first: all rows; later: active rows only)"))
    log(f"E3: {len(eps)} episodes ({a.splits}, offset {a.offset}), tau {a.tau}, {a.repeats} repeats, {names}")
    for d in devs:
        if d.type == "cuda":
            torch.cuda.reset_peak_memory_stats(d)
    rows, done, skipped = [], 0, []
    run_id = f"{meta['job_id']}-{meta['created']}"
    comps = ("probe_ms", "gate_ms", "feedback_ms", "assembly_ms", "upper_ms", "head_ms", "sparse_ms")

    for e in eps:
        if time.perf_counter() - T0 > a.time_budget:
            log(f"time budget reached after {done} episodes")
            break
        try:
            case = episode_case(e)
        except ValueError as ex:
            skipped.append(str(ex))
            continue
        N = len(case["tokens"])
        lg, _, _ = prefill(loaded[0][0], case["tokens"])
        dense_ft = int(lg.argmax())
        hf_mask, passed, donor = {}, {}, [{} for _ in devs]       # donor[device][w] = (kv, vp)
        for w in ("A", "B"):
            for i, ref in enumerate(refs):
                donor[i][w] = ref.donor_kv(case, w)
            s_, _, _ = refs[0].gate(case, donor[0][w][1])
            fail = [t for t, si in zip(case["matched"], s_) if not si <= a.tau]
            hf_mask[w] = sorted(set(case["unmatched"]) | set(case["mandatory"]) | set(fail))
            passed[w] = len(case["matched"]) - len(fail)

        def run(i, w, timing=True, pad=0):
            ref = refs[i]
            if w is None:
                return ref.sparse(case, range(N), None, timing=timing)
            kv, vp = donor[i][w]
            return ref.sparse(case, hf_mask[w], kv, timing=timing,
                              gate=dict(vp=vp, tau=a.tau, pad=pad) if a.inpath_gate else None)

        for _ in range(a.warmup):                     # untimed: new sequence lengths select new kernels
            for i in range(len(devs)):
                for w in (None, "A", "B"):
                    run(i, w, timing=False)
                    if w and a.pad_multiple:
                        run(i, w, timing=False, pad=a.pad_multiple)
        base = dict(run_id=run_id, request=case["request"], family=case["family"], split=case["split"],
                    episode=case["episode"], identical_donors=case["identical"], n_tokens=N,
                    matched=len(case["matched"]), dense_first_token=dense_ft)
        for rep in range(a.repeats):
            # rotate [baseline, A, B, null] so every variant visits every position over 4 repeats;
            # the null re-runs A on even repeats and B on odd ones
            nd = "A" if rep % 2 == 0 else "B"
            seq = [("dense_packed", None), ("A", "A"), ("B", "B"), (f"{nd}_null", nd)]
            if a.pad_multiple:                        # same donors, active count rounded up (rows nearest tau)
                seq += [("A_pad", "A"), ("B_pad", "B")]
            k = rep % len(seq)
            seq = seq[k:] + seq[:k]
            swap = (rep // 2) % 2 if len(devs) > 1 else 0
            place = {"A": swap, "B": 1 - swap} if len(devs) > 1 else {"A": 0, "B": 0}
            o = 0
            for label, w in seq:
                for i in (range(len(devs)) if w is None else [place[w]]):
                    r = run(i, w, pad=a.pad_multiple if label.endswith("_pad") else 0)
                    t = {c: round(r[c], 4) for c in comps}
                    if w is not None:
                        t["mask_rows_differing_from_hf_gate"] = len(set(r["active"]) ^ set(hf_mask[w]))
                        t["mask_sha1"] = hashlib.sha1(json.dumps(r["active"]).encode()).hexdigest()[:12]
                    gen = case["donors"][w]["generation"] if w else ""
                    ft = int(r["logits"].argmax())
                    rows.append(dict(base, mode="e3", worker=label, generation=gen, logical_donor=gen,
                                     physical_device=names[i], device_index=i, placement=swap,
                                     repeat=rep, group=rep % 2, order=o, active_rows=len(r["active"]),
                                     passed_rows=passed[w] if w else 0, **t, first_token=ft,
                                     first_token_matches_dense=ft == dense_ft, status="ok"))
                    o += 1
        done += 1
        if done % 20 == 0:
            log(f"{done} episodes; last {case['request']}: N {N}, matched {len(case['matched'])}, "
                f"passed A {passed['A']} B {passed['B']}")
    report = dict(episodes_done=done, skipped=skipped,
                  peak_mem_mb=[torch.cuda.max_memory_allocated(d) / 2**20 for d in devs if d.type == "cuda"],
                  note="raw timings; choose the faster donor on one repeat group and evaluate on the other")
    if rows:
        import statistics as st
        for wk in ("dense_packed", "A", "B"):
            ms = [r["sparse_ms"] for r in rows if r["worker"] == wk]
            report[f"median_ms_{wk}"] = st.median(ms) if ms else None
        report["first_token_agreement"] = sum(r["first_token_matches_dense"] for r in rows) / len(rows)
    log(f"done {done} episodes; {report}")
    tag = "e3swap" if len(devs) > 1 else "e3"
    write_outputs(f"{tag}-{a.splits.replace(',', '+')}-o{a.offset}", rows, report, meta)
    return 0 if done else 1


def cmd_curve(a):
    """Service-time curve of this executor: for a few fixed prompts and donor A, force every active-row
    count from the mandatory rows up to N (reused rows drawn in one fixed random order) and time the
    packed path with CUDA events, counts shuffled per repeat after one untimed pass. The router's
    rows-to-ms table for SQuAD-shaped requests; also locates shape steps such as Ian's 831->832."""
    import random
    import torch
    patch_qwen3()
    dev = torch.device(a.device or "cuda")
    m, _ = load_hf(a.model, dev, a.dtype)
    ref = Reference(m, a.first_swap_layer)
    eps = [e for e in read_episodes(a.episodes) if e["split"] in a.splits.split(",")]
    cases = []
    for e in eps:
        try:
            cases.append(episode_case(e))
        except ValueError:
            pass
    if a.requests:
        want = a.requests.split(",")
        cases = [c for c in cases if c["request"] in want]
    else:
        cases.sort(key=lambda c: (-len(c["matched"]), -len(c["tokens"])))
        picked, seen = [], set()
        for c in cases:                               # distinct prompt lengths widen the covered range
            if len(c["tokens"]) // 32 not in seen:
                picked.append(c)
                seen.add(len(c["tokens"]) // 32)
            if len(picked) == a.k:
                break
        cases = picked
    meta = run_meta(dict(model=a.model, device=str(dev), episodes=a.episodes, requests=[c["request"] for c in cases],
                         step=a.step, repeats=a.repeats, seed=a.seed, dtype=a.dtype,
                         first_swap_layer=a.first_swap_layer, time_budget_s=a.time_budget))
    rows, run_id = [], f"{meta['job_id']}-{meta['created']}"
    comps = ("probe_ms", "assembly_ms", "upper_ms", "head_ms", "sparse_ms")
    rng = random.Random(a.seed)
    stop = False
    for case in cases:
        N = len(case["tokens"])
        kv, _ = ref.donor_kv(case, "A")
        base = sorted(set(case["unmatched"]) | set(case["mandatory"]))
        free = [t for t in case["matched"] if t not in set(base)]
        rng.shuffle(free)
        counts = list(range(len(base), N + 1, a.step))
        log(f"curve {case['request']}: N {N}, active {len(base)}..{N} ({len(counts)} counts)")
        for c in counts:                              # untimed pass
            ref.sparse(case, base + free[:c - len(base)], kv, timing=False)
        for rep in range(a.repeats):
            order = counts[:]
            rng.shuffle(order)
            for o, c in enumerate(order):
                if time.perf_counter() - T0 > a.time_budget:
                    stop = True
                    break
                r = ref.sparse(case, base + free[:c - len(base)], kv)
                rows.append(dict(run_id=run_id, request=case["request"], n_tokens=N, matched=len(case["matched"]),
                                 mandatory=len(base), active_rows=len(r["active"]), repeat=rep, order=o,
                                 **{k: round(r[k], 4) for k in comps}, status="ok"))
            if stop:
                break
        if stop:
            log("time budget reached")
            break
    write_outputs("curve", rows, dict(cases=len(cases), rows=len(rows)), meta)
    return 0 if rows else 1


def parse_active(s):
    out = {}
    for part in (s or "").split(";"):
        if part.strip():
            w, pos = part.split("=")
            out[w.strip()] = [int(x) for x in pos.split(",") if x.strip()]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    st = sub.add_parser("selftest")
    st.add_argument("--fixture", default=str(ROOT / "tests/fixtures/kv_handoff.json"))
    st.add_argument("--model", default=None, help="ignored (job.sh passes it)")
    r = sub.add_parser("ref")
    r.add_argument("--model", required=True)
    r.add_argument("--case", choices=["fixture", "real"], default="fixture")
    r.add_argument("--fixture", default=str(ROOT / "tests/fixtures/kv_handoff.json"))
    r.add_argument("--active", type=parse_active, default={}, help='forced masks, e.g. "A=2,7;B=1,2,5,7"')
    r.add_argument("--gate", action="store_true", help="also run measured probe masks (s <= tau)")
    r.add_argument("--tau", type=float, default=None)
    r.add_argument("--first-swap-layer", type=int, default=5, help="zero-based block; the probe is the block before")
    r.add_argument("--repeats", type=int, default=5, help="dense repeats for the BF16 tolerance")
    r.add_argument("--pairs", type=int, default=2, help="paired repeats; order alternates A,B / B,A")
    r.add_argument("--new-tokens", type=int, default=16)
    r.add_argument("--dtype", default="bfloat16")
    r.add_argument("--device", default=None)
    r.add_argument("--sparse", action="store_true", help="also run the packed sparse executor and compare")
    r.add_argument("--sparse-tol", type=float, default=0.5, help="floor for the allowed |logit| gap sparse vs full-shape")
    r.add_argument("--noise-mult", type=float, default=2.0,
                   help="allowed gap = max(--sparse-tol, noise-mult x gap of the packed all-fresh run vs dense)")
    e = sub.add_parser("e3")
    e.add_argument("--model", required=True)
    e.add_argument("--episodes", default=str(ROOT / "results/kv/h100_n42/full/episodes.jsonl.gz"))
    e.add_argument("--splits", default="test")
    e.add_argument("--offset", type=int, default=0)
    e.add_argument("--n", type=int, default=0, help="episodes to run (0 = all from offset)")
    e.add_argument("--tau", type=float, required=True)
    e.add_argument("--repeats", type=int, default=4, help="multiple of 4: each variant visits each position")
    e.add_argument("--warmup", type=int, default=1, help="untimed passes of each variant per episode")
    e.add_argument("--no-inpath-gate", dest="inpath_gate", action="store_false",
                   help="time donors with the precomputed HF-gate mask instead of verifying inside the timed path")
    e.add_argument("--time-budget", type=float, default=270.0, help="seconds since start; stop and write before")
    e.add_argument("--first-swap-layer", type=int, default=5)
    e.add_argument("--dtype", default="bfloat16")
    e.add_argument("--device", default=None)
    e.add_argument("--devices", default=None, help="T13 swap: two devices, e.g. cuda:0,cuda:1")
    e.add_argument("--pad-multiple", type=int, default=0,
                   help="also run A_pad/B_pad: recompute the reused rows nearest tau until the active count is a multiple")
    c = sub.add_parser("curve")
    c.add_argument("--model", required=True)
    c.add_argument("--episodes", default=str(ROOT / "results/kv/h100_n42/full/episodes.jsonl.gz"))
    c.add_argument("--splits", default="test")
    c.add_argument("--requests", default="", help="comma-separated request ids (default: --k with the most matched rows)")
    c.add_argument("--k", type=int, default=4)
    c.add_argument("--step", type=int, default=1)
    c.add_argument("--repeats", type=int, default=3)
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("--time-budget", type=float, default=270.0)
    c.add_argument("--first-swap-layer", type=int, default=5)
    c.add_argument("--dtype", default="bfloat16")
    c.add_argument("--device", default=None)
    s = sub.add_parser("smoke")
    s.add_argument("--model", required=True)
    s.add_argument("--sep", default=" # # ")
    s.add_argument("--check-layer", type=int, default=1)
    s.add_argument("--ratio", type=float, default=0.15)
    s.add_argument("--repeat-passage", type=int, default=6, help="passage repeats per chunk (>= 256 tokens)")
    s.add_argument("--max-model-len", type=int, default=8192)
    s.add_argument("--new-tokens", type=int, default=16)
    a = ap.parse_args()
    if a.cmd == "ref" and a.case == "real" and not a.gate and not a.active:
        a.gate = True
    if a.cmd == "ref" and a.gate and a.tau is None and a.case == "real":
        raise SystemExit("--case real --gate needs --tau (freeze it from the workload owner's validation labels)")
    sys.exit({"selftest": cmd_selftest, "ref": cmd_ref, "smoke": cmd_smoke, "e3": cmd_e3, "curve": cmd_curve}[a.cmd](a))


if __name__ == "__main__":
    main()
