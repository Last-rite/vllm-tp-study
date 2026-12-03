#!/usr/bin/env python3
"""Serving simulation that joins the TP-vs-copies study with KV reuse (CPU only).

Question: on two H100s serving agent sessions, when do two copies (each with its own KV cache) beat one TP=2
engine, with and without non-prefix KV reuse, and how much does routing (session affinity) matter once caches
fill up?

Workload: SWE-agent sessions (analysis/kv_truncation_replay.py loader; 1,500 trajectories), each step's prompt
rewritten by a context policy (window_8192 or elide_5). Sessions arrive as a Poisson process; after a step finishes
the agent "runs the tool" for an exponential think time, then sends the next step. Output length = the logged
assistant message.

Engine model (per server, iteration level, like vLLM continuous batching with chunked prefill):
  iteration time = T0 + max(b_p * linear_tokens + c_p * attention_pairs, x * bytes_read / p) + 2L * alpha [p = 2]
  - T0, x (ms/GB), alpha: decode refit over 1.7B/4B/8B, TP=1/2 (analysis/modelsize_refit.py)
  - b_p, c_p: prefill slope per token and per attention pair, fitted on our prefill runs (256-16K tokens)
  - bytes_read = weights + decode KV reads; budget 8,192 tokens per iteration; up to 256 sequences
KV cache per server (tokens): measured vLLM capacities at gpu_memory_utilization 0.90. Each finished step leaves its
sequence cached (LRU, evicted when running sequences need room). The shared system prompt stays hot.
At admission the server's cached copy of the session's last sequence gives
  prefix  = exact common prefix (vLLM prefix caching)
  reused  = later messages present in that copy (only with KV reuse)
Reuse cost (our method): reused rows run the lower 5 layers (gate) + a recompute fraction r in the upper layers,
plus re-rotating their K (read+write) and a fixed per-request overhead.
Routing for two copies: random, sticky (session affinity), sticky_lb (sticky unless the other copy's estimated
finish is sooner, with forecast noise of the metadata (19.8 rows) or history (5.6 rows) row predictor).

Writes results/analysis/kv_serving_sim/{runs.csv,summary.json} and figures/kv_serving_sim.pdf.
  python analysis/kv_serving_sim.py --tokenizer PATH [--quick]
"""
import argparse
import collections
import csv
import glob
import heapq
import importlib.util
import json
import math
import os
import random
import statistics as st
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "results", "analysis", "kv_serving_sim")
sys.path.insert(0, HERE)
import kv_truncation_replay as TR  # noqa: E402

CAP = {"Qwen3-1.7B": (624208, 1288144), "Qwen3-4B": (450543, 965424), "Qwen3-8B": (393088, 908128)}
QDIM = {"Qwen3-1.7B": 28 * 2048, "Qwen3-4B": 36 * 4096, "Qwen3-8B": 36 * 4096}
BUDGET = 8192
MAX_SEQS = 256
GATE_LAYERS = 5
BLOCK = 16


# --------------------------------------------------------------------------------------------- costs
def load_costs():
    # decode refit (same fit as analysis/modelsize_refit.py, recomputed here so that file is not rewritten)
    spec = importlib.util.spec_from_file_location("msa", os.path.join(HERE, "modelsize_analysis.py"))
    msa = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(msa)
    cwd = os.getcwd()
    os.chdir(ROOT)
    X, y = [], []
    for name in ["Qwen3-1.7B", "Qwen3-4B", "Qwen3-8B"]:
        h, L, qh, kv, hd, I, V, tied = msa.QWEN3[name]
        pm = msa.mparams(name)
        for tp in (1, 2):
            for B, v in msa.load(name, tp).items():
                byts = pm["W"] + (V * h * 2 if tied else 0) + B * 320 * pm["kvpt"]
                X.append([1.0, byts / tp / 1e9, 2 * L if tp == 2 else 0.0])
                y.append(v * 1e3)
    os.chdir(cwd)
    T0, xgb, alpha = np.linalg.lstsq(np.array(X), np.array(y), rcond=None)[0]
    r = argparse.Namespace(T0=T0, x=xgb, alpha=alpha, m=msa)
    d = collections.defaultdict(list)
    for f in glob.glob(os.path.join(ROOT, "results/raw/h100_Qwen3*_tp*_*.csv")) + glob.glob(os.path.join(ROOT, "results/raw/modelsize/h100_*.csv")):
        for row in csv.DictReader(open(f)):
            if row.get("enforce_eager", "0") not in ("0", "False") or row.get("disable_custom_all_reduce", "0") not in ("0", "False"):
                continue
            if row["tag"] not in ("main", "phase", "ctx2k", "ctx8k", "ctx16k"):
                continue
            d[(row["model"], int(row["tp"]), int(row["input_len"]), int(row["batch"]))].append(float(row["t_prefill_s"]) * 1e3)
    costs, c8, fit = {}, {}, {}
    for tp in (1, 2):
        X, y = [], []
        for (m, t, L, B), v in d.items():
            if m != "Qwen3-8B" or t != tp or B * L < 2048 or (tp == 2 and L == 2048 and B == 32):  # one known outlier run
                continue
            X.append([1, B * L, B * L * L / 2])
            y.append(st.median(v))
        co, *_ = np.linalg.lstsq(np.array(X, float), np.array(y), rcond=None)
        c8[tp] = co[2]
        costs[("Qwen3-8B", tp)] = (co[1], co[2])
    for m in ("Qwen3-1.7B", "Qwen3-4B"):
        for tp in (1, 2):
            c = c8[tp] * QDIM[m] / QDIM["Qwen3-8B"]
            X, y = [], []
            for (mm, t, L, B), v in d.items():
                if mm == m and t == tp and B * L >= 2048:
                    X.append([1, B * L])
                    y.append(st.median(v) - c * B * L * L / 2)
            co, *_ = np.linalg.lstsq(np.array(X, float), np.array(y), rcond=None)
            costs[(m, tp)] = (co[1], c)
    out = {}
    for (m, tp), (b, c) in costs.items():
        p = r.m.mparams(m)
        h, L, qh, kv, hd, I, V, tied = r.m.QWEN3[m]
        out[(m, tp)] = dict(b=b, c=c, T0=r.T0, x=r.x, alpha=r.alpha, L=L, kvpt=p["kvpt"],
                            wgb=(p["W"] + (V * h * 2 if tied else 0)) / 1e9, tp=tp)
        fit[f"{m}/tp{tp}"] = dict(us_per_token=round(b * 1e3, 3), ns_per_pair=round(c * 1e6, 4))
    return out, dict(T0_ms=r.T0, ms_per_GB=r.x, alpha_ms=r.alpha, prefill=fit)


# --------------------------------------------------------------------------------------------- workload
def chain_list(seg):
    c, out = 0, []
    for h, n in seg:
        c = TR.h64(f"{c}:{h}")
        out.append(c)
    return out


def build_sessions(tok, n, seed, policies):
    sess = TR.load_swe(tok, n, seed)
    pools = {}
    for pol in policies:
        f = TR.ctx_full if pol == "full" else {"window": TR.make_window, "compact": TR.make_compact, "elide": TR.make_elide}[pol.split("_")[0]](int(pol.split("_")[1]))
        pool = []
        for s in sess:
            msgs, stt, steps = s["msgs"], {"key": s["key"]}, []
            for t, m in enumerate(msgs):
                if m["role"] != s["ai_role"] or t == 0:
                    continue
                seg = f(msgs, t, stt)
                full = seg + [(m["h"], m["n"])]
                steps.append(dict(seg=seg, N=sum(x for _, x in seg), O=max(1, min(1024, m["n"] - TR.TEMPLATE)),
                                  chain=chain_list(seg), fchain=set(chain_list(full)), fhash={h for h, _ in full},
                                  sys=seg[0][1] if seg else 0))
            if steps:
                pool.append(steps)
        pools[pol] = pool
    return pools


# --------------------------------------------------------------------------------------------- server
class Req:
    __slots__ = ("sid", "k", "t_arr", "N", "O", "lin", "pairs", "lin_left", "pairs_left", "over", "dec_left", "ctx",
                 "t_first", "p", "q", "started", "step")


class Server:
    def __init__(self, cost, cap, mode, r, overhead, reuse_scale=1.0):
        self.c, self.cap, self.mode, self.r, self.over = cost, cap, mode, r, overhead
        self.rs = reuse_scale  # >1: reused-row work gets no TP speedup (N49, batch-1 eager executor)
        self.cache = collections.OrderedDict()  # sid -> (tokens, fchain, fhash)
        self.cached_tok = 0
        self.used = 0  # running allocations
        self.wait = collections.deque()
        self.run = []
        self.busy = False
        self.sys_hot = False
        self.lf = (GATE_LAYERS + (cost["L"] - GATE_LAYERS) * r) / cost["L"]

    # estimated remaining work in ms (for load-aware routing)
    def backlog_ms(self):
        b = self.c["b"]
        w = sum(q.lin_left for q in self.run) + sum(q.N for q in self.wait)
        return w * b + sum(q.dec_left for q in self.run) * 0  # decode is shared; ignored

    def lookup(self, sid, step):
        e = self.cache.get(sid)
        N = step["N"]
        if e is None:
            p = (step["sys"] // BLOCK) * BLOCK if self.sys_hot else 0
            return p, 0
        _, fchain, fhash = e
        acc, lcp, i = 0, 0, 0
        for i, (c, (h, n)) in enumerate(zip(step["chain"], step["seg"])):
            if c in fchain:
                acc += n
                lcp = i + 1
            else:
                break
        p = min((acc // BLOCK) * BLOCK, N - 1)
        q = 0
        if self.mode == "reuse":
            q = sum(n for h, n in step["seg"][lcp:] if h in fhash)
        return p, q

    def evict_for(self, need):
        while self.used + self.cached_tok + need > self.cap and self.cache:
            _, (tk, _, _) = self.cache.popitem(last=False)
            self.cached_tok -= tk
        return self.used + self.cached_tok + need <= self.cap

    def try_admit(self, now):
        while self.wait and len(self.run) < MAX_SEQS:
            q = self.wait[0]
            step = q.step
            p, r = self.lookup(q.sid, step)
            e = self.cache.pop(q.sid, None)
            if e is not None:
                self.cached_tok -= e[0]
            need = q.N + q.O
            if not self.evict_for(need):
                if e is not None:  # put it back, wait for memory
                    self.cache[q.sid] = e
                    self.cache.move_to_end(q.sid, last=False)
                    self.cached_tok += e[0]
                break
            self.wait.popleft()
            self.used += need
            new = q.N - p - r
            q.p, q.q = p, r
            q.lin = new + r * self.lf * self.rs
            q.pairs = new * (q.N - new / 2) + r * (q.N / 2) * self.lf * self.rs
            q.over = (self.over + 2 * r * self.c["kvpt"] / 1e9 * self.c["x"] / self.c["tp"]) if r > 0 else 0.0
            q.lin_left, q.pairs_left = q.lin, q.pairs
            q.dec_left, q.ctx, q.started = q.O, q.N, False
            self.run.append(q)

    def finish(self, q):
        self.used -= q.N + q.O
        st_ = q.step
        tk = q.N + q.O
        self.cache[q.sid] = (tk, st_["fchain"], st_["fhash"])
        self.cache.move_to_end(q.sid)
        self.cached_tok += tk
        self.sys_hot = True
        self.evict_for(0)


# --------------------------------------------------------------------------------------------- simulation
def simulate(cfg, pools, costs):
    rng = random.Random(cfg["seed"])
    model, dep, mode, route = cfg["model"], cfg["deploy"], cfg["mode"], cfg["route"]
    if dep == "tp2":
        rs = costs[(model, 1)]["b"] / costs[(model, 2)]["b"] if cfg.get("tp2_reuse_no_gain") else 1.0
        servers = [Server(costs[(model, 2)], CAP[model][1], mode, cfg["r"], cfg["overhead"], rs)]
    else:
        servers = [Server(costs[(model, 1)], CAP[model][0], mode, cfg["r"], cfg["overhead"]) for _ in range(2)]
    pool = pools[cfg["policy"]]
    lam, horizon, think = cfg["rate"], cfg["horizon"], cfg["think"]
    w0, w1 = cfg["warm"], horizon - cfg["warm"]
    ev, seq = [], 0
    t, sid = 0.0, 0
    sessions = {}
    while True:
        t += rng.expovariate(lam)
        if t > horizon:
            break
        sessions[sid] = dict(steps=pool[rng.randrange(len(pool))], t0=t, measured=w0 <= t <= w1, home=rng.randrange(len(servers)))
        heapq.heappush(ev, (t * 1e3, seq, "arr", (sid, 0)))
        seq += 1
        sid += 1
    sigma = {"meta": 19.8 * 1.2533, "hist": 5.6 * 1.2533}.get(cfg.get("forecast"), 0.0)
    ttft, lat, done_sess, sess_dur = [], [], 0, []
    tok = collections.Counter()
    measured_total = sum(1 for s in sessions.values() if s["measured"])
    t_cap = cfg["t_cap"] * 1e3

    def start_iter(si, now):
        S = servers[si]
        S.try_admit(now)
        if not S.run:
            S.busy = False
            return
        c = S.c
        dec = [q for q in S.run if q.lin_left <= 0]
        pre = [q for q in S.run if q.lin_left > 0]
        budget = BUDGET - len(dec)
        lin, pairs, over, plan = len(dec), sum(q.ctx for q in dec), 0.0, []
        for q in pre:
            if budget <= 0:
                break
            take = min(q.lin_left, budget)
            fr = take / q.lin_left
            pt = q.pairs_left * fr
            lin += take
            pairs += pt
            budget -= take
            if not q.started:
                over += q.over
                q.started = True
            plan.append((q, take, pt))
        kv_read = sum(q.ctx for q in dec) * c["kvpt"] / 1e9
        k = 1
        if not pre and dec:
            # pure decode: jump several identical iterations (until the first finish or the next global event)
            nxt = ev[0][0] if ev else math.inf
            k = max(1, min(q.dec_left for q in dec))
            one = c["T0"] + max(c["b"] * lin + c["c"] * pairs, c["x"] * (c["wgb"] + kv_read) / c["tp"]) + (2 * c["L"] * c["alpha"] if c["tp"] == 2 else 0)
            if now + one * k > nxt:
                k = max(1, int((nxt - now) / one))
            kv_read += len(dec) * (k - 1) / 2 * c["kvpt"] / 1e9
            pairs += len(dec) * (k - 1) / 2
        dt = c["T0"] + max(c["b"] * lin + c["c"] * pairs, c["x"] * (c["wgb"] + kv_read) / c["tp"]) + over + \
            (2 * c["L"] * c["alpha"] if c["tp"] == 2 else 0)
        S.busy = True
        S.pending = (plan, dec, k)
        heapq.heappush(ev, (now + dt * k, next_seq(), "iter", si))

    seqc = [seq]

    def next_seq():
        seqc[0] += 1
        return seqc[0]

    def route_to(sidv, k, step):
        if len(servers) == 1:
            return 0
        s = sessions[sidv]
        if route == "random":
            return rng.randrange(2)
        if route == "sticky":
            return s["home"]
        # sticky_lb: estimated finish = backlog + own prefill (cache-aware), forecast noise on rows computed
        est = []
        for i, S in enumerate(servers):
            p, q = S.lookup(sidv, step) if True else (0, 0)
            rows = step["N"] - p - q + q * S.lf + rng.gauss(0, sigma)
            est.append(S.backlog_ms() + max(rows, 0) * S.c["b"])
        return min(range(2), key=lambda i: est[i] - (1e-9 if i == s["home"] else 0))

    now = 0.0
    while ev:
        now, _, kind, data = heapq.heappop(ev)
        if now > t_cap:
            break
        if kind == "arr":
            sidv, k = data
            s = sessions[sidv]
            step = s["steps"][k]
            si = route_to(sidv, k, step)
            q = Req()
            q.sid, q.k, q.t_arr, q.N, q.O, q.step, q.t_first = sidv, k, now, step["N"], step["O"], step, None
            servers[si].wait.append(q)
            if not servers[si].busy:
                start_iter(si, now)
        else:
            si = data
            S = servers[si]
            plan, dec, k = S.pending
            for q, take, pt in plan:
                q.lin_left -= take
                q.pairs_left -= pt
                if q.lin_left <= 1e-9:
                    q.lin_left = 0
                    q.t_first = now
                    q.dec_left -= 1
                    q.ctx += 1
            fin = []
            for q in dec:
                q.dec_left -= k
                q.ctx += k
            for q in S.run:
                if q.lin_left <= 0 and q.dec_left <= 0:
                    fin.append(q)
            if fin:
                S.run = [q for q in S.run if not (q.lin_left <= 0 and q.dec_left <= 0)]
                for q in fin:
                    S.finish(q)
                    s = sessions[q.sid]
                    if s["measured"]:
                        ttft.append(q.t_first - q.t_arr)
                        lat.append(now - q.t_arr)
                        tok["prompt"] += q.N
                        tok["prefix"] += q.p
                        tok["reused"] += q.q
                    if q.k + 1 < len(s["steps"]):
                        heapq.heappush(ev, (now + rng.expovariate(1 / think) * 1e3, next_seq(), "arr", (q.sid, q.k + 1)))
                    elif s["measured"]:
                        done_sess += 1
                        sess_dur.append(now / 1e3 - s["t0"])
            start_iter(si, now)
    res = dict(cfg)
    res.update(measured_sessions=measured_total, completed_sessions=done_sess,
               stable=int(done_sess == measured_total), steps=len(ttft),
               ttft_mean=float(np.mean(ttft)) if ttft else None, ttft_p50=float(np.median(ttft)) if ttft else None,
               ttft_p90=float(np.percentile(ttft, 90)) if ttft else None, ttft_p99=float(np.percentile(ttft, 99)) if ttft else None,
               step_mean=float(np.mean(lat)) if lat else None, step_p90=float(np.percentile(lat, 90)) if lat else None,
               session_mean_s=float(np.mean(sess_dur)) if sess_dur else None,
               share_prefix=tok["prefix"] / tok["prompt"] if tok["prompt"] else None,
               share_reused=tok["reused"] / tok["prompt"] if tok["prompt"] else None)
    return res


# --------------------------------------------------------------------------------------------- driver
POOLS, COSTS = None, None


def _run(cfg):
    t = time.time()
    r = simulate(cfg, POOLS, COSTS)
    r["wall_s"] = round(time.time() - t, 1)
    return r


def configs(models, rates_by_model, policies, base):
    out = []
    systems = [("tp2", "prefix", "-", None), ("tp2", "reuse", "-", None),
               ("copies", "prefix", "sticky", None), ("copies", "reuse", "sticky", None),
               ("copies", "prefix", "random", None), ("copies", "reuse", "random", None),
               ("copies", "reuse", "sticky_lb", "meta"), ("copies", "reuse", "sticky_lb", "hist")]
    for m in models:
        for pol in policies:
            for rate in rates_by_model[m]:
                for dep, mode, route, fc in systems:
                    out.append(dict(base, model=m, policy=pol, rate=rate, deploy=dep, mode=mode, route=route, forecast=fc))
    return out


def main():
    global POOLS, COSTS
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--sessions", type=int, default=1500)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--procs", type=int, default=16)
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    from transformers import AutoTokenizer
    COSTS, cost_meta = load_costs()
    print(json.dumps(cost_meta), flush=True)
    policies = ["window_8192", "elide_5"]
    POOLS = build_sessions(AutoTokenizer.from_pretrained(a.tokenizer), a.sessions, 0, policies)
    for pol, pool in POOLS.items():
        steps = [s for p in pool for s in p]
        print(f"{pol}: {len(pool)} sessions, {len(steps)} steps, prompt p50 {np.median([s['N'] for s in steps]):.0f}, "
              f"out p50 {np.median([s['O'] for s in steps]):.0f}", flush=True)
    base = dict(seed=1, horizon=900.0, warm=150.0, t_cap=3600.0, think=2.0, r=0.15, overhead=1.0)
    if a.quick:
        cfgs = configs(["Qwen3-8B"], {"Qwen3-8B": [0.5, 1.5]}, ["window_8192"], dict(base, horizon=300.0, warm=60.0))
    else:
        rates = {"Qwen3-8B": [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0],
                 "Qwen3-4B": [0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5],
                 "Qwen3-1.7B": [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0]}
        cfgs = configs(["Qwen3-8B", "Qwen3-4B", "Qwen3-1.7B"], rates, policies, base)
        # sensitivity (8B, window): think time, recompute fraction / overhead
        for rate in [0.5, 1.0]:
            for extra in (dict(think=0.5), dict(think=8.0), dict(r=0.05, overhead=0.5), dict(r=0.3, overhead=5.0)):
                for dep, mode, route in (("tp2", "reuse", "-"), ("copies", "reuse", "sticky"), ("tp2", "prefix", "-"), ("copies", "prefix", "sticky")):
                    cfgs.append(dict(base, **extra, model="Qwen3-8B", policy="window_8192", rate=rate, deploy=dep, mode=mode,
                                     route=route, forecast=None, sens=json.dumps(extra)))
        # N49: on TP=2 the reuse path (few active rows, batch 1, eager NCCL) got almost no TP speedup.
        # Pessimistic variant: reused-row work on TP=2 costs the TP=1 rate.
        for m in rates:
            for rate in rates[m]:
                cfgs.append(dict(base, model=m, policy="window_8192", rate=rate, deploy="tp2", mode="reuse", route="-",
                                 forecast=None, tp2_reuse_no_gain=True, sens=json.dumps({"tp2_reuse_no_gain": True})))
    print(f"{len(cfgs)} runs", flush=True)
    import multiprocessing as mp
    t0 = time.time()
    with mp.get_context("fork").Pool(a.procs) as P:
        res = []
        for i, r in enumerate(P.imap_unordered(_run, cfgs)):
            res.append(r)
            if i % 20 == 0 or a.quick:
                print(f"[{time.time() - t0:5.0f}s] {i + 1}/{len(cfgs)} {r['model']} {r['policy']} rate {r['rate']} {r['deploy']}/{r['mode']}/{r['route']}"
                      f" stable {r['stable']} ttft_p50 {r['ttft_p50'] and round(r['ttft_p50'], 1)} step {r['step_mean'] and round(r['step_mean'], 1)} "
                      f"pre {r['share_prefix'] and round(r['share_prefix'], 3)} reu {r['share_reused'] and round(r['share_reused'], 3)} ({r['wall_s']}s)", flush=True)
    os.makedirs(a.out, exist_ok=True)
    keys = sorted({k for r in res for k in r})
    with open(os.path.join(a.out, "runs.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(res)
    json.dump(dict(costs=cost_meta, caps=CAP, budget=BUDGET, max_seqs=MAX_SEQS, base=base), open(os.path.join(a.out, "meta.json"), "w"), indent=1)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
