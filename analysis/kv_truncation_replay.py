#!/usr/bin/env python3
"""CPU replay: how much prompt KV becomes reusable only by non-prefix (position-independent) reuse when a
long session must fit a context limit.

Sessions: SWE-agent trajectories (nebius/swe-agent-trajectories, shard 0) and WildChat conversations
(allenai/WildChat, shard 0), both already in data_ext/public/. One request per generation step: the
prompt is the session's messages before that assistant turn, rewritten by a context policy:

  full        no limit (reference; prompts may exceed any real window)
  window_W    sliding window: keep a pinned head (SWE: system prompt + issue message; WildChat: nothing),
              then as many of the newest messages as fit in W tokens. Drops a little more at every step.
  compact_W   compaction: when the prompt exceeds W, drop the oldest messages after the head until it is
              under W/2 and insert a new 500-token summary right after the head (summary = new tokens).
  elide_N     SWE-agent style observation elision: tool outputs older than the newest N are replaced by a
              short fixed placeholder (no window).

Cache model per session (one GPU, cache large enough for one session): every earlier step's full sequence
(its prompt plus the assistant reply it generated) is cached. For each step's prompt:
  prefix     longest common message prefix with any cached sequence, floored to 16-token blocks
             (what vLLM's exact prefix cache serves)
  nonprefix  tokens after that point in messages whose exact text was in any cached sequence
             (KV exists, but after different preceding text or at another position: only reusable by
             CacheBlend-style reuse with selective recompute)
  new        everything else (must be computed in any case)
Token counts: Qwen3 tokenizer, +5 chat-template tokens per message. Message granularity only.

Writes results/analysis/kv_truncation/{summary.csv,summary.json,gpu_candidates.csv}, figures/kv_truncation.pdf.
  python analysis/kv_truncation_replay.py --tokenizer PATH [--swe-sessions 1500]
"""
import argparse
import hashlib
import json
import os
import random
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data_ext", "public")
OUT = os.path.join(ROOT, "results", "analysis", "kv_truncation")
TEMPLATE = 5
BLOCK = 16
SUMMARY_TOK = 500
PLACEHOLDER_TOK = 12
BIG = 512  # break-even passage length on H100 (N46/N48)


def h64(s):
    return int.from_bytes(hashlib.blake2b(s.encode("utf-8", "surrogatepass"), digest_size=8).digest(), "little")


def ntok(tok, texts, bs=2000):
    out = []
    for i in range(0, len(texts), bs):
        out.extend(len(x) for x in tok(texts[i:i + bs], add_special_tokens=False)["input_ids"])
    return out


# ------------------------------------------------------------------------------------------- sessions
def load_swe(tok, n_sessions, seed):
    t = pq.read_table(os.path.join(DATA, "swe", "train-00000-of-00012.parquet"), columns=["instance_id", "trajectory"])
    inst = t.column("instance_id").to_pylist()
    arr = t.column("trajectory").combine_chunks()
    offs = arr.offsets.to_numpy()
    v = arr.flatten()
    texts, sysp, roles = v.field("text").to_pylist(), v.field("system_prompt").to_pylist(), v.field("role").to_pylist()
    ks = sorted(random.Random(seed).sample(range(len(inst)), min(n_sessions, len(inst))))
    idx = [i for k in ks for i in range(offs[k], offs[k + 1])]
    body = [((sysp[i] if roles[i] == "system" else texts[i]) or "") for i in idx]
    lens = dict(zip(idx, ntok(tok, body)))
    bodyd = dict(zip(idx, body))
    sessions = []
    for k in ks:
        msgs, n_user = [], 0
        for i in range(offs[k], offs[k + 1]):
            r = roles[i]
            n_user += r == "user"
            kind = "head" if (r == "system" or (r == "user" and n_user == 1)) else ("obs" if r == "user" else "ai")
            msgs.append(dict(role=r, kind=kind, n=lens[i] + TEMPLATE, h=h64(r + "\x00" + bodyd[i])))
        sessions.append(dict(key=f"swe:{k}:{inst[k]}", msgs=msgs, ai_role="ai"))
    return sessions


def load_wildchat(tok, limit=0):
    t = pq.read_table(os.path.join(DATA, "wildchat", "train-00000-of-00014.parquet"), columns=["conversation_hash", "conversation"])
    if limit:
        t = t.slice(0, limit)
    ch = t.column("conversation_hash").to_pylist()
    arr = t.column("conversation").combine_chunks()
    offs = arr.offsets.to_numpy()
    v = arr.flatten()
    texts = [x or "" for x in v.field("content").to_pylist()]
    roles = v.field("role").to_pylist()
    lens = ntok(tok, texts)
    sessions = []
    for k in range(len(ch)):
        msgs = [dict(role=roles[i], kind="msg", n=lens[i] + TEMPLATE, h=h64(roles[i] + "\x00" + texts[i]))
                for i in range(offs[k], offs[k + 1])]
        sessions.append(dict(key=f"wildchat:{ch[k]}", msgs=msgs, ai_role="assistant"))
    return sessions


# ------------------------------------------------------------------------------------------- policies
def ctx_full(msgs, t, st):
    return [(m["h"], m["n"]) for m in msgs[:t]]


def make_window(W):
    def f(msgs, t, st):
        head = [m for m in msgs[:t] if m["kind"] == "head"]
        rest = [m for m in msgs[:t] if m["kind"] != "head"]
        budget = W - sum(m["n"] for m in head)
        keep = []
        for m in reversed(rest):
            if keep and m["n"] > budget:
                break
            keep.append(m)
            budget -= m["n"]
        return [(m["h"], m["n"]) for m in head + keep[::-1]]
    return f


def make_compact(W):
    def f(msgs, t, st):
        head = [m for m in msgs[:t] if m["kind"] == "head"]
        rest_idx = [i for i in range(t) if msgs[i]["kind"] != "head"]
        cut, ver = st.get("cut", 0), st.get("ver", 0)

        def build(cut, ver):
            seg = [(m["h"], m["n"]) for m in head]
            if ver:
                seg.append((h64(f"summary{ver}:{st['key']}"), SUMMARY_TOK))
            seg += [(msgs[i]["h"], msgs[i]["n"]) for i in rest_idx[cut:]]
            return seg

        seg = build(cut, ver)
        if sum(n for _, n in seg) > W:
            ver += 1
            while cut < len(rest_idx) - 1 and sum(n for _, n in build(cut, ver)) > W // 2:
                cut += 1
            seg = build(cut, ver)
        st["cut"], st["ver"] = cut, ver
        return seg
    return f


def make_elide(N):
    def f(msgs, t, st):
        obs = [i for i in range(t) if msgs[i]["kind"] == "obs"]
        old = set(obs[:-N]) if len(obs) > N else set()
        return [((h64(f"elided:{st['key']}:{i}"), PLACEHOLDER_TOK) if i in old else (msgs[i]["h"], msgs[i]["n"]))
                for i in range(t)]
    return f


# ------------------------------------------------------------------------------------------- replay
def replay(session, policy):
    msgs, st = session["msgs"], {"key": session["key"]}
    chains, seen, rows = set(), set(), []
    for t, m in enumerate(msgs):
        if m["role"] != session["ai_role"] or t == 0:
            continue
        seg = policy(msgs, t, st)
        full_n = sum(x["n"] for x in msgs[:t])
        total = sum(n for _, n in seg)
        # exact prefix: longest chain of messages equal to a cached sequence's chain
        c, lcp_msgs, lcp_tok, acc = 0, 0, 0, 0
        for j, (h, n) in enumerate(seg):
            c = h64(f"{c}:{h}")
            acc += n
            if c in chains:
                lcp_msgs, lcp_tok = j + 1, acc
            else:
                break
        prefix = min((lcp_tok // BLOCK) * BLOCK, max(total - 1, 0))
        nonprefix, run, longest = 0, 0, 0
        for h, n in seg[lcp_msgs:]:
            if h in seen:
                nonprefix += n
                run += n
                longest = max(longest, run)
            else:
                run = 0
        rows.append(dict(step=t, prompt=total, full=full_n, prefix=prefix, nonprefix=nonprefix,
                         new=total - prefix - nonprefix, longest_run=longest, rewritten=int(total != full_n)))
        # cache this step's full sequence (prompt + generated reply)
        c = 0
        for h, n in seg + [(m["h"], m["n"])]:
            c = h64(f"{c}:{h}")
            chains.add(c)
            seen.add(h)
    return rows


def summarize(df):
    tot = df[["prompt", "prefix", "nonprefix", "new"]].sum()
    rw = df[df.rewritten == 1]
    return dict(sessions=int(df.session.nunique()), steps=int(len(df)),
                sessions_rewritten=float(df.groupby("session").rewritten.max().mean()),
                steps_rewritten=float(df.rewritten.mean()),
                prompt_tok_p50=float(df.prompt.median()), prompt_tok_p90=float(df.prompt.quantile(0.9)),
                share_prefix=float(tot.prefix / tot.prompt), share_nonprefix=float(tot.nonprefix / tot.prompt),
                share_new=float(tot.new / tot.prompt),
                steps_nonprefix_ge512=float((df.nonprefix >= BIG).mean()),
                steps_run_ge512=float((df.longest_run >= BIG).mean()),
                rewritten_share_prefix=float(rw.prefix.sum() / rw.prompt.sum()) if len(rw) else None,
                rewritten_share_nonprefix=float(rw.nonprefix.sum() / rw.prompt.sum()) if len(rw) else None,
                rewritten_nonprefix_p50=float(rw.nonprefix.median()) if len(rw) else None,
                rewritten_steps_nonprefix_ge512=float((rw.nonprefix >= BIG).mean()) if len(rw) else None,
                # prefill tokens computed relative to prefix caching alone
                compute_cut_vs_prefix_only=float(tot.nonprefix / (tot.nonprefix + tot.new)) if (tot.nonprefix + tot.new) else 0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--swe-sessions", type=int, default=1500)
    ap.add_argument("--wildchat-limit", type=int, default=0, help="first N conversations only (testing)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fig", default=os.path.join(ROOT, "figures", "kv_truncation.pdf"))
    a = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    os.makedirs(OUT, exist_ok=True)
    plans = {"swe_agent": ["full", "window_8192", "window_16384", "window_32768", "compact_16384", "compact_32768", "elide_5"],
             "wildchat": ["full", "window_4096", "window_8192", "compact_8192"]}
    makers = {"window": make_window, "compact": make_compact, "elide": make_elide}
    results, cands = [], []
    for ds in plans:
        t0 = time.time()
        sessions = load_swe(tok, a.swe_sessions, a.seed) if ds == "swe_agent" else load_wildchat(tok, a.wildchat_limit)
        print(f"[{ds}] {len(sessions)} sessions loaded in {time.time() - t0:.0f}s", flush=True)
        for pol in plans[ds]:
            f = ctx_full if pol == "full" else makers[pol.split("_")[0]](int(pol.split("_")[1]))
            rows = []
            for s in sessions:
                for r in replay(s, f):
                    r["session"] = s["key"]
                    rows.append(r)
            df = pd.DataFrame(rows)
            res = dict(dataset=ds, policy=pol) | summarize(df)
            results.append(res)
            print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.items()}), flush=True)
            if pol != "full":
                c = df[(df.longest_run >= BIG) & (df.prompt <= 16384)].copy()
                c["dataset"], c["policy"] = ds, pol
                cands.append(c)
    S = pd.DataFrame(results)
    S.to_csv(os.path.join(OUT, "summary.csv"), index=False, float_format="%.4f")
    json.dump(dict(params=dict(swe_sessions=a.swe_sessions, seed=a.seed, template_tokens=TEMPLATE, block=BLOCK,
                               summary_tokens=SUMMARY_TOK, placeholder_tokens=PLACEHOLDER_TOK, big=BIG,
                               tokenizer=os.path.basename(a.tokenizer.rstrip("/"))),
                   results=S.round(4).to_dict(orient="records")), open(os.path.join(OUT, "summary.json"), "w"), indent=1)
    C = pd.concat(cands)
    C.groupby(["dataset", "policy"]).head(400)[["dataset", "policy", "session", "step", "prompt", "prefix", "nonprefix",
                                                "new", "longest_run"]].to_csv(os.path.join(OUT, "gpu_candidates.csv"), index=False)
    print(C.groupby(["dataset", "policy"]).size().to_string())
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42, "savefig.bbox": "tight"})
        fig, axes = plt.subplots(1, 2, figsize=(6.9, 2.5), gridspec_kw=dict(width_ratios=[len(plans["swe_agent"]), len(plans["wildchat"])]))
        for ax, ds in zip(axes, plans):
            g = S[S.dataset == ds]
            x = np.arange(len(g))
            b1 = ax.bar(x, 100 * g.share_prefix, color="#4c72b0", label="exact prefix cache")
            b2 = ax.bar(x, 100 * g.share_nonprefix, bottom=100 * g.share_prefix, color="#dd8452", label="only non-prefix reuse")
            ax.bar(x, 100 * g.share_new, bottom=100 * (g.share_prefix + g.share_nonprefix), color="#cccccc", label="new")
            ax.set_xticks(x)
            ax.set_xticklabels([p.replace("window_", "win ").replace("compact_", "compact ").replace("elide_", "elide ")
                                .replace("16384", "16K").replace("32768", "32K").replace("8192", "8K").replace("4096", "4K") for p in g.policy],
                               rotation=30, ha="right")
            ax.set_title({"swe_agent": "SWE-agent trajectories", "wildchat": "WildChat conversations"}[ds])
            ax.set_ylim(0, 100)
        axes[0].set_ylabel("share of prompt tokens (%)")
        axes[1].legend(fontsize=6, loc="lower right")
        fig.tight_layout()
        os.makedirs(os.path.dirname(a.fig), exist_ok=True)
        fig.savefig(a.fig)
        print("wrote", a.fig)
    except ImportError:
        print("matplotlib not available; no figure")


if __name__ == "__main__":
    main()
