#!/usr/bin/env python3
"""Teammate's routing plan, step 1: real layer-5 labels for donor-routing episodes (SQuAD v1.1).

Episode for one passage P with >= 3 questions (as in the plan):
  donor A = [prefix A][P]          donor B = [prefix B][P]          (same P token ids, different prefixes)
  history X = [prefix X][P][q1] verified against A;  history Y = [prefix Y][P][q2] against B
  target  Z = [prefix Z][P][q3] scored against BOTH A and B (the outcome the router must predict)
Prefixes are 3 filler paragraphs from other articles. Prefix Z shares its last j in {0,1,2} fillers
with A or with B (counterbalanced), and 10% of episodes use identical donors (prefix B = prefix A).
Families = Wikipedia articles: training episodes from SQuAD train articles, test episodes from SQuAD
dev articles, so no passage or article crosses the split.

Gate (same as kvreuse_probe.py): s_i = (1/H) sum_h a_{i,h} * ||V5_t[i,g(h)] - V5_d[i,g(h)]||_1.
For each of the 4 (target, donor) pairs the probe stores, per passage row: s, mean |dV| (L1, unweighted),
mean dV^2 (MSE). Thresholds and labels are set later on CPU (training split only).

  build (CPU): --squad-train/--squad-dev parquet, --tokenizer -> episodes JSON
  probe (GPU): --model --episodes --out  -> npz with row arrays + json
"""
import argparse
import json
import os
import random
import sys
import time
from collections import defaultdict

sys.path.insert(0, os.path.dirname(__file__))
T0 = time.perf_counter()


def log(msg):
    print(f"[kvroute {time.perf_counter() - T0:7.1f}s] {msg}", flush=True)


def build(a):
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    rng = random.Random(a.seed)
    marker = "<<PASSAGES>>"
    msgs = [{"role": "user", "content": "Answer the question using the passages below. "
                                         "Reply with only a short answer (a few words)." + marker}]
    tmpl = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    head, tail = tmpl.split(marker)
    head_ids = tok(head, add_special_tokens=False)["input_ids"]
    tail_ids = tok(tail, add_special_tokens=False)["input_ids"]

    def ptoks(title, text, cap):
        return tok(f"\n\nPassage: {title}\n{text.strip()}", add_special_tokens=False)["input_ids"][:cap]

    def load(path):
        paras = defaultdict(list)       # (title, context) -> questions
        for r in pq.read_table(path).to_pylist():
            paras[(r["title"], r["context"])].append((r["id"], r["question"], r["answers"]["text"]))
        by_art = defaultdict(list)
        for (t, c), qs in paras.items():
            by_art[t].append((c, qs))
        return by_art

    arts = {"train": load(a.squad_train), "test": load(a.squad_dev)}
    tr_titles = sorted(arts["train"])
    rng.shuffle(tr_titles)
    tr_titles = tr_titles[:a.train_articles]
    te_titles = sorted(arts["test"])
    # filler pool: paragraphs of SQuAD train articles NOT used for episodes
    filler_titles = [t for t in sorted(arts["train"]) if t not in set(tr_titles)]
    rng.shuffle(filler_titles)
    fillers = []
    for t in filler_titles[:150]:
        for c, _ in arts["train"][t][:6]:
            fillers.append(ptoks(t, c, a.filler_tokens))
    log(f"{len(tr_titles)} train articles, {len(te_titles)} test articles, {len(fillers)} filler paragraphs")

    def prompt(prefix, P, q_ids):
        ids = list(head_ids)
        for f in prefix:
            ids += fillers[f]
        pst = len(ids)
        ids += P
        if q_ids is None:
            return ids, pst, None
        qst = len(ids)
        ids += q_ids
        ids += tail_ids
        anchors = list(range(max(qst, qst + len(q_ids) - 32), qst + len(q_ids)))
        return ids, pst, anchors

    episodes = []
    for split, titles in (("train", tr_titles), ("test", te_titles)):
        for t in titles:
            paras = [(c, qs) for c, qs in arts[split][t] if len(qs) >= 3]
            rng.shuffle(paras)
            for c, qs in paras[:a.paras_per_article]:
                P = ptoks(t, c, a.passage_tokens)
                qs = qs[:]
                rng.shuffle(qs)
                (q1, q2, q3) = qs[:3]
                pick = lambda k: rng.sample(range(len(fillers)), k)  # noqa: E731
                pA, pB, pX, pY = pick(3), pick(3), pick(3), pick(3)
                ident = rng.random() < 0.10
                if ident:
                    pB = list(pA)
                j = rng.choice([0, 1, 2])
                side = rng.choice(["A", "B"])
                src = pA if side == "A" else pB
                pZ = [f for f in pick(3) if f not in src][:3 - j] + (src[3 - j:] if j else [])
                while len(pZ) < 3:
                    pZ.insert(0, rng.randrange(len(fillers)))
                qtok = lambda q: tok("\n\nQuestion: " + q, add_special_tokens=False)["input_ids"]  # noqa: E731
                ep = dict(split=split, family=t, plen=len(P), ident=ident, zshare=j, zside=side,
                          prefixes=dict(A=pA, B=pB, X=pX, Y=pY, Z=pZ),
                          questions=dict(X=q1[1], Y=q2[1], Z=q3[1]), answer_Z=q3[2], qid_Z=q3[0])
                for name, pre, q in (("A", pA, None), ("B", pB, None), ("X", pX, q1[1]), ("Y", pY, q2[1]),
                                     ("Z", pZ, q3[1])):
                    ids, pst, anc = prompt(pre, P, qtok(q) if q else None)
                    ep[name] = dict(ids=ids, pstart=pst, anchors=anc)
                episodes.append(ep)
    meta = dict(n=len(episodes), n_train=sum(e["split"] == "train" for e in episodes),
                n_test=sum(e["split"] == "test" for e in episodes), tokenizer=a.tokenizer, seed=a.seed,
                filler_tokens=a.filler_tokens, passage_tokens=a.passage_tokens,
                mean_len_Z=sum(len(e["Z"]["ids"]) for e in episodes) / len(episodes))
    json.dump(dict(meta=meta, episodes=episodes), open(a.out, "w"))
    log(f"episodes: {meta}")


def probe(a):
    import numpy as np
    import torch
    from kvreuse_probe import Hooks, load_model, patch_qwen3
    patch_qwen3()
    E = json.load(open(a.episodes))
    eps = E["episodes"]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model, _ = load_model(a.model, dev, a.dtype)
    cfg = model.config
    groups = cfg.num_attention_heads // cfg.num_key_value_heads
    model.model.layers = model.model.layers[:a.probe_layer + 1]
    Hooks.capture_layer = a.probe_layer
    log(f"model loaded, {len(eps)} episodes")

    def run(p, L, need_att):
        Hooks.anchors = p["anchors"] if need_att else [len(p["ids"]) - 1]
        model.model(input_ids=torch.tensor([p["ids"]], device=dev), use_cache=False)
        st = p["pstart"]
        v = Hooks.captured["v"][:, st:st + L].float()
        att = Hooks.captured["att"][:, st:st + L].float() if need_att else None
        return v, att

    out = defaultdict(list)
    t1 = time.perf_counter()
    with torch.inference_mode():
        for ei, e in enumerate(eps):
            if time.perf_counter() - T0 > a.time_budget:
                log(f"time budget: stopped at episode {ei}")
                break
            L = e["plen"]
            V = {}
            for n in ("A", "B"):
                V[n], _ = run(e[n], L, False)
            for t, donors in (("X", ["A"]), ("Y", ["B"]), ("Z", ["A", "B"])):
                vt, at = run(e[t], L, True)
                H = at.shape[0]
                ag = at.view(H // groups, groups, L).sum(1)            # [kv, L]
                for d in donors:
                    dv = vt - V[d]                                      # [kv, L, hd]
                    l1h = dv.abs().sum(-1)                              # [kv, L]
                    s = (ag * l1h).sum(0) / H
                    out["episode"].append(np.full(L, ei, np.int32))
                    out["pair"].append(np.full(L, {"XA": 0, "YB": 1, "ZA": 2, "ZB": 3}[t + d], np.int8))
                    out["row"].append(np.arange(L, dtype=np.int16))
                    out["s"].append(s.cpu().numpy().astype(np.float32))
                    out["l1"].append(dv.abs().mean(-1).mean(0).cpu().numpy().astype(np.float32))
                    out["mse"].append((dv * dv).mean(-1).mean(0).cpu().numpy().astype(np.float32))
                    out["att"].append((ag.sum(0) / H).cpu().numpy().astype(np.float32))
    n_done = int(out["episode"][-1][0]) + 1 if out["episode"] else 0
    log(f"{n_done} episodes probed in {time.perf_counter() - t1:.1f}s")
    arrs = {k: np.concatenate(v) for k, v in out.items()}
    np.savez_compressed(a.out + ".npz", **arrs)
    json.dump(dict(model=a.model, probe_layer_index=a.probe_layer, n_episodes=n_done, episodes=a.episodes,
                   rows=int(len(arrs["s"])), gpu=torch.cuda.get_device_name(0) if dev == "cuda" else "cpu",
                   step=os.environ.get("VTP_STEP"), slurm_job_id=os.environ.get("SLURM_JOB_ID"),
                   git_commit=os.environ.get("VTP_GIT")), open(a.out + ".json", "w"), indent=2)
    log(f"wrote {a.out}.npz ({len(arrs['s'])} rows)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--squad-train", required=True)
    b.add_argument("--squad-dev", required=True)
    b.add_argument("--tokenizer", required=True)
    b.add_argument("--out", required=True)
    b.add_argument("--train-articles", type=int, default=64)
    b.add_argument("--paras-per-article", type=int, default=10)
    b.add_argument("--filler-tokens", type=int, default=160)
    b.add_argument("--passage-tokens", type=int, default=256)
    b.add_argument("--seed", type=int, default=0)
    p = sub.add_parser("probe")
    p.add_argument("--model", required=True)
    p.add_argument("--episodes", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--probe-layer", type=int, default=4)
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--time-budget", type=float, default=270)
    a = ap.parse_args()
    dict(build=build, probe=probe)[a.cmd](a)


if __name__ == "__main__":
    main()
