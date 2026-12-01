"""Measure non-prefix unit recurrence in public datasets (CPU only).

For each candidate dataset we build a stream of requests, each a list of text
segments; some segments are "units" (chunk / snippet / tool output / message)
that may recur in later requests after a different preceding context. For each
repeated occurrence we compare its preceding context with that of the most
recent earlier occurrence of the same unit, and count how many distinct earlier
copies (distinct preceding contexts) exist.

Inputs: data_ext/public/<name>/ (see the curl list in the task / summary.json).
Outputs: results/analysis/public_recurrence/summary.{csv,json}

Run:  python analysis/public_recurrence.py [--tokenizer PATH] [--only name,...]
"""
import argparse
import gc
import hashlib
import json
import os
import random
import re
import time
from collections import defaultdict

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data_ext", "public")
OUT = os.path.join(ROOT, "results", "analysis", "public_recurrence")
SEED = 0
PROMPT_SAMPLE = 2000      # requests tokenized for prompt-length stats when the set is larger
TAIL_SAMPLE = 10000       # repeated occurrences sampled for the last-64-token overlap metric
TAIL_CHARS = 1500         # chars of preceding text tokenized to get the last 64 tokens
COPY_SCAN_CAP = 500       # max distinct earlier copies scanned per repeat for related/unrelated copy counts
SEP = "\n\n"

TOK = None


def ntok(texts, bs=4000):
    """Token counts (Qwen3 tokenizer, no special tokens), batched, lengths only."""
    out = []
    for i in range(0, len(texts), bs):
        ids = TOK(texts[i:i + bs], add_special_tokens=False)["input_ids"]
        out.extend(len(x) for x in ids)
    return out


def h64(s):
    return int.from_bytes(hashlib.blake2b(s.encode("utf-8", "surrogatepass"), digest_size=8).digest(), "little")


def norm(s):
    return " ".join(s.split())


def readme_license(name):
    p = os.path.join(DATA, name, "README.md")
    txt = open(p, encoding="utf-8").read()
    m = re.search(r"^license:\s*(.+)$", txt, re.M)
    lines = [ln.strip() for ln in txt.splitlines() if re.search(r"licen", ln, re.I)]
    return {"yaml_license": m.group(1).strip() if m else None, "license_lines": lines[:6]}


# ----------------------------------------------------------------------------- BM25
def bm25_matrix(docs, k1=1.5, b=0.75):
    from sklearn.feature_extraction.text import CountVectorizer
    vec = CountVectorizer(token_pattern=r"(?u)\b\w+\b", lowercase=True, stop_words="english", dtype=np.float32)
    X = vec.fit_transform(docs).tocsr()
    N = X.shape[0]
    dl = np.asarray(X.sum(1)).ravel()
    avgdl = dl.mean()
    df = np.bincount(X.indices, minlength=X.shape[1])
    idf = np.log((N - df + 0.5) / (df + 0.5) + 1.0).astype(np.float32)
    rows = np.repeat(np.arange(N), np.diff(X.indptr))
    tf = X.data
    X.data = idf[X.indices] * tf * (k1 + 1) / (tf + k1 * (1 - b + b * dl[rows] / avgdl))
    return vec, X


def chunk_words(text, n=200, min_tail=100):
    w = text.split()
    ch = [w[i:i + n] for i in range(0, len(w), n)]
    if len(ch) > 1 and len(ch[-1]) < min_tail:
        ch[-2] = ch[-2] + ch[-1]
        ch.pop()
    return [" ".join(c) for c in ch if c]


# ----------------------------------------------------------------------------- builders
# Each builder returns dict(reqs=[...], notes=[...], prompt_lens=fn or None, n_requests_label=str)
# req = {"group": str|None, "segs": [(text, ukey|None, ugroup|None), ...]}


def build_multihoprag():
    d = os.path.join(DATA, "multihoprag")
    corpus = json.load(open(os.path.join(d, "corpus.json")))
    qs = json.load(open(os.path.join(d, "MultiHopRAG.json")))
    chunks, art = [], []
    for ai, a in enumerate(corpus):
        for c in chunk_words(a["body"]):
            chunks.append(c)
            art.append(ai)
    vec, W = bm25_matrix(chunks)
    Q = vec.transform([q["query"] for q in qs]).tocsr()
    Q.data[:] = 1.0
    reqs = []
    for i in range(0, Q.shape[0], 256):
        S = (Q[i:i + 256] @ W.T).toarray()
        for r, s in enumerate(S):
            top = np.argpartition(-s, 6)[:6]
            top = top[np.argsort(-s[top], kind="stable")]
            segs = [(chunks[c], c, art[c]) for c in top]
            segs.append((qs[i + r]["query"], None, None))
            reqs.append({"group": None, "segs": segs})
    notes = [f"{len(corpus)} articles -> {len(chunks)} chunks of ~200 words (last chunk <100 words merged)",
             "BM25 (k1=1.5,b=0.75, sklearn english stopwords) over all chunks, top-6, rank 1 first, then query",
             "requests in dataset order; unit group = source article (no request-level group)"]
    return {"reqs": reqs, "notes": notes}


def build_quality():
    d = os.path.join(DATA, "quality")
    frames = []
    for f in sorted(os.listdir(d)):
        if f.endswith(".parquet"):
            frames.append(pq.read_table(os.path.join(d, f), columns=["article", "question"]).to_pandas().assign(split=f.split("-")[0]))
    df = pd.concat(frames[::-1] if frames[0].split.iloc[0] != "train" else frames, ignore_index=True)
    arts = {}
    for a in df.article:
        if a not in arts:
            arts[a] = len(arts)
    chunks, cart, art_chunks = [], [], defaultdict(list)
    for a, ai in arts.items():
        for c in chunk_words(a):
            art_chunks[ai].append(len(chunks))
            chunks.append(c)
            cart.append(ai)
    vec, W = bm25_matrix(chunks)
    Q = vec.transform(df.question.tolist()).tocsr()
    Q.data[:] = 1.0
    reqs = []
    for i, (a, q) in enumerate(zip(df.article, df.question)):
        ai = arts[a]
        idx = np.array(art_chunks[ai])
        s = (Q[i] @ W[idx].T).toarray().ravel()
        k = min(4, len(idx))
        top = np.argsort(-s, kind="stable")[:k]
        segs = [(chunks[idx[t]], int(idx[t]), ai) for t in top]
        segs.append((q, None, None))
        reqs.append({"group": f"art{ai}", "segs": segs})
    notes = [f"{len(df)} questions over {len(arts)} distinct articles -> {len(chunks)} chunks of ~200 words",
             "BM25 IDF/avgdl computed over all QuALITY chunks; scoring restricted to the question's own article; top-4 rank order then question",
             "order: train split then validation, row order (questions of one article are contiguous); request group = article",
             "README has no license field (only dataset_info); QuALITY upstream (nyu-mll/quality) is CC BY 4.0 per its GitHub, not stated in this HF card"]
    return {"reqs": reqs, "notes": notes}


def build_repobench():
    f = os.path.join(DATA, "repobench", "cross_file_first-00000-of-00002-baebda7f3a6e980a.parquet")
    df = pq.read_table(f, columns=["repo_name", "file_path", "context", "import_statement", "cropped_code"]).to_pandas()
    reqs = []
    for repo, fp, ctx, imp, code in zip(df.repo_name, df.file_path, df.context, df.import_statement, df.cropped_code):
        segs = [(f"# Repo Name: {repo}", None, None)]
        for c in ctx:
            t = f"# Path: {c['path']}\n{c['snippet']}"
            segs.append((t, h64(t), repo))
        segs.append((f"# Path: {fp}\n{imp}\n{code}", None, None))
        reqs.append({"group": repo, "segs": segs})
    notes = ["official prompt layout: '# Repo Name' header, then '# Path: p\\nsnippet' per cross-file snippet (unit = that exact text), then in-file context",
             "no truncation to a token budget; requests in file order (file appears sorted by level 2k..16k)",
             "request group = repo; because every request starts with the repo header, a unit at position 1 in two requests of the same repo is identical_prefix, never empty_both"]
    return {"reqs": reqs, "notes": notes}


def _flatten_conversations(table, col, text_field, role_field):
    arr = table.column(col).combine_chunks()
    offs = arr.offsets.to_numpy()
    v = arr.flatten()
    return offs, v.field(text_field).to_pylist(), v.field(role_field).to_pylist()


def build_swe():
    f = os.path.join(DATA, "swe", "train-00000-of-00012.parquet")
    t = pq.read_table(f, columns=["instance_id", "trajectory"])
    inst = t.column("instance_id").to_pylist()
    arr = t.column("trajectory").combine_chunks()
    offs = arr.offsets.to_numpy()
    v = arr.flatten()
    texts = v.field("text").to_pylist()
    sysp = v.field("system_prompt").to_pylist()
    roles = v.field("role").to_pylist()
    del t, arr, v
    texts = [(s if r == "system" else x) or "" for x, s, r in zip(texts, sysp, roles)]
    del sysp
    user_idx = [i for i, r in enumerate(roles) if r == "user"]
    ulen = ntok([texts[i] for i in user_idx])
    tl = dict(zip(user_idx, ulen))
    reqs = []
    for k in range(len(inst)):
        segs = []
        first_user = True
        for i in range(offs[k], offs[k + 1]):
            r = roles[i]
            seg = f"<{r}>\n{texts[i]}"
            is_obs = r == "user" and not first_user
            first_user = first_user and r != "user"
            if is_obs and tl[i] > 50:
                segs.append((seg, h64(texts[i]), inst[k]))
            else:
                segs.append((seg, None, None))
        reqs.append({"group": inst[k], "segs": segs})

    def prompt_lens(rng):
        ks = rng.sample(range(len(inst)), min(PROMPT_SAMPLE, len(inst)))
        idx = [i for k in ks for i in range(offs[k], offs[k + 1])]
        need = [i for i in idx if i not in tl]
        for i, n in zip(need, ntok([texts[i] for i in need])):
            tl[i] = n
        out = []
        for k in ks:
            cum = 0
            for i in range(offs[k], offs[k + 1]):
                if roles[i] == "ai":
                    out.append(cum)   # prompt for this generation step = all previous messages
                cum += tl[i]
        return out, f"step prompts (one per ai turn = all previous messages) of {len(ks)} sampled trajectories; separators/chat template not counted"
    n_steps = sum(1 for r in roles if r == "ai")
    notes = [f"{len(inst)} trajectories, {len(set(inst))} instances, {n_steps} ai steps (step prompts)",
             "schema: trajectory = list of {role: system|user|ai, text, system_prompt}; system text lives in system_prompt",
             "one request per trajectory (later steps re-send the full history, which exact prefix caching handles); unit = observation (user-role message after the first one, i.e. tool output) >50 tokens; the first user message (issue text) is context, not a unit",
             "trajectory order = file order (grouped by instance); request group = instance_id; models: llama-70b/8b/405b"]
    return {"reqs": reqs, "notes": notes, "prompt_lens": prompt_lens}


def build_wildchat():
    f = os.path.join(DATA, "wildchat", "train-00000-of-00014.parquet")
    t = pq.read_table(f, columns=["conversation_hash", "timestamp", "conversation", "hashed_ip"])
    order = np.argsort(t.column("timestamp").to_numpy(), kind="stable")
    t = t.take(order)
    ch = t.column("conversation_hash").to_pylist()
    ips = t.column("hashed_ip").to_pylist()
    offs, texts, roles = _flatten_conversations(t, "conversation", "content", "role")
    del t
    texts = [x or "" for x in texts]
    lens = ntok(texts)
    reqs = []
    for k in range(len(ch)):
        segs = []
        for i in range(offs[k], offs[k + 1]):
            seg = f"<{roles[i]}>\n{texts[i]}"
            if lens[i] > 100:
                segs.append((seg, h64(norm(texts[i])), ch[k]))
            else:
                segs.append((seg, None, None))
        reqs.append({"group": ch[k], "user": ips[k], "segs": segs})

    def prompt_lens(rng):
        ks = rng.sample(range(len(ch)), min(PROMPT_SAMPLE, len(ch)))
        out = []
        for k in ks:
            cum = 0
            for i in range(offs[k], offs[k + 1]):
                if roles[i] == "assistant":
                    out.append(cum)
                cum += lens[i]
        return out, f"turn prompts (one per assistant turn = all previous messages) of {len(ks)} sampled conversations (all messages were tokenized)"
    notes = [f"{len(ch)} conversations, {len(texts)} messages; ordered by conversation timestamp",
             "one request per conversation; unit = user or assistant message >100 tokens, keyed by hash of whitespace-normalized text (case kept)",
             "request group = conversation_hash; also report share of repeats from the same hashed_ip (same user)"]
    return {"reqs": reqs, "notes": notes, "prompt_lens": prompt_lens}


BUILDERS = {
    "multihoprag": build_multihoprag,
    "quality": build_quality,
    "repobench": build_repobench,
    "swe_agent": build_swe,
    "wildchat": build_wildchat,
}
README_DIR = {"multihoprag": "multihoprag", "quality": "quality", "repobench": "repobench", "swe_agent": "swe", "wildchat": "wildchat"}


# ----------------------------------------------------------------------------- analysis
def analyze(name, built, rng):
    reqs = built["reqs"]
    seghash = {}
    n_occ = 0
    n_rep = 0
    req_has_rep = 0
    cls = defaultdict(int)
    sub = defaultdict(int)
    jacc, copies_all, copies_rel, copies_unrel, copies_capped = [], [], [], [], 0
    same_user = 0
    pairs = []          # (r, j, r_prev, j_prev) for the tail metric
    state = {}          # ukey -> dict(last=info, copies={pre_hash: info})
    unit_occ = []       # (r, j) of all unit occurrences, for unit-length sampling
    rep_occ = []
    for r, req in enumerate(reqs):
        g = req["group"]
        ph = 0
        pre_units = set()
        pre_ugroups = set()
        any_rep = False
        for j, (text, uk, ug) in enumerate(req["segs"]):
            if uk is not None:
                n_occ += 1
                unit_occ.append((r, j))
                info = (r, j, ph, frozenset(pre_units), g, frozenset(pre_ugroups), req.get("user"))
                st = state.get(uk)
                if st is not None:
                    n_rep += 1
                    any_rep = True
                    rep_occ.append((r, j))
                    lr, lj, lph, lpu, lg, lpug, luser = st["last"]
                    shared_u = bool(info[3] & lpu)
                    same_g = g is not None and g == lg
                    shared_ug = bool(info[5] & lpug)
                    if j == 0 and lj == 0:
                        c = "empty_both"
                    elif ph == lph:
                        c = "identical_prefix"
                    elif shared_u or same_g or shared_ug:
                        c = "related"
                        sub["related_shared_unit"] += shared_u
                        sub["related_group_only"] += (not shared_u)
                        sub["related_one_empty"] += (j == 0 or lj == 0)
                        sub["related_same_request"] += (r == lr)
                    else:
                        c = "unrelated"
                        sub["unrelated_one_empty"] += (j == 0 or lj == 0)
                    cls[c] += 1
                    if c in ("related", "unrelated"):
                        un = info[3] | lpu
                        if un:
                            jacc.append(len(info[3] & lpu) / len(un))
                        pairs.append((r, j, lr, lj))
                    if req.get("user") is not None and req.get("user") == luser:
                        same_user += 1
                    cp = st["copies"]
                    copies_all.append(len(cp))
                    nr = nu = 0
                    for k_, ci in enumerate(reversed(cp.values())):
                        if k_ >= COPY_SCAN_CAP:
                            copies_capped += 1
                            break
                        if ci[2] == ph:
                            continue
                        if (info[3] & ci[3]) or (g is not None and g == ci[4]) or (info[5] & ci[5]):
                            nr += 1
                        else:
                            nu += 1
                    copies_rel.append(nr)
                    copies_unrel.append(nu)
                    st["last"] = info
                    cp.pop(ph, None)
                    cp[ph] = info
                else:
                    state[uk] = {"last": info, "copies": {ph: info}}
                pre_units.add(uk)
                if ug is not None:
                    pre_ugroups.add(ug)
            if text not in seghash:
                seghash[text] = h64(text)
            ph = hash((ph, seghash[text]))
        req_has_rep += any_rep
        seghash.clear() if len(seghash) > 2_000_000 else None

    # distinct preceding contexts per repeated unit (over the whole stream)
    occ_count = defaultdict(int)
    for r, j in unit_occ:
        occ_count[reqs[r]["segs"][j][1]] += 1
    rep_units = [uk for uk, n in occ_count.items() if n >= 2]
    ctx_per_rep_unit = np.array([len(state[uk]["copies"]) for uk in rep_units]) if rep_units else np.array([0])

    # tail metric on a sample of related/unrelated repeats
    samp = pairs if len(pairs) <= TAIL_SAMPLE else rng.sample(pairs, TAIL_SAMPLE)
    keys = sorted({(r, j) for a in samp for (r, j) in ((a[0], a[1]), (a[2], a[3]))})
    def pre_tail(r, j):
        segs = reqs[r]["segs"][:j]
        out, n = [], 0
        for s in reversed(segs):
            out.append(s[0])
            n += len(s[0]) + len(SEP)
            if n >= TAIL_CHARS:
                break
        return SEP.join(reversed(out))[-TAIL_CHARS:] + (SEP if segs else "")
    tails = {}
    if keys:
        texts = [pre_tail(r, j) for r, j in keys]
        ids = []
        for i in range(0, len(texts), 4000):
            ids.extend(TOK(texts[i:i + 4000], add_special_tokens=False)["input_ids"])
        tails = {k: x[-64:] for k, x in zip(keys, ids)}
    suf, tj = [], []
    for r, j, lr, lj in samp:
        a, b = tails[(r, j)], tails[(lr, lj)]
        m = 0
        while m < min(len(a), len(b)) and a[-1 - m] == b[-1 - m]:
            m += 1
        suf.append(m)
        sa, sb = set(a), set(b)
        tj.append(len(sa & sb) / len(sa | sb) if (sa | sb) else 1.0)

    # prompt lengths
    if "prompt_lens" in built:
        plens, pnote = built["prompt_lens"](rng)
    else:
        idx = list(range(len(reqs))) if len(reqs) <= 5000 else rng.sample(range(len(reqs)), PROMPT_SAMPLE)
        plens = ntok([SEP.join(s[0] for s in reqs[i]["segs"]) for i in idx])
        pnote = f"full prompt (segments joined by blank line) of {'all' if len(idx) == len(reqs) else 'a sample of'} {len(idx)} requests"
    # unit lengths
    def ulen(occ):
        s = occ if len(occ) <= PROMPT_SAMPLE else rng.sample(occ, PROMPT_SAMPLE)
        return float(np.mean(ntok([reqs[r]["segs"][j][0] for r, j in s]))) if s else float("nan")

    pct = lambda a, q: float(np.percentile(a, q)) if len(a) else float("nan")
    reps = max(n_rep, 1)
    res = {
        "dataset": name,
        "n_requests": len(reqs),
        "prompt_tokens_mean": float(np.mean(plens)), "prompt_tokens_p50": pct(plens, 50), "prompt_tokens_p90": pct(plens, 90),
        "prompt_tokens_note": pnote,
        "unit_occurrences": n_occ, "distinct_units": len(state), "repeated_occurrences": n_rep,
        "reuse_rate": n_rep / max(n_occ, 1),
        "requests_with_repeat": req_has_rep / max(len(reqs), 1),
        "pct_identical_prefix": cls["identical_prefix"] / reps,
        "pct_related": cls["related"] / reps,
        "pct_unrelated": cls["unrelated"] / reps,
        "pct_empty_both": cls["empty_both"] / reps,
        "related_shared_unit": sub["related_shared_unit"] / reps,
        "related_group_only": sub["related_group_only"] / reps,
        "related_one_empty": sub["related_one_empty"] / reps,
        "related_same_request": sub["related_same_request"] / reps,
        "unrelated_one_empty": sub["unrelated_one_empty"] / reps,
        "pre_unit_jaccard_mean": float(np.mean(jacc)) if jacc else float("nan"),
        "pre_unit_jaccard_n": len(jacc),
        "tail64_suffix_match_mean": float(np.mean(suf)) if suf else float("nan"),
        "tail64_suffix_match_p50": pct(suf, 50),
        "tail64_set_jaccard_mean": float(np.mean(tj)) if tj else float("nan"),
        "tail64_n": len(samp),
        "unit_tokens_mean": ulen(unit_occ), "repeated_unit_tokens_mean": ulen(rep_occ),
        "copies_avail_per_repeat_p50": pct(copies_all, 50), "copies_avail_per_repeat_p90": pct(copies_all, 90),
        "copies_avail_per_repeat_mean": float(np.mean(copies_all)) if copies_all else float("nan"),
        "related_copies_per_repeat_p50": pct(copies_rel, 50), "related_copies_per_repeat_p90": pct(copies_rel, 90),
        "unrelated_copies_per_repeat_p50": pct(copies_unrel, 50), "unrelated_copies_per_repeat_p90": pct(copies_unrel, 90),
        "copy_scan_capped_repeats": copies_capped,
        "n_repeated_units": len(rep_units),
        "contexts_per_repeated_unit_p50": pct(ctx_per_rep_unit, 50), "contexts_per_repeated_unit_p90": pct(ctx_per_rep_unit, 90),
        "contexts_per_repeated_unit_max": int(ctx_per_rep_unit.max()),
    }
    if any(r.get("user") is not None for r in reqs[:10]):
        res["same_user_repeat_share"] = same_user / reps
    return res


def main():
    global TOK
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", default=os.environ.get("QWEN3_TOKENIZER", "Qwen/Qwen3-0.6B"))
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    from transformers import AutoTokenizer
    TOK = AutoTokenizer.from_pretrained(a.tokenizer)
    os.makedirs(OUT, exist_ok=True)
    names = [n for n in BUILDERS if not a.only or n in a.only.split(",")]
    results = []
    for n in names:
        t0 = time.time()
        rng = random.Random(SEED)
        built = BUILDERS[n]()
        tb = time.time() - t0
        res = analyze(n, built, rng)
        res["license"] = readme_license(README_DIR[n])
        res["notes"] = built["notes"]
        res["seconds"] = round(time.time() - t0, 1)
        print(f"[{n}] build {tb:.1f}s total {res['seconds']}s", json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.items() if k not in ("notes", "license", "prompt_tokens_note")}), flush=True)
        results.append(res)
        del built
        gc.collect()
    flat = [{k: v for k, v in r.items() if k not in ("notes", "license")} | {"license": r["license"]["yaml_license"]} for r in results]
    df = pd.DataFrame(flat)
    sfx = "" if not a.only else "_" + a.only.replace(",", "_")
    df.to_csv(os.path.join(OUT, f"summary{sfx}.csv"), index=False, float_format="%.4f")
    json.dump({"params": {"seed": SEED, "prompt_sample": PROMPT_SAMPLE, "tail_sample": TAIL_SAMPLE, "tail_chars": TAIL_CHARS,
                          "copy_scan_cap": COPY_SCAN_CAP, "tokenizer": a.tokenizer},
               "definitions": {
                   "reuse_rate": "repeated unit occurrences / all unit occurrences (repeat = unit seen in an earlier request or earlier in the same request)",
                   "classes": "each repeat vs the MOST RECENT earlier occurrence: empty_both (both at position 0, no preceding text) > identical_prefix (same preceding segment sequence) > related (shared preceding unit, same request group, or shared source group among preceding units) > unrelated",
                   "copies_avail_per_repeat": "distinct preceding contexts among earlier occurrences of the unit at the time of the repeat",
                   "related/unrelated_copies_per_repeat": "of those copies, how many (excluding an identical-prefix one) are related / unrelated to the current context (scan capped at copy_scan_cap most recent)",
                   "contexts_per_repeated_unit": "over the whole stream, distinct preceding contexts per unit occurring >=2 times",
                   "tail64": "last 64 Qwen3 tokens before the unit (tokenizing the last tail_chars chars of preceding text) for related/unrelated repeats vs the previous occurrence: exact suffix-match length and token-set Jaccard",
               },
               "datasets": results}, open(os.path.join(OUT, f"summary{sfx}.json"), "w"), indent=1, default=str)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
