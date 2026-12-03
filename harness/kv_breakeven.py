#!/usr/bin/env python3
"""Where does selective KV reuse start to beat full computation? Break-even vs reusable passage length.

Uses Last-rite's executor unchanged (harness/kv_executor.py, branch kv/executor): the packed sparse path
computes every row in blocks 0-4 and only the active rows in blocks 5-35, with donor K/V for reused rows,
timed with CUDA events. E3 (12/02) found 3.8 ms fixed overhead + 21.5 us per active row at ~643-token
prompts, so reuse only paid off when > ~178 rows were skipped; SQuAD passages (~170 rows) cannot get there.

Episodes (build, CPU): one SQuAD 1.1 dev article per episode; the reusable passage P is consecutive
paragraphs of that article cut to exactly L tokens, L in --lengths. Donor A = [prefix A][P]; target =
[prefix Z][P][question about a paragraph inside P]. Prefixes are 128-token excerpts of OTHER articles.
Format = Ian's E1 episode schema, so kv_executor.episode_case() reads it.

Timing (time, GPU): per episode
  dense      packed all-fresh path (the same implementation, every row in every block)
  reuse f    passage rows with the lowest layer-5 gate scores against donor A reused, f in --fractions
             (f = 1.0 reuses the whole passage); question, tail and prefix rows always fresh
Each setting gets one untimed warm-up call, then --repeats timed calls. Also records how many passage rows
pass the gate at the two thresholds used so far (E1 1.09e-3, N42 5.35e-4) and whether the first token
matches the reference dense prefill.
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


def log(msg):
    print(f"[breakeven {time.perf_counter() - T0:7.1f}s] {msg}", flush=True)


def build(a):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(a.tokenizer)
    enc = lambda s: tok.encode(s, add_special_tokens=False).ids  # noqa: E731
    arts = sorted(json.load(open(a.squad))["data"], key=lambda x: x["title"])
    rng = random.Random(a.seed)
    rng.shuffle(arts)
    lengths = [int(x) for x in a.lengths.split(",")]
    sep, header = enc("\n\n"), enc("\n\nQuestion:")
    pool = [enc(p["context"])[:128] for art in arts[-8:] for p in art["paragraphs"][:12]]   # prefix pool (last 8 articles)
    eps, k = [], 0
    for L in lengths:
        made = 0
        for art in arts[:-8]:
            if made >= a.per_length:
                break
            paras = art["paragraphs"]
            ids, spans = [], []
            for p in paras:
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
            qa = rng.choice(inside[-1]["qas"])
            pa, pb, pz = rng.sample(pool, 3)
            question = enc(" " + qa["question"])

            def prompt(prefix, q=None):
                toks = prefix + sep + P
                qpos = []
                if q:
                    toks = toks + header + q
                    qpos = list(range(len(toks) - len(q), len(toks)))
                return {"tokens": toks, "start": len(prefix) + len(sep), "question": qpos}
            eps.append({"family": art["title"], "split": "test", "request": f"L{L}-{qa['id']}", "length": L,
                        "question_ids": [qa["id"]] * 3, "answers": [x["text"] for x in qa["answers"]],
                        "donors": [prompt(pa), prompt(pb)], "primes": [],
                        "target": prompt(pz, question), "n42_episode": k, "passage_len": L})
            k += 1
            made += 1
        body = arts[:-8]
        arts = body[a.per_length:] + body[:a.per_length] + arts[-8:]   # rotate so lengths use different articles
    with open(a.out, "w") as f:
        for e in eps:
            f.write(json.dumps(e) + "\n")
    log(f"{len(eps)} episodes, lengths {lengths}, mean target tokens "
        f"{sum(len(e['target']['tokens']) for e in eps) / len(eps):.0f}")


TAU_E1, TAU_N42 = 1.0917953914031386e-3, 5.352537555154413e-4
COMPONENTS = ("probe_ms", "gate_ms", "feedback_ms", "assembly_ms", "upper_ms", "head_ms", "sparse_ms")


def run_configs(rows, ref, case, configs, repeats, base, dense_ft, N):
    """One untimed warm-up per setting, then `repeats` timed calls; one CSV row per timed call."""
    for name, f, act, kvx, gate in configs:
        kw = {"gate": gate} if gate is not None else {}
        ref.sparse(case, act, kvx, **kw)                                       # untimed warm-up
        for rep in range(repeats):
            r = ref.sparse(case, act, kvx, **kw)
            row = dict(base, config=name, reuse_frac=f, active_rows=len(r["active"]) if kvx is not None else N, repeat=rep)
            row.update({c: round(r.get(c, float("nan")), 4) for c in COMPONENTS})
            row["first_token_matches_dense"] = int(int(r["logits"].argmax()) == dense_ft)
            rows.append(row)


def time_cmd(a):
    import torch
    import kv_executor as kx
    kx.patch_qwen3()
    dev = torch.device(a.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model, _ = kx.load_hf(a.model, dev, a.dtype)
    ref = kx.Reference(model, 5)
    eps = kx.read_episodes(a.episodes)
    fracs = [float(x) for x in a.fractions.split(",")]
    gpu = torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu"
    log(f"{len(eps)} episodes on {gpu}, fractions {fracs}, repeats {a.repeats}")
    rows = []
    order = sorted(range(len(eps)), key=lambda i: (i % a.interleave, i))   # spread lengths over the budget
    done = 0
    for i in order:
        if time.perf_counter() - T0 > a.time_budget:   # sweeps still run after this
            log(f"time budget reached after {done} episodes")
            break
        e = eps[i]
        case = kx.episode_case(e)
        N, L = len(case["tokens"]), len(case["matched"])
        lg, _, _ = kx.prefill(model, case["tokens"])
        dense_ft = int(lg.argmax())
        kv, vp = ref.donor_kv(case, "A")
        s, _, _ = ref.gate(case, vp)
        order_rows = [t for _, t in sorted(zip(s, case["matched"]))]           # lowest score first
        pass_e1 = sum(x <= TAU_E1 for x in s)
        pass_n42 = sum(x <= TAU_N42 for x in s)
        base_fresh = sorted(set(case["unmatched"]) | set(case["mandatory"]))
        configs = [("dense", 0.0, list(range(N)), None, None)]
        for f in fracs:
            reuse = set(order_rows[:int(round(f * L))])
            configs.append((f"reuse{f:g}", f, sorted(set(base_fresh) | (set(case["matched"]) - reuse)), kv, None))
        if a.inpath_gate and hasattr(kx.DonorKV, "stack"):   # verifier inside the clock at Ian's N42 tau
            configs.append(("gate_inpath_n42", float("nan"), None, kv, dict(vp=vp, tau=TAU_N42)))
        run_configs(rows, ref, case, configs, a.repeats, dict(request=case["request"], family=case["family"],
                    passage_len=L, n_tokens=N, pass_rows_tau_e1=pass_e1, pass_rows_tau_n42=pass_n42), dense_ft, N)
        done += 1
        log(f"ep {done}: L={L} N={N} pass(e1)={pass_e1} pass(n42)={pass_n42} "
            f"dense={next(r['sparse_ms'] for r in rows if r['request'] == case['request'] and r['config'] == 'dense')} "
            f"reuse1={next(r['sparse_ms'] for r in rows if r['request'] == case['request'] and r['config'] == 'reuse1')}")
    sweeps = {}
    for spec in filter(None, a.sweep.split(",")):                       # "L:lo-hi": every active count lo..hi
        Ls, rng_ = spec.split(":")
        lo, hi = (int(x) for x in rng_.split("-"))
        e = next(e for e in eps if int(e["passage_len"]) == int(Ls))
        case = kx.episode_case(e)
        N, L = len(case["tokens"]), len(case["matched"])
        lg, _, _ = kx.prefill(model, case["tokens"])
        kv, vp = ref.donor_kv(case, "A")
        s, _, _ = ref.gate(case, vp)
        order_rows = [t for _, t in sorted(zip(s, case["matched"]))]
        base_fresh = sorted(set(case["unmatched"]) | set(case["mandatory"]))
        configs = []
        for n in range(lo, hi + 1):
            r_ = len(base_fresh) + L - n                                     # rows to reuse for n active rows
            if 0 <= r_ <= L:
                configs.append((f"sweep{n}", float("nan"), sorted(set(base_fresh) | (set(case["matched"]) - set(order_rows[:r_]))), kv, None))
        run_configs(rows, ref, case, configs, a.repeats, dict(request=case["request"], family=case["family"],
                    passage_len=L, n_tokens=N, pass_rows_tau_e1=-1, pass_rows_tau_n42=-1), int(lg.argmax()), N)
        sweeps[spec] = len(configs)
        log(f"sweep {spec}: {len(configs)} counts on {case['request']} (N={N})")
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out + ".csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    json.dump(dict(model=a.model, gpu=gpu, episodes=a.episodes, done=done, fractions=fracs, repeats=a.repeats,
                   dtype=a.dtype, executor="harness/kv_executor.py Reference.sparse (Last-rite, kv/executor b520286)", sweeps=sweeps,
                   slurm_job_id=os.environ.get("SLURM_JOB_ID"), step=os.environ.get("VTP_STEP"),
                   peak_mem_mb=torch.cuda.max_memory_allocated(dev) / 2**20 if dev.type == "cuda" else None),
              open(a.out + ".json", "w"), indent=2)
    log(f"wrote {a.out}.csv ({len(rows)} rows, {done} episodes)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--squad", default="data_ext/e1_assets/dev-v1.1.json")
    b.add_argument("--tokenizer", default="data_ext/e1_assets/tokenizer.json")
    b.add_argument("--lengths", default="256,512,1024,2048,4096")
    b.add_argument("--per-length", type=int, default=8)
    b.add_argument("--seed", type=int, default=20261203)
    b.add_argument("--out", default="data_ext/breakeven_episodes.jsonl")
    t = sub.add_parser("time")
    t.add_argument("--model", required=True)
    t.add_argument("--episodes", required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--fractions", default="0.25,0.5,0.75,0.9,1.0")
    t.add_argument("--repeats", type=int, default=3)
    t.add_argument("--interleave", type=int, default=8, help="order episodes so every length is reached early")
    t.add_argument("--dtype", default="bfloat16")
    t.add_argument("--device", default=None)
    t.add_argument("--time-budget", type=float, default=270, help="stop starting new episodes after this (s)")
    t.add_argument("--inpath-gate", action="store_true", help="also time the verifier inside the clock (tau N42)")
    t.add_argument("--sweep", default="", help="row-count sweeps after the episodes, e.g. 1024:790-905,512:370-450")
    a = ap.parse_args()
    {"build": build, "time": time_cmd}[a.cmd](a)


if __name__ == "__main__":
    main()
