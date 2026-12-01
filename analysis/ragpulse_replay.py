#!/usr/bin/env python3
"""CPU replay of the RAGPulse trace: how often is per-copy "reuse history" available?

Question: a router that picks between two GPU replicas using the *history* of each
replica's cached copy of a retrieved passage (the reuse-quality measurement seen the
last time that copy was used) needs that history to exist on BOTH replicas to make a
comparative decision.  This script measures, on the real RAGPulse trace, how often a
request has a passage that is (a) resident on both replicas, (b) "observed" (had a
prior local hit, hence a measurement) on both replicas, (c) observed on >=1 replica.

Model (interpretations are listed explicitly; see also the README-style notes below):
  * Arrivals sorted stably by float(timestamp). Two replicas, cold start.
  * Each replica: passage-level LRU, capacity = token budget = sum(token_length) of
    resident passages. A passage longer than the budget is never admitted.
  * Duplicate passage ids inside one request are de-duplicated (first occurrence kept).
    Passage-level fractions are over de-duplicated (request, passage) occurrences.
  * Visibility: all arrivals sharing a timestamp are evaluated (stats, routing,
    hit/miss, all-miss test) against a frozen snapshot of state before that timestamp;
    their state updates are then applied in arrival order.
  * Routing: round_robin (global arrival index % 2), random (seeded per budget/admission
    from a fixed seed), affinity (replica holding more of the request's passage tokens
    in the snapshot; ties -> round robin).
  * Hit: passage resident on the chosen replica in the snapshot.  On update, hit
    passages still resident are LRU-touched and become "observed" on that replica
    (a local hit is the opportunity for the verifier to measure that copy).
  * Admission: all_miss -> the request's passages are admitted on the chosen replica
    only if NONE of its passages was resident there (literal reading); always -> every
    missing passage is admitted.  Admission alone does not create an observation.
    Within an update, hits are touched first, then misses admitted in request order.
  * Observation is lost when the passage is evicted from that replica (re-admission
    gives a fresh, unobserved copy).
  * Arrival-level condition holds if >=1 of its passages satisfies it (state before
    its timestamp).  Hit rate = hit occurrences / all passage occurrences (and the same
    by tokens).

Usage:
  python analysis/ragpulse_replay.py [--trace ...] [--passages ...] [--out ...]
"""
import argparse
import csv
import json
import os
import random
import statistics
import time
from collections import OrderedDict

BUDGETS = [4096, 16384, 32768, 65536, 131072, 262144]
POLICIES = ["round_robin", "random", "affinity"]
ADMISSIONS = ["all_miss", "always"]
SEED = 12345


def load(trace_path, passages_path):
    plen = {}
    with open(passages_path) as f:
        for line in f:
            d = json.loads(line)
            plen[int(d["passage_id"])] = int(d["token_length"])
    reqs = []
    with open(trace_path) as f:
        for i, line in enumerate(f):
            d = json.loads(line)
            seen, ps = set(), []
            for p in d["hash_ids"]["passages_ids"]:
                p = int(p)
                if p not in seen:
                    seen.add(p)
                    ps.append(p)
            reqs.append((float(d["timestamp"]), i, tuple(ps)))
    reqs.sort(key=lambda r: (r[0], r[1]))  # stable by timestamp
    groups, cur, cur_t = [], [], None
    for t, _, ps in reqs:
        if cur and t != cur_t:
            groups.append(cur)
            cur = []
        cur_t = t
        cur.append(ps)
    if cur:
        groups.append(cur)
    return plen, reqs, groups


class Replica:
    __slots__ = ("cap", "used", "lru", "obs")

    def __init__(self, cap):
        self.cap = cap
        self.used = 0
        self.lru = OrderedDict()  # pid -> tokens, oldest first
        self.obs = set()

    def touch(self, p):
        self.lru.move_to_end(p)

    def admit(self, p, tok):
        if p in self.lru:
            self.lru.move_to_end(p)
            return
        if tok > self.cap:
            return
        while self.used + tok > self.cap:
            q, qt = self.lru.popitem(last=False)
            self.used -= qt
            self.obs.discard(q)
        self.lru[p] = tok
        self.used += tok


def run(groups, plen, policy, admission, budget):
    R = [Replica(budget), Replica(budget)]
    rng = random.Random(f"{SEED}-{budget}-{admission}")
    n_arr = 0
    a_both_res = a_both_obs = a_one_obs = 0
    p_occ = p_both_res = p_both_obs = p_one_obs = 0
    hits = 0
    tok_occ = tok_hit = 0
    for grp in groups:
        updates = []
        for ps in grp:  # evaluate against frozen snapshot
            r0, r1 = R
            br = bo = oo = False
            in0 = [p in r0.lru for p in ps]
            in1 = [p in r1.lru for p in ps]
            for k, p in enumerate(ps):
                res_both = in0[k] and in1[k]
                o0 = p in r0.obs
                o1 = p in r1.obs
                if res_both:
                    p_both_res += 1
                    br = True
                if o0 and o1:
                    p_both_obs += 1
                    bo = True
                if o0 or o1:
                    p_one_obs += 1
                    oo = True
            p_occ += len(ps)
            a_both_res += br
            a_both_obs += bo
            a_one_obs += oo
            if policy == "round_robin":
                c = n_arr % 2
            elif policy == "random":
                c = rng.randrange(2)
            else:  # affinity
                t0 = sum(plen[p] for k, p in enumerate(ps) if in0[k])
                t1 = sum(plen[p] for k, p in enumerate(ps) if in1[k])
                c = 0 if t0 > t1 else 1 if t1 > t0 else n_arr % 2
            hit = in0 if c == 0 else in1
            nh = sum(hit)
            hits += nh
            for k, p in enumerate(ps):
                tok_occ += plen[p]
                if hit[k]:
                    tok_hit += plen[p]
            updates.append((c, ps, hit, nh))
            n_arr += 1
        for c, ps, hit, nh in updates:  # apply in arrival order
            r = R[c]
            for k, p in enumerate(ps):
                if hit[k] and p in r.lru:
                    r.touch(p)
                    r.obs.add(p)
            if admission == "always" or nh == 0:
                for k, p in enumerate(ps):
                    if not hit[k]:
                        r.admit(p, plen[p])
    pct = lambda a, b: round(100.0 * a / b, 3) if b else 0.0
    return {
        "policy": policy, "admission": admission, "budget_tokens": budget,
        "arrivals": n_arr,
        "arr_both_resident": a_both_res, "arr_both_resident_pct": pct(a_both_res, n_arr),
        "arr_both_observed": a_both_obs, "arr_both_observed_pct": pct(a_both_obs, n_arr),
        "arr_one_observed": a_one_obs, "arr_one_observed_pct": pct(a_one_obs, n_arr),
        "passage_occ": p_occ,
        "psg_both_resident": p_both_res, "psg_both_resident_pct": pct(p_both_res, p_occ),
        "psg_both_observed": p_both_obs, "psg_both_observed_pct": pct(p_both_obs, p_occ),
        "psg_one_observed": p_one_obs, "psg_one_observed_pct": pct(p_one_obs, p_occ),
        "hit_occ": hits, "hit_rate_pct": pct(hits, p_occ),
        "token_hit_rate_pct": pct(tok_hit, tok_occ),
    }


def trace_stats(reqs, plen):
    npp = [len(ps) for _, _, ps in reqs]
    seen, repeats, occ = set(), 0, 0
    for _, _, ps in reqs:
        for p in ps:
            occ += 1
            if p in seen:
                repeats += 1
            seen.add(p)
    toks = [plen[p] for p in seen]
    ts = [t for t, _, _ in reqs]
    return {
        "arrivals": len(reqs),
        "distinct_timestamps": len(set(ts)),
        "span_s": ts[-1] - ts[0],
        "passages_per_req_mean": statistics.mean(npp),
        "passages_per_req_median": statistics.median(npp),
        "distinct_passages": len(seen),
        "passage_occ_dedup": occ,
        "repeat_occ_frac": repeats / occ,
        "median_passage_tokens_distinct": statistics.median(toks),
        "median_passage_tokens_occ": statistics.median(plen[p] for _, _, ps in reqs for p in ps),
        "distinct_passage_tokens_total": sum(toks),
    }


def main():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", default=os.path.join(root, "data_ext/ragpulse/0_trace.jsonl"))
    ap.add_argument("--passages", default=os.path.join(root, "data_ext/ragpulse/2_passages.jsonl"))
    ap.add_argument("--out", default=os.path.join(root, "results/analysis/ragpulse/ragpulse_replay.csv"))
    args = ap.parse_args()
    t0 = time.time()
    plen, reqs, groups = load(args.trace, args.passages)
    st = trace_stats(reqs, plen)
    print("trace stats:")
    for k, v in st.items():
        print(f"  {k}: {v:.4g}" if isinstance(v, float) else f"  {k}: {v}")
    rows = []
    for pol in POLICIES:
        for adm in ADMISSIONS:
            for b in BUDGETS:
                rows.append(run(groups, plen, pol, adm, b))
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    hdr = (f"{'policy':<12}{'admit':<9}{'budget':>7} | {'bothRes':>13} {'bothObs':>13} {'oneObs':>13}"
           f" | {'pBothRes':>8} {'pBothObs':>8} {'pOneObs':>8} | {'hit%':>6} {'tokHit%':>7}")
    print("\n" + hdr + "\n" + "-" * len(hdr))
    for r in rows:
        print(f"{r['policy']:<12}{r['admission']:<9}{r['budget_tokens']:>7} | "
              f"{r['arr_both_resident']:>5} {r['arr_both_resident_pct']:6.2f}% "
              f"{r['arr_both_observed']:>5} {r['arr_both_observed_pct']:6.2f}% "
              f"{r['arr_one_observed']:>5} {r['arr_one_observed_pct']:6.2f}% | "
              f"{r['psg_both_resident_pct']:7.2f}% {r['psg_both_observed_pct']:7.2f}% "
              f"{r['psg_one_observed_pct']:7.2f}% | {r['hit_rate_pct']:5.2f}% {r['token_hit_rate_pct']:6.2f}%")
    print(f"\nwrote {args.out}  ({time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
