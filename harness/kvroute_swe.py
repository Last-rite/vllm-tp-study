#!/usr/bin/env python3
"""Donor-routing episodes from real coding-agent traces (SWE-agent trajectories, CC-BY-4.0).

A *unit* is a tool output (observation message) that recurs within the same SWE-bench task, either later
in the same run or in another run of the task, after a different history. Each occurrence's preceding
history is a different context, so each is a different cached copy of the unit. An episode takes five
occurrences of one unit with distinct histories:
  donor A, donor B   = [history][unit]                          (two cached copies, one per GPU)
  history X vs A, Y vs B, target Z vs both = [history][unit][next agent action, first <= 32 tokens]
The "question" rows (gate anchors) are the agent's next action after the unit, the tokens a real step
would attend from. Histories are the rendered messages before the unit (system prompt excluded), cut to
the last --max-context tokens. Families = SWE-bench instances (split by instance).

  build  (CPU) -> --out-probe (input of harness/kvroute_episodes.py probe) and --out-ian (Ian's E1 format)
  export (CPU) -> observations.parquet in Ian's schema from the probe npz
"""
import argparse
import hashlib
import json
import random
from collections import defaultdict

ROLE = {"user": "observation", "ai": "assistant"}


def build(a):
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    enc = lambda s: tok(s, add_special_tokens=False)["input_ids"]  # noqa: E731
    rng = random.Random(a.seed)
    rows = pq.read_table(a.parquet, columns=["instance_id", "trajectory"]).to_pylist()
    by_inst = defaultdict(list)
    for r in rows:
        by_inst[r["instance_id"]].append(r["trajectory"])
    # occurrences of each unit: (instance, traj, msg index)
    occ = defaultdict(list)
    for inst, trajs in by_inst.items():
        for t, tr in enumerate(trajs):
            for i, m in enumerate(tr):
                if i < 2 or m["role"] != "user" or not m["text"] or i + 1 >= len(tr) or tr[i + 1]["role"] != "ai":
                    continue
                h = hashlib.sha1(m["text"].strip().encode()).hexdigest()
                occ[(inst, h)].append((t, i))
    cache = {}

    def seg(role, text):
        key = (role, text)
        if key not in cache:
            cache[key] = enc(f"\n\n[{ROLE.get(role, role)}]\n" + text.strip())
        return cache[key]

    def render(inst, t, i, with_q):
        tr = by_inst[inst][t]
        hist = []
        for m in tr[1:i]:                                  # skip the system message
            hist += seg(m["role"], m["text"] or "")
        hist = hist[-a.max_context:]
        unit = seg("user", tr[i]["text"])
        ids = hist + unit
        start = len(hist)
        anchors = []
        if with_q:
            q = seg("ai", tr[i + 1]["text"] or "")[:32]
            anchors = list(range(len(ids), len(ids) + len(q)))
            ids = ids + q
        return ids, start, anchors, unit, hist

    cands = []
    for (inst, h), lst in occ.items():
        u = seg("user", by_inst[inst][lst[0][0]][lst[0][1]]["text"])
        if not (a.min_unit <= len(u) <= a.max_unit):
            continue
        # distinct histories only
        seen, uniq = set(), []
        for t, i in lst:
            hk = hashlib.sha1(json.dumps(render(inst, t, i, False)[4]).encode()).hexdigest()
            if hk not in seen:
                seen.add(hk)
                uniq.append((t, i))
        if len(uniq) >= 5:
            cands.append((inst, h, uniq))
    rng.shuffle(cands)
    insts = sorted({c[0] for c in cands})
    rng.shuffle(insts)
    n_tr = int(len(insts) * a.train_frac)
    split = {x: ("train" if k < n_tr else ("validation" if k < n_tr + (len(insts) - n_tr) // 2 else "test"))
             for k, x in enumerate(insts)}
    per_inst = defaultdict(int)
    probe_eps, ian_eps = [], []
    for inst, h, uniq in cands:
        if per_inst[inst] >= a.max_per_instance or len(probe_eps) >= a.max_episodes:
            continue
        per_inst[inst] += 1
        o = rng.sample(uniq, 5)
        roles = dict(zip("ABXYZ", o))
        pe = {"split": "train" if split[inst] == "train" else "test", "family": inst, "ident": False,
              "zshare": -1, "zside": "", "questions": {}, "answer_Z": [], "qid_Z": f"{inst}:{h[:12]}"}
        ie = {"family": inst, "split": split[inst], "request": f"{inst}:{h[:12]}", "answers": [],
              "donors": [], "primes": [], "target": None}
        for n in "ABXYZ":
            t, i = roles[n]
            ids, start, anchors, unit, _ = render(inst, t, i, n in "XYZ")
            pe[n] = {"ids": ids, "pstart": start, "anchors": anchors or None}
            pe["plen"] = len(unit)
            if n in "XYZ":
                pe["questions"][n] = by_inst[inst][t][i + 1]["text"][:300]
            rec = {"tokens": ids, "start": start, "question": anchors}
            if n in "AB":
                ie["donors"].append(rec)
            elif n in "XY":
                ie["primes"].append(rec)
            else:
                ie["target"] = rec
        ie["length"] = pe["plen"]
        ie["question_ids"] = [f"{inst}:{h[:12]}:X", f"{inst}:{h[:12]}:Y", ie["request"]]
        probe_eps.append(pe)
        ian_eps.append(ie)
    meta = {"source": "nebius/SWE-agent-trajectories train-00000-of-00012 (CC-BY-4.0)", "n": len(probe_eps),
            "instances": len({e["family"] for e in probe_eps}),
            "split_counts": {s: sum(e["split"] == s for e in ian_eps) for s in ("train", "validation", "test")},
            "max_context": a.max_context, "unit_tokens": [a.min_unit, a.max_unit], "seed": a.seed,
            "mean_target_len": sum(len(e["Z"]["ids"]) for e in probe_eps) / max(1, len(probe_eps)),
            "mean_unit_len": sum(e["plen"] for e in probe_eps) / max(1, len(probe_eps))}
    json.dump({"meta": meta, "episodes": probe_eps}, open(a.out_probe, "w"))
    with open(a.out_ian, "w") as f:
        for e in ian_eps:
            f.write(json.dumps(e) + "\n")
    print(json.dumps(meta))


def export(a):
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq
    eps = [json.loads(line) for line in open(a.ian)]
    z = dict(np.load(a.labels))             # load arrays once
    order = np.lexsort((z["row"], z["pair"], z["episode"]))
    ep, pair = z["episode"][order], z["pair"][order]
    vals = np.stack([z["s"][order], z["mse"][order], z["l1"][order]], 1)
    rowv = z["row"][order]
    stage = {0: ("prime", "A"), 1: ("prime", "B"), 2: ("paired_target", "A"), 3: ("paired_target", "B")}
    rows = []
    done = set()
    for k in range(len(ep)):
        e, p = int(ep[k]), int(pair[k])
        x = eps[e]
        st, w = stage[p]
        donor = x["donors"]["AB".index(w)]
        tgt = x["primes"]["AB".index(w)] if st == "prime" else x["target"]
        done.add(e)
        rows.append({"family": x["family"], "split": x["split"], "episode": x["request"],
                     "request": x["question_ids"]["AB".index(w)] if st == "prime" else x["request"],
                     "worker": w, "generation": f'{x["request"]}-{w}', "stage": st,
                     "source": donor["start"] + int(rowv[k]), "target": tgt["start"] + int(rowv[k]),
                     "s": float(vals[k, 0]), "e": float(vals[k, 1]), "mean_abs_drift": float(vals[k, 2]),
                     "logical_ready_tick": 1 if (st, w) == ("prime", "A") else 3 if st == "prime" else 5})
    pq.write_table(pa.Table.from_pylist(rows), a.out, compression="zstd")
    with open(a.out_eps, "w") as f:
        for e in sorted(done):
            f.write(json.dumps(eps[e]) + "\n")
    print(f"{len(rows)} rows, {len(done)} episodes")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--parquet", default="data_ext/public/swe/train-00000-of-00012.parquet")
    b.add_argument("--tokenizer", required=True)
    b.add_argument("--out-probe", default="data_ext/swe_episodes_probe.json")
    b.add_argument("--out-ian", default="data_ext/swe_episodes_ian.jsonl")
    b.add_argument("--max-context", type=int, default=6144)
    b.add_argument("--min-unit", type=int, default=48)
    b.add_argument("--max-unit", type=int, default=512)
    b.add_argument("--max-episodes", type=int, default=420)
    b.add_argument("--max-per-instance", type=int, default=4)
    b.add_argument("--train-frac", type=float, default=0.6)
    b.add_argument("--seed", type=int, default=20261202)
    x = sub.add_parser("export")
    x.add_argument("--ian", default="data_ext/swe_episodes_ian.jsonl")
    x.add_argument("--labels", required=True)
    x.add_argument("--out", required=True)
    x.add_argument("--out-eps", required=True)
    a = ap.parse_args()
    {"build": build, "export": export}[a.cmd](a)


if __name__ == "__main__":
    main()
