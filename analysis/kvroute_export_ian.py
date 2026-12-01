#!/usr/bin/env python3
"""Convert the H100 SQuAD donor-episode labels (step N42, second account) to Ian's E1 formats.

Ian's verifier contract (docs/KV_ROUTING_HANDOFF.md, docs/KV_E1_CPU_PILOT.md) asks for
episodes.jsonl and observations.parquet. Our probe (harness/kvroute_episodes.py, job 510938, H100,
Qwen3-8B BF16, transformers 5.19, layers 0-4) computes exactly his three per-row measures:
  s   = mean over the 32 query heads of (question attention to the row) x (L1 of the layer-5 V
        difference over the 128 dims of that head's KV head)       -> his `measure()` column 0
  e   = mean squared layer-5 V difference over the 8 KV heads x 128 dims -> column 1
  l1  = mean absolute layer-5 V difference (same averaging)           -> column 2
Question attention: softmax over all visible keys, averaged over the question anchor rows (the last
<= 32 tokens of the question segment); Ian averages over all question positions, which is the same
set for SQuAD questions shorter than 32 tokens.

Mapping of our episode to his:  donors = A, B ([prefix][P]);  primes = X (vs A), Y (vs B);
target = Z (scored against both).  request id = SQuAD id of Z's question.
Design differences to state when using the data: our prefixes are three 160-token paragraphs from
OTHER articles (his: one 40-token context from the same article); 10 episodes per article (his: 1);
prefix Z shares its last 0/1/2 paragraphs with A or B; 10% identical donors; mean target 629 tokens.

  export  -> OUT/full/{episodes.jsonl, observations.parquet}  (all 1,120 episodes; committed gzipped)
             OUT/oracle/{episodes.jsonl, <request>.prepare.npz}  (one episode per article, for
             `python -m analysis.kv_e1_oracle freeze|evaluate`; held-out outcomes withheld)
             OUT/manifest.json
  reveal  -> OUT/oracle/<request>.reveal.npz for held-out episodes (run AFTER Ian's freeze)
"""
import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np

PAIRS = {0: ("prime", "A", "X"), 1: ("prime", "B", "Y"), 2: ("paired_target", "A", "Z"),
         3: ("paired_target", "B", "Z")}
TICK = {("prime", "A"): 1, ("prime", "B"): 3, ("paired_target", "A"): 5, ("paired_target", "B"): 5}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(a):
    import pyarrow.parquet as pq
    E = json.load(open(a.episodes))["episodes"]
    Z = np.load(a.labels)
    qid = {}
    for path in (a.squad_train, a.squad_dev):
        for r in pq.read_table(path, columns=["id", "title", "question"]).to_pylist():
            qid.setdefault((r["title"], r["question"]), []).append(r["id"])
    # (episode, pair) -> [L, 3] (s, e, l1), rows in passage order
    order = np.lexsort((Z["row"], Z["pair"], Z["episode"]))
    ep, pair = Z["episode"][order], Z["pair"][order]
    vals = np.stack([Z["s"][order], Z["mse"][order], Z["l1"][order]], 1).astype(np.float64)
    rowidx = Z["row"][order]
    key = ep.astype(np.int64) * 4 + pair
    starts = np.r_[0, np.flatnonzero(np.diff(key)) + 1]
    ends = np.r_[starts[1:], len(key)]
    tab = {}
    for st, en in zip(starts, ends):
        k = int(key[st])
        e, p = divmod(k, 4)
        L = E[e]["plen"]
        assert en - st == L and (rowidx[st:en] == np.arange(L)).all(), (e, p)
        tab[(e, p)] = vals[st:en]
    return E, tab, qid


def splits(E, seed):
    dev = sorted({e["family"] for e in E if e["split"] == "test"})
    random.Random(seed).shuffle(dev)
    val = set(dev[:len(dev) // 2])
    return {e["family"]: ("train" if e["split"] == "train" else "validation" if e["family"] in val else "test")
            for e in E}


def ian_episode(e, ex, split, qid):
    def prompt(p):
        return {"tokens": p["ids"], "start": p["pstart"], "question": p["anchors"] or []}
    # SQuAD repeats some question texts within an article; take an id that is not the target's
    pick = lambda k: next(i for i in qid[(ex["family"], ex["questions"][k])] if i != ex["qid_Z"])  # noqa: E731
    qids = [pick("X"), pick("Y"), ex["qid_Z"]]
    return {"family": ex["family"], "split": split, "request": ex["qid_Z"], "length": ex["plen"],
            "question_ids": qids, "answers": list(ex["answer_Z"]),
            "donors": [prompt(ex["A"]), prompt(ex["B"])], "primes": [prompt(ex["X"]), prompt(ex["Y"])],
            "target": prompt(ex["Z"]),
            # extra fields (ignored by Ian's code): our episode design
            "n42_episode": e, "n42_source_split": ex["split"], "identical_donors": ex["ident"],
            "target_shares_last_paragraphs": ex["zshare"], "shared_with": ex["zside"]}


def export(a):
    import pyarrow as pa
    import pyarrow.parquet as pq
    out = Path(a.out)
    (out / "full").mkdir(parents=True, exist_ok=True)
    (out / "oracle").mkdir(parents=True, exist_ok=True)
    E, tab, qid = load(a)
    sp = splits(E, a.seed)
    eps = [ian_episode(e, ex, sp[ex["family"]], qid) for e, ex in enumerate(E)]
    with open(out / "full" / "episodes.jsonl", "w") as f:
        for x in eps:
            f.write(json.dumps(x) + "\n")
    rows = []
    for e, (x, ex) in enumerate(zip(eps, E)):
        for p, (stage, w, t) in PAIRS.items():
            vals = tab[(e, p)]
            donor, tgt = ex[w], ex[t]
            req = x["question_ids"][0 if t == "X" else 1] if stage == "prime" else x["request"]
            for i, (s, m, l1) in enumerate(vals):
                rows.append({"family": x["family"], "split": x["split"], "episode": x["request"], "request": req,
                             "worker": w, "generation": f'{x["request"]}-{w}', "stage": stage,
                             "source": donor["pstart"] + i, "target": tgt["pstart"] + i,
                             "s": float(s), "e": float(m), "mean_abs_drift": float(l1),
                             "logical_ready_tick": TICK[(stage, w)], "n42_episode": e})
    pq.write_table(pa.Table.from_pylist(rows), out / "full" / "observations.parquet", compression="zstd")
    # one episode per article for Ian's oracle (it requires one independent target per family)
    seen, sub = set(), []
    for e, x in enumerate(eps):
        if x["family"] in seen:
            continue
        seen.add(x["family"])
        sub.append((e, x))
        prior = np.stack([tab[(e, 0)], tab[(e, 1)]])
        outcome = np.stack([tab[(e, 2)], tab[(e, 3)]])
        if x["split"] == "train":
            np.savez(out / "oracle" / f'{x["request"]}.prepare.npz', prior=prior, outcome=outcome)
        else:
            np.savez(out / "oracle" / f'{x["request"]}.prepare.npz', prior=prior)
    with open(out / "oracle" / "episodes.jsonl", "w") as f:
        for _, x in sub:
            f.write(json.dumps(x) + "\n")
    manifest = dict(
        source="second nano5 account (u4781754), step N42, Slurm job 510938, node hgpn02, 2026-12-01",
        model="Qwen/Qwen3-8B (BF16), HF transformers 5.19.0, torch 2.13.0+cu129, NVIDIA H100 80GB HBM3",
        probe="layers 0-4 fresh (zero-based block 4 = human layer 5), sdpa attention; anchor attention "
              "recomputed in FP32 from block-4 queries/keys; scores in FP32",
        columns_match="s, e (MSE), mean_abs_drift == Ian's kv_e1_probe.measure() columns 0, 1, 2",
        episodes_full=len(eps), observation_rows=len(rows),
        split_counts={k: sum(1 for x in eps if x["split"] == k) for k in ("train", "validation", "test")},
        oracle_subset=dict(episodes=len(sub), rule="first episode of each article in build order",
                           split_counts={k: sum(1 for _, x in sub if x["split"] == k)
                                         for k in ("train", "validation", "test")}),
        split_rule=f"train = 64 SQuAD-train articles; SQuAD-dev articles shuffled with seed {a.seed}, "
                   "first half validation, second half test",
        design_differences=["prefixes: three 160-token paragraphs from other SQuAD-train articles "
                            "(Ian: one 40-token context from the same article)",
                            "10 episodes (paragraphs) per article; only the oracle subset is one per article",
                            "target prefix shares its last 0/1/2 paragraphs with donor A or B; 10% identical donors",
                            "anchors = last <= 32 question tokens (incl. the 'Question:' header tokens)",
                            "mean target length 629 tokens (Ian E1: 113-279)"],
        inputs={"episodes": a.episodes, "episodes_sha256": sha(a.episodes),
                "labels": a.labels, "labels_sha256": sha(a.labels)},
        outputs={"full/episodes.jsonl": sha(out / "full" / "episodes.jsonl"),
                 "full/observations.parquet": sha(out / "full" / "observations.parquet"),
                 "oracle/episodes.jsonl": sha(out / "oracle" / "episodes.jsonl")})
    json.dump(manifest, open(out / "manifest.json", "w"), indent=2)
    print(json.dumps({k: manifest[k] for k in ("episodes_full", "observation_rows", "split_counts", "oracle_subset")}))


def reveal(a):
    out = Path(a.out)
    E, tab, qid = load(a)
    n = 0
    for line in open(out / "oracle" / "episodes.jsonl"):
        x = json.loads(line)
        if x["split"] == "train":
            continue
        e = x["n42_episode"]
        np.savez(out / "oracle" / f'{x["request"]}.reveal.npz', outcome=np.stack([tab[(e, 2)], tab[(e, 3)]]))
        n += 1
    print(f"revealed {n} held-out outcomes")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["export", "reveal"])
    ap.add_argument("--episodes", default="data_ext/kvroute_squad_episodes.json")
    ap.add_argument("--labels", default="results/raw/kvroute_h100_qwen3-8b.npz")
    ap.add_argument("--squad-train", default="data_ext/squad_v11_train.parquet")
    ap.add_argument("--squad-dev", default="data_ext/squad_v11_dev.parquet")
    ap.add_argument("--out", default="results/kv/h100_n42")
    ap.add_argument("--seed", type=int, default=20261201)
    a = ap.parse_args()
    {"export": export, "reveal": reveal}[a.stage](a)


if __name__ == "__main__":
    main()
