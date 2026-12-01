"""Freeze and evaluate a paired intervention on the context before a shared passage."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from analysis.kv_e1_oracle import predict
from analysis.kv_history_sweep import decision_record, digest, jsonlines, SCENARIOS

HISTORY = Path("results/kv/history_sweep")
E1 = Path("results/kv/e1_cpu/freeze.json")
DOSES = (0, 10, 20, 30, 40)


def intervene(ep, owner, side, k):
    base = ep["target"]
    previous = ep["primes"][owner]
    assert base["start"] == previous["start"] == 41
    assert base["tokens"][40:41 + ep["length"]] == previous["tokens"][40:41 + ep["length"]]
    a, b = base["tokens"][:40], previous["tokens"][:40]
    if k not in DOSES or side not in ("near", "far"):
        raise ValueError((side, k))
    prefix = a[:40-k] + b[40-k:] if side == "near" else b[:k] + a[k:]
    matches = [x == y for x, y in zip(prefix, b, strict=True)]
    head = next((i for i, ok in enumerate(matches) if not ok), 40)
    tail = next((i for i, ok in enumerate(reversed(matches)) if not ok), 40)
    return dict(base, tokens=prefix + base["tokens"][40:]), head, tail


def token_id(prompt):
    return hashlib.sha256(np.asarray(prompt["tokens"], dtype="<i4").tobytes()).hexdigest()


def write(path, data):
    path.write_text(json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n")


def dependencies(args):
    return {str(p.name): digest(p) for p in (
        args.work/"fresh.jsonl", HISTORY/"fits.json", E1, args.out/"protocol.md",
        *sorted((args.work/"paired").glob("*.prepare.npz")))}


def freeze(args):
    dest = args.out/"choices.json"
    if dest.exists() or (args.out/"observations").exists():
        raise ValueError("use an empty experiment directory to freeze")
    fit = json.loads((HISTORY/"fits.json").read_text())
    original = json.loads(E1.read_text())["fit"]
    assert original["tau"] == fit["tau"] and fit["selected"] == "l1/none"
    records = []
    for ep in jsonlines(args.work/"fresh.jsonl"):
        with np.load(args.work/"paired"/(ep["request"]+".prepare.npz")) as shard:
            prior = shard["prior"]
        for owner in (0, 1):
            for k in DOSES:
                for side in ("near", "far"):
                    prompt, head, tail = intervene(ep, owner, side, k)
                    picks = decision_record(ep, prompt, prior, fit, SCENARIOS["both"], [])["chosen"]
                    orig = predict(dict(ep, target=prompt), prior, original)["arms"]
                    choices = {key: picks[key] for key in ("public", "l1/none")}
                    choices.update({key: "AB".index(orig[key]["selected"]) for key in ("metadata", "margin_mse")})
                    records.append(dict(family=ep["family"], request=ep["request"], owner=owner, side=side,
                                        k=k, head=head, tail=tail, token_id=token_id(prompt), chosen=choices))
    write(dest, records)
    write(args.out/"seal.json", dict(inputs=dependencies(args), choices=digest(dest), tau=fit["tau"]))


def reveal(args):
    import torch
    from analysis.kv_e1_probe import Probe, measure
    seal = json.loads((args.out/"seal.json").read_text())
    if dependencies(args) != seal["inputs"] or digest(args.out/"choices.json") != seal["choices"]:
        raise ValueError("inputs or choices changed")
    records = json.loads((args.out/"choices.json").read_text())
    obs = args.out/"observations"
    obs.mkdir(exist_ok=True)
    torch.set_num_threads(4)
    probe = Probe(args.assets)
    for ep in jsonlines(args.work/"fresh.jsonl"):
        dest = obs/(ep["request"]+".npz")
        if dest.exists():
            with np.load(dest) as f:
                assert str(f["seal"]) == digest(args.out/"seal.json")
            continue
        with np.load(args.work/"paired"/(ep["request"]+".prepare.npz")) as shard:
            donors = torch.from_numpy(shard["donor"])
        observed = {}
        for r in records:
            if r["request"] != ep["request"]:
                continue
            prm, _, _ = intervene(ep, r["owner"], r["side"], r["k"])
            key = token_id(prm)
            assert key == r["token_id"]
            if key not in observed:
                fresh, attn = probe.signature(prm, ep["length"])
                values = np.stack([measure(fresh, donor, attn) for donor in donors])
                assert values.shape == (2, ep["length"], 3) and np.isfinite(values).all()
                observed[key] = values
        assert len(observed) == 15
        tmp = dest.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, seal=digest(args.out/"seal.json"), **observed)
        tmp.replace(dest)
        print(ep["family"], len(observed), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("freeze", "reveal"))
    p.add_argument("--work", type=Path, default=Path("../kv-history-work"))
    p.add_argument("--assets", type=Path, default=Path("../kv-e1-inputs"))
    p.add_argument("--out", type=Path, default=Path("results/kv/context_overlap"))
    args = p.parse_args()
    {"freeze": freeze, "reveal": reveal}[args.stage](args)
