"""Fit, lock and evaluate the exact-context metadata and prior-L1 router comparison."""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from analysis.kv_context_overlap import DOSES, HISTORY, intervene, token_id, write
from analysis.kv_history_sweep import PUBLIC, digest, jsonlines, matrix, probs, public_features

OLD = Path("results/kv/context_overlap")
ARMS = {"metadata": PUBLIC, "metadata_l1": PUBLIC+("l1",),
        "exact": PUBLIC+("head", "tail"), "exact_l1": PUBLIC+("head", "tail", "l1")}


def matching_runs(left, right):
    if len(left) != 40 or len(right) != 40:
        raise ValueError("this protocol requires two 40-token contexts")
    equal = [x == y for x, y in zip(left, right, strict=True)]
    return (next((i for i, ok in enumerate(equal) if not ok), 40),
            next((i for i, ok in enumerate(reversed(equal)) if not ok), 40))


def features(ep, prompt, worker, prior_l1, scale):
    n = ep["length"]
    prior_prompt = ep["primes"][worker]
    start = prompt["start"]
    if prior_prompt["start"] != 41 or start < 41 or prompt["tokens"][start-1] != prior_prompt["tokens"][40]:
        raise ValueError("expected 40 content tokens followed by the same delimiter")
    head, tail = matching_runs(prompt["tokens"][start-41:start-1], prior_prompt["tokens"][:40])
    values = public_features(ep, prompt, worker, n)
    values.update(head=head/40, tail=tail/40)
    if prior_l1 is not None:
        values["l1"] = np.log1p(prior_l1.astype(float)/scale)
    return {k: np.broadcast_to(v,(n,)) for k,v in values.items()}


def settings(ep, owners):
    for owner in owners:
        for k in DOSES:
            for side in ("near", "far"):
                target, _, _ = intervene(ep, owner, side, k)
                yield owner, k, side, target


def fit_model(x, labels, w, columns):
    scaler = StandardScaler().fit(x, sample_weight=w)
    solver = LogisticRegression(C=1, max_iter=1000, tol=1e-8).fit(scaler.transform(x), labels, sample_weight=w)
    coef = solver.coef_[0]/scaler.scale_
    return dict(columns=columns, weights=coef.tolist(), offset=float(solver.intercept_[0]-coef@scaler.mean_))


def fit(args):
    if (args.out/"seal.json").exists():
        raise ValueError("use a new output directory to fit after freezing")
    old = json.loads((HISTORY/"fits.json").read_text())
    scale, tau = old["scales"]["l1"], old["tau"]
    episodes = jsonlines(args.training)
    if digest(args.training) != json.loads((OLD/"seal.json").read_text())["inputs"]["fresh.jsonl"]:
        raise ValueError("unexpected training prompt inputs")
    design, outcomes, weights = [], [], []
    with np.load(HISTORY/"fresh_priors.npz") as priors:
        for ep in episodes:
            with np.load(OLD/"observations"/(ep["request"]+".npz")) as obs:
                assert str(obs["seal"]) == digest(OLD/"seal.json")
                for _, _, _, prompt in settings(ep, (0, 1)):
                    actual = obs[token_id(prompt)][:,:,0] <= tau
                    for worker in (0, 1):
                        f = features(ep, prompt, worker, priors[ep["request"]][worker,:,2], scale)
                        design.append(f)
                        outcomes.append(actual[worker])
                        weights.append(np.full(ep["length"], 1/(20*ep["length"])))
    labels, w = np.concatenate(outcomes), np.concatenate(weights)
    models = {}
    for name, columns in ARMS.items():
        x = np.concatenate([matrix(f, columns) for f in design])
        models[name] = fit_model(x, labels, w, columns)
    write(args.out/"fits.json", dict(models=models, tau=tau, scale=scale, families=[e["family"] for e in episodes],
                                    training_sha256=digest(args.training), training_observation_hashes={
                                        p.name:digest(p) for p in sorted((OLD/"observations").glob("*.npz"))}))


def frozen_choices(ep, prompt, prior_l1, fitted):
    choices = {}
    for name, model in fitted["models"].items():
        sums = []
        for worker in (0,1):
            hist = prior_l1[worker] if "l1" in model["columns"] else None
            view = features(ep, prompt, worker, hist, fitted["scale"])
            sums.append(probs(view,model).sum())
        choices[name] = int(sums[1] > sums[0])
    return choices


def freeze(args):
    if (args.out/"observations").exists() or (args.out/"seal.json").exists():
        raise ValueError("freeze requires a new output directory")
    fitted = json.loads((args.out/"fits.json").read_text())
    eps = jsonlines(args.work/"episodes.jsonl")
    assert len(eps)==16 and not set(fitted["families"]) & {e["family"] for e in eps}
    rows = []
    priors, historical_l1 = {}, {}
    for ep in eps:
        prep = args.work/"paired"/(ep["request"]+".prepare.npz")
        with np.load(prep) as data:
            if set(data.files) != {"prior","donor"}:
                raise ValueError("unexpected target data in preparation shard")
            prior_l1 = data["prior"][:,:,2]
        historical_l1[ep["request"]] = prior_l1
        priors[ep["request"]] = digest(prep)
        for owner,k,side,prompt in settings(ep,(ep["owner"],)):
            head_tail = [matching_runs(prompt["tokens"][:40], p["tokens"][:40]) for p in ep["primes"]]
            rows.append(dict(family=ep["family"], request=ep["request"], owner=owner, k=k, side=side,
                             tokens=len(prompt["tokens"]), token_id=token_id(prompt), runs=head_tail,
                             chosen=frozen_choices(ep, prompt, prior_l1, fitted)))
    np.savez_compressed(args.out/"prior_l1.npz", **historical_l1)
    write(args.out/"choices.json", rows)
    write(args.out/"seal.json", dict(choices=digest(args.out/"choices.json"), fits=digest(args.out/"fits.json"),
                                     protocol=digest(args.out/"protocol.md"), episodes=digest(args.work/"episodes.jsonl"),
                                     historical_l1=digest(args.out/"prior_l1.npz"),
                                     prepares=priors, prepare_manifest=json.loads((args.work/"paired/probe_manifest.json").read_text())))


def audit(args):
    """Replay all decisions using prompts and archived pre-dispatch L1 alone."""
    seal = json.loads((args.out/"seal.json").read_text())
    files = {"choices":"choices.json", "fits":"fits.json", "protocol":"protocol.md", "historical_l1":"prior_l1.npz"}
    if any(digest(args.out/file) != seal[field] for field,file in files.items()):
        raise ValueError("archived pre-dispatch artifacts differ from the seal")
    if digest(args.work/"episodes.jsonl") != seal["episodes"]:
        raise ValueError("test prompts differ from the seal")
    rows = json.loads((args.out/"choices.json").read_text())
    records = {(r["request"],r["k"],r["side"]):r for r in rows}
    assert len(rows)==len(records)==160
    fitted = json.loads((args.out/"fits.json").read_text())
    with np.load(args.out/"prior_l1.npz") as priors:
        for ep in jsonlines(args.work/"episodes.jsonl"):
            for _,k,side,target in settings(ep,(ep["owner"],)):
                r = records[ep["request"], k, side]
                assert token_id(target)==r["token_id"]
                assert frozen_choices(ep,target,priors[ep["request"]],fitted)==r["chosen"]
    print(f"Reproduced {len(rows)} locked decisions for each of {len(fitted['models'])} routers using only pre-dispatch data.",flush=True)


def measure_prompts(probe, ep, donors):
    from analysis.kv_e1_probe import measure
    scores = {}
    for _, _, _, prompt in settings(ep, (ep["owner"],)):
        key = token_id(prompt)
        if key not in scores:
            fresh, attn = probe.signature(prompt, ep["length"])
            scores[key] = np.stack([measure(fresh, d, attn)[:,0] for d in donors])
            assert scores[key].shape == (2, ep["length"]) and np.isfinite(scores[key]).all()
    return scores


def reveal(args):
    import torch
    from analysis.kv_e1_probe import Probe
    seal = json.loads((args.out/"seal.json").read_text())
    for key,path in (("choices",args.out/"choices.json"), ("fits",args.out/"fits.json"),
                     ("protocol",args.out/"protocol.md"), ("episodes",args.work/"episodes.jsonl")):
        if digest(path) != seal[key]:
            raise ValueError("input changed: "+key)
    records = json.loads((args.out/"choices.json").read_text())
    obs = args.out/"observations"
    obs.mkdir(exist_ok=True)
    torch.set_num_threads(4)
    probe = Probe(args.assets)
    for ep in jsonlines(args.work/"episodes.jsonl"):
        request = ep["request"]
        path = obs/(request+".npz")
        if path.exists():
            with np.load(path) as saved:
                assert str(saved["seal"]) == digest(args.out/"seal.json")
            continue
        prep = args.work/"paired"/(request+".prepare.npz")
        if digest(prep) != seal["prepares"][request]:
            raise ValueError("donor/prior shard changed")
        with np.load(prep) as data:
            donors = torch.from_numpy(data["donor"])
        scores = measure_prompts(probe, ep, donors)
        assert len(scores)==8 and set(scores)=={r["token_id"] for r in records if r["request"]==request}
        tmp = path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, seal=digest(args.out/"seal.json"), **scores)
        tmp.replace(path)
        print(ep["family"], len(scores), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit","freeze","audit","reveal"))
    parser.add_argument("--work", type=Path, default=Path("../kv-shape-work"))
    parser.add_argument("--training", type=Path, default=Path("../kv-history-work/fresh.jsonl"))
    parser.add_argument("--assets", type=Path, default=Path("../kv-e1-inputs"))
    parser.add_argument("--out", type=Path, default=Path("results/kv/exact_runs"))
    args = parser.parse_args()
    {"fit": fit, "freeze": freeze, "audit": audit, "reveal": reveal}[args.stage](args)
