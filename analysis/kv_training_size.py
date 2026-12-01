"""Measure additional training labels, fit six routers and evaluate a locked holdout."""
import argparse
import json
from pathlib import Path

import numpy as np

from analysis import kv_exact_runs as exact
from analysis.kv_context_overlap import token_id, write
from analysis.kv_history_sweep import digest, jsonlines, matrix
from analysis.kv_training_size_inputs import ASSETS, OUT, PREVIOUS, SIZES, WORK


def inputs(work, out):
    split = json.loads((out/"split.json").read_text())
    if digest(out/"protocol.md") != split["protocol"]:
        raise ValueError("protocol differs from split")
    for name, expected in split["hashes"].items():
        if digest(work/(name+".jsonl")) != expected:
            raise ValueError("episode input changed: "+name)
    return split


def additional(args):
    import torch
    from analysis.kv_e1_probe import Probe
    split = inputs(args.work, args.out)
    manifest = json.loads((args.work/"paired/probe_manifest.json").read_text())
    assert manifest["episodes"] == split["hashes"]["prepare"]
    old_manifest = json.loads((PREVIOUS/"seal.json").read_text())["prepare_manifest"]
    assert all(manifest[k] == old_manifest[k] for k in ("config","probe","shard","torch","threads"))
    directory = args.out/"additional_observations"
    directory.mkdir(exist_ok=True)
    torch.set_num_threads(4)
    probe = Probe(args.assets)
    for ep in jsonlines(args.work/"additional.jsonl"):
        assert ep["family"] in split["train"][16:] and ep["family"] not in split["holdout"]
        prep = args.work/"paired"/(ep["request"]+".prepare.npz")
        path = directory/(ep["request"]+".npz")
        if path.exists():
            with np.load(path) as saved:
                assert str(saved["split"])==digest(args.out/"split.json") and str(saved["prepare"])==digest(prep)
            continue
        with np.load(prep) as data:
            assert set(data.files)=={"prior","donor"}
            donors = torch.from_numpy(data["donor"])
        scores = exact.measure_prompts(probe, ep, donors)
        assert len(scores)==8
        tmp = path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, split=digest(args.out/"split.json"), prepare=digest(prep), **scores)
        tmp.replace(path)
        print("Additional training targets:",ep["family"],flush=True)


def family_designs(args, scale, tau):
    split = inputs(args.work, args.out)
    eps = jsonlines(args.work/"train.jsonl")
    assert [e["family"] for e in eps]==split["train"] and len(eps)==32
    old_seal = json.loads((PREVIOUS/"seal.json").read_text())
    assert digest(PREVIOUS/"prior_l1.npz")==old_seal["historical_l1"]
    with np.load(PREVIOUS/"prior_l1.npz") as archived:
        previous_l1 = dict(archived)
    for idx, ep in enumerate(eps):
        req = ep["request"]
        if idx < 16:
            path = PREVIOUS/"observations"/(req+".npz")
            with np.load(path) as data:
                assert str(data["seal"]) == digest(PREVIOUS/"seal.json")
            l1 = previous_l1[req]
        else:
            path = args.out/"additional_observations"/(req+".npz")
            prep = args.work/"paired"/(req+".prepare.npz")
            with np.load(path) as data:
                assert str(data["prepare"]) == digest(prep) and str(data["split"]) == digest(args.out/"split.json")
            with np.load(prep) as data:
                l1 = data["prior"][:,:,2]
        x, labels = [], []
        with np.load(path) as data:
            for _,_,_,prompt in exact.settings(ep,(ep["owner"],)):
                y = data[token_id(prompt)] <= tau
                for worker in (0,1):
                    f = exact.features(ep,prompt,worker,l1[worker],scale)
                    x.append(matrix(f,exact.ARMS["exact_l1"]))
                    labels.append(y[worker])
        yield np.concatenate(x), np.concatenate(labels), digest(path)


def fit(args):
    if (args.out/"seal.json").exists():
        raise ValueError("frozen experiment")
    split = inputs(args.work,args.out)
    old = json.loads((PREVIOUS/"fits.json").read_text())
    families = list(family_designs(args, old["scale"],old["tau"]))
    models = {}
    assert exact.ARMS["exact_l1"] == (*exact.ARMS["exact"],"l1")
    for n in SIZES:
        x = np.concatenate([f[0] for f in families[:n]])
        labels = np.concatenate([f[1] for f in families[:n]])
        weights = np.concatenate([np.full(len(f[1]),16/(n*len(f[1]))) for f in families[:n]])
        assert np.isclose(weights.sum(),16)
        for arm in ("exact","exact_l1"):
            cols = exact.ARMS[arm]
            models[f"{arm}_{n}"] = exact.fit_model(x[:,:len(cols)],labels,weights,cols)
    write(args.out/"fits.json",dict(models=models,tau=old["tau"],scale=old["scale"],families=split["train"],
                                    split=digest(args.out/"split.json"), train_hashes=[f[2] for f in families]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("additional","fit","freeze","audit","reveal"))
    p.add_argument("--work",type=Path,default=WORK)
    p.add_argument("--out",type=Path,default=OUT)
    p.add_argument("--assets",type=Path,default=ASSETS)
    args=p.parse_args()
    inputs(args.work,args.out)
    if args.stage=="freeze":
        assert json.loads((args.out/"fits.json").read_text())["split"] == digest(args.out/"split.json")
    {"additional":additional,"fit":fit,"freeze":exact.freeze,"audit":exact.audit,"reveal":exact.reveal}[args.stage](args)
