"""Measure a question/context-owner crossover, fit matched curricula and lock placements."""
import argparse
import json

import numpy as np
from analysis.kv_context_overlap import token_id, write
from analysis.kv_exact_runs import ARMS, features, fit_model, frozen_choices
from analysis.kv_history_sweep import digest, jsonlines, matrix
from analysis.kv_question_owner_inputs import ASSETS, OUT, WORK, prompts
from analysis.kv_size_input_settings import OUT as PRIOR
from analysis.kv_training_size_inputs import OUT as SIZE, WORK as OLD_WORK

CURRICULA={"new_only":{"new":1., "same":0., "opposite":0.},
           "mixed":{"new":.5, "same":.25, "opposite":.25}}


def episodes(stage):
    split=json.loads((OUT/"split.json").read_text())
    assert split["protocol"]==digest(OUT/"protocol.md")
    key="train" if stage=="train" else "episodes"
    path=WORK/(key+".jsonl")
    assert split["hashes"][key]==digest(path)
    eps=jsonlines(path)
    assert len(eps)==16 and [e["family"] for e in eps]==split["train" if stage=="train" else "holdout"]
    return eps


def prior_costs(ep):
    """Load only the two earlier targets matching this training article's context owner."""
    archives={}
    req=ep["request"]
    for relation,folder in (("new",SIZE),("opposite",PRIOR)):
        keys=[token_id(p) for owner,r,p in prompts(ep) if owner==ep["owner"] and r==relation]
        (key,)=keys
        with np.load(folder/"observations"/(req+".npz")) as data:
            assert str(data["seal"])==digest(folder/"seal.json")
            archives[key]=data[key]
    return archives


def score(stage):
    import torch
    from analysis.kv_e1_probe import Probe,measure
    train=stage=="train"
    anchor=OUT/("split.json" if train else "seal.json")
    binding=digest(anchor)
    seal=json.loads(anchor.read_text())
    if not train:
        verify_seal(seal)
        locked=json.loads((OUT/"choices.json").read_text())
    folder=OUT/("training_scores" if train else "observations")
    folder.mkdir(exist_ok=True)
    torch.set_num_threads(4)
    probe=Probe(ASSETS)
    old_seal=json.loads((SIZE/"seal.json").read_text())
    for ep in episodes(stage):
        req=ep["request"]
        prep=(OLD_WORK if train else WORK)/"paired"/(req+".prepare.npz")
        prep_hash=digest(prep)
        assert prep_hash==(old_seal if train else seal)["prepares"][req]
        entries=list(prompts(ep))
        keys={token_id(p) for _,_,p in entries}
        if not train:
            assert keys=={r["token_id"] for r in locked if r["request"]==req}
        path=folder/(req+".npz")
        if path.exists():
            with np.load(path) as data:
                assert set(data.files)==keys|{"binding"} and str(data["binding"])==binding
            continue
        with np.load(prep) as data:
            assert set(data.files)=={"donor","prior"}
            donors=torch.from_numpy(data["donor"])
        measured=prior_costs(ep) if train else {}
        for _,_,p in entries:
            key=token_id(p)
            if key in measured:
                continue
            fresh,attn=probe.signature(p,ep["length"])
            scores=np.stack([measure(fresh,d,attn)[:,0] for d in donors])
            assert scores.shape==(2,ep["length"]) and np.isfinite(scores).all()
            measured[key]=scores
        tmp=path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp,binding=binding,**measured)
        tmp.replace(path)
        print(stage,ep["family"],len(measured),flush=True)


def fit():
    assert not (OUT/"seal.json").exists()
    old=json.loads((SIZE/"fits.json").read_text())
    scale,tau=old["scale"],old["tau"]
    design=[]
    source={}
    priors=SIZE/"prior_l1.npz"
    assert digest(priors)==json.loads((SIZE/"seal.json").read_text())["historical_l1"]
    with np.load(priors) as histories:
        for ep in episodes("train"):
            req=ep["request"]
            path=OUT/"training_scores"/(req+".npz")
            source[req]=digest(path)
            with np.load(path) as data:
                assert str(data["binding"])==digest(OUT/"split.json")
                rows=[]
                for owner,rel,p in prompts(ep):
                    scores=data[token_id(p)]
                    for w in (0,1):
                        feature=features(ep,p,w,histories[req][w],scale)
                        rows.append((rel,matrix(feature,ARMS["exact_l1"]),scores[w]<=tau))
                design.append(rows)
    models={}
    for n in (8,16):
        for curriculum,proportions in CURRICULA.items():
            xs,ys,ws=[],[],[]
            for family in design[:n]:
                for rel,x,y in family:
                    if proportions[rel]:
                        xs.append(x)
                        ys.append(y)
                        ws.append(np.full(len(y),16*proportions[rel]/(n*4*len(y))))
            x,y,w=np.concatenate(xs),np.concatenate(ys),np.concatenate(ws)
            assert np.isclose(w.sum(),16)
            for arm in ("exact","exact_l1"):
                cols=ARMS[arm]
                assert cols==ARMS["exact_l1"][:len(cols)]
                models[f"{curriculum}_{arm}_{n}"]=fit_model(x[:,:len(cols)],y,w,cols)
    write(OUT/"fits.json",dict(models=models,tau=tau,scale=scale,split=digest(OUT/"split.json"),train_scores=source))


def verify_seal(seal):
    for key,file in (("choices","choices.json"),("fits","fits.json"),("split","split.json"),("l1","prior_l1.npz")):
        assert digest(OUT/file)==seal[key]
    assert seal["protocol"]==digest(OUT/"protocol.md")


def freeze(audit=False):
    if audit:
        verify_seal(json.loads((OUT/"seal.json").read_text()))
    else:
        assert not (OUT/"seal.json").exists() and not (OUT/"observations").exists()
    model=json.loads((OUT/"fits.json").read_text())
    assert model["split"]==digest(OUT/"split.json")
    manifest=json.loads((WORK/"paired/probe_manifest.json").read_text())
    assert manifest["episodes"]==digest(WORK/"episodes.jsonl")
    ref=json.loads((SIZE/"seal.json").read_text())["prepare_manifest"]
    assert all(manifest[k]==ref[k] for k in ("config","probe","shard","torch","threads"))
    rows,history,preps=[],{},{}
    for ep in episodes("holdout"):
        req=ep["request"]
        if audit:
            with np.load(OUT/"prior_l1.npz") as data:
                l1=data[req]
        else:
            prep=WORK/"paired"/(req+".prepare.npz")
            preps[req]=digest(prep)
            with np.load(prep) as data:
                assert set(data.files)=={"prior","donor"}
                l1=data["prior"][:,:,2]
            history[req]=l1
        for owner,relation,p in prompts(ep):
            rows.append(dict(request=req,family=ep["family"],owner=owner,relation=relation,
                             tokens=len(p["tokens"]),token_id=token_id(p),chosen=frozen_choices(ep,p,l1,model)))
    assert len({r["token_id"] for r in rows})==len(rows)==96
    if audit:
        assert rows==json.loads((OUT/"choices.json").read_text())
        print("Replayed all 768 choices from pre-dispatch inputs.",flush=True)
    else:
        write(OUT/"choices.json",rows)
        np.savez_compressed(OUT/"prior_l1.npz",**history)
        write(OUT/"seal.json",dict(choices=digest(OUT/"choices.json"),fits=digest(OUT/"fits.json"),
              split=digest(OUT/"split.json"),protocol=digest(OUT/"protocol.md"),
              l1=digest(OUT/"prior_l1.npz"),prepares=preps))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("train","fit","freeze","audit","holdout"))
    stage=p.parse_args().stage
    if stage in ("train","holdout"):
        score(stage)
    elif stage=="fit":
        fit()
    else:
        freeze(audit=stage=="audit")
