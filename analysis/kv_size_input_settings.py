"""Freeze placements and measure repeated-question and extended-prompt target alternatives."""
import argparse
import json
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer
from analysis.kv_context_overlap import token_id, write
from analysis.kv_exact_run_inputs import TRAIN_SHA
from analysis.kv_exact_runs import frozen_choices, settings
from analysis.kv_history_requests import variants
from analysis.kv_history_sweep import digest, jsonlines
from analysis.kv_training_size_inputs import ASSETS, WORK, OUT as ORIGINAL

OUT = Path("results/kv/size_input_settings")
CORPUS = Path("../kv-shape-work/train-v1.1.json")


def extension(article, ep, tokenizer):
    extra = []
    target = ep["target"]
    passage = target["tokens"][target["start"]:target["start"]+ep["length"]]
    for paragraph in article["paragraphs"]:
        ids = tokenizer.encode(paragraph["context"],add_special_tokens=False).ids
        if ids != passage:
            extra.extend(ids)
        if len(extra)>=128:
            return extra[:128]
    raise ValueError("too little eligible article text")


def prompts(ep, extra):
    crossed = dict(variants(ep,ep["owner"],extra))
    repeated = crossed["novel_repeat"]
    question = repeated["tokens"][repeated["question"][0]:]
    for _,k,side,target in settings(ep,(ep["owner"],)):
        yield "standard",k,side,"new",target
        before = target["tokens"][:target["question"][0]]
        repeat = dict(target,tokens=before+question,question=list(range(len(before),len(before)+len(question))))
        assert all(repeat["tokens"] != p["tokens"] for p in ep["primes"])
        yield "standard",k,side,"repeat",repeat
    for question_kind in ("new","repeat"):
        yield "extended",0,"extended",question_kind,crossed["extended_"+question_kind]


def episodes():
    assert digest(CORPUS)==TRAIN_SHA
    source = json.loads(CORPUS.read_text())["data"]
    articles = {a["title"]:a for a in source}
    tokenizer = Tokenizer.from_file(str(ASSETS/"tokenizer.json"))
    for ep in jsonlines(WORK/"episodes.jsonl"):
        yield ep, extension(articles[ep["family"]],ep,tokenizer)


def deps():
    files = {"protocol": OUT/"protocol.md","episodes":WORK/"episodes.jsonl",
             "fits":ORIGINAL/"fits.json","priors":ORIGINAL/"prior_l1.npz","old_seal":ORIGINAL/"seal.json",
             "old_choices":ORIGINAL/"choices.json","corpus":CORPUS,"tokenizer":ASSETS/"tokenizer.json"}
    return {k:digest(p) for k,p in files.items()}


def freeze():
    if (OUT/"seal.json").exists() or (OUT/"observations").exists():
        raise ValueError("choices already frozen")
    inputs = deps()
    old_seal = json.loads((ORIGINAL/"seal.json").read_text())
    assert [inputs[k] for k in ("episodes","fits","priors","old_choices")] == [
        old_seal[k] for k in ("episodes","fits","historical_l1","choices")]
    fitted = json.loads((ORIGINAL/"fits.json").read_text())
    old_rows = json.loads((ORIGINAL/"choices.json").read_text())
    old = {(r["request"],r["k"],r["side"]): r for r in old_rows}
    rows = []
    with np.load(ORIGINAL/"prior_l1.npz") as priors:
        for ep,extra in episodes():
            for kind,k,side,q,p in prompts(ep,extra):
                chosen = frozen_choices(ep,p,priors[ep["request"]],fitted)
                archived = kind=="standard" and q=="new"
                if archived:
                    r = old[ep["request"],k,side]
                    assert chosen==r["chosen"] and token_id(p)==r["token_id"]
                rows.append(dict(family=ep["family"],request=ep["request"],kind=kind,k=k,
                                 side=side,question=q,archived=archived,token_id=token_id(p),
                                 tokens=len(p["tokens"]),chosen=chosen))
    assert len(rows)==352 and len({r["token_id"] for r in rows if not r["archived"]})==160
    write(OUT/"choices.json",rows)
    write(OUT/"seal.json",dict(inputs=inputs,choices=digest(OUT/"choices.json")))


def reveal():
    import torch
    from analysis.kv_e1_probe import Probe, measure
    seal = json.loads((OUT/"seal.json").read_text())
    assert deps()==seal["inputs"] and digest(OUT/"choices.json")==seal["choices"]
    old_seal = json.loads((ORIGINAL/"seal.json").read_text())
    rows = json.loads((OUT/"choices.json").read_text())
    archive = OUT/"observations"
    archive.mkdir(exist_ok=True)
    torch.set_num_threads(4)
    probe = Probe(ASSETS)
    for ep,extra in episodes():
        req = ep["request"]
        path = archive/(req+".npz")
        keys = {r["token_id"] for r in rows if r["request"]==req and not r["archived"]}
        if path.exists():
            with np.load(path) as scores:
                assert str(scores["seal"])==digest(OUT/"seal.json") and set(scores.files)==keys|{"seal"}
            continue
        prep = WORK/"paired"/(req+".prepare.npz")
        assert digest(prep)==old_seal["prepares"][req]
        with np.load(prep) as data:
            donors = torch.from_numpy(data["donor"])
        measured = {}
        for kind,_,_,q,p in prompts(ep,extra):
            if kind=="standard" and q=="new":
                continue
            key = token_id(p)
            assert key in keys
            if key not in measured:
                fresh,attn = probe.signature(p,ep["length"])
                result=np.stack([measure(fresh,d,attn)[:,0] for d in donors])
                assert result.shape==(2,ep["length"]) and np.isfinite(result).all()
                measured[key]=result
        assert set(measured)==keys and len(keys)==10
        tmp=path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp,seal=digest(OUT/"seal.json"),**measured)
        tmp.replace(path)
        print(ep["family"],len(measured),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("freeze","reveal"))
    {"freeze":freeze,"reveal":reveal}[parser.parse_args().stage]()
