"""Test whether the historical verifier signal is more useful for similar questions."""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import json
import math
from pathlib import Path
import re

import numpy as np
from tokenizers import Tokenizer

from analysis.kv_chronological_history import TOKENIZER
from analysis.kv_context_overlap import write
from analysis.kv_history_report import paired
from analysis.kv_nano5_history_gate import SPLITS, context_features, digest, inputs, ridge, staged_rows
from analysis.kv_verifier_margin import OUT as MARGIN

OUT = Path("results/kv/question_transfer")
REPO = Path("../kv-hengliao-evidence")
META = list(range(6))
COLS = {"M":META, "H":META+[6], "Q":META+[7], "QH":META+[6,7], "QHx":META+[6,7,8],
        "L":META+[9], "QL":META+[7,9], "QLx":META+[7,9,10]}
CONTRASTS = [("QH","QHx"),("H","QHx"),("Q","QH"),("M","Q"),("H","QH"),
             ("M","H"),("Q","QHx"),("QL","QLx"),("L","QLx")]


def words_from_text(text, capped=False):
    header, separator, question = text.strip().partition(":")
    if not separator or header != "Question":
        if not capped:
            raise ValueError("Untruncated question span is missing its role header")
        question = text
    return frozenset(re.findall(r"[^\W_]+",question.casefold()))


def question_tokens(view):
    idx = view["question"]
    if not idx or list(range(idx[0],idx[-1]+1)) != idx:
        raise ValueError("Expected a contiguous question span")
    return tuple(view["tokens"][i] for i in idx)


def vocabulary(training_questions):
    df = Counter(w for words in training_questions.values() for w in words)
    n = len(training_questions)
    return {w:1+math.log((n+1)/(count+1)) for w,count in df.items()}, 1+math.log(n+1)


def similarity(a,b,idf,unseen):
    weighted = lambda words:math.fsum(idf.get(t,unseen) for t in sorted(words))
    union = a|b
    return weighted(a&b)/weighted(union) if union else 0.


def donor_features(target,origin,prior,failed,similar,raw,centers):
    return np.array([*context_features(target,origin),*context_features(target,prior),
                     failed,similar,similar*(failed-centers[0]),raw,similar*(raw-centers[1])])


def freeze():
    files,episodes = inputs(REPO,"N42")
    parent = MARGIN/"N42-lock.json"
    base = json.loads(parent.read_text())
    tau, scale = base["tau"], base["scales"]["l1"]
    original = {r["request"]:r for r in base["choices"]}
    assert digest(TOKENIZER) == "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"
    tok = Tokenizer.from_file(str(TOKENIZER))
    @lru_cache(maxsize=None)
    def words(tokens):
        return words_from_text(tok.decode(list(tokens),skip_special_tokens=False), capped=len(tokens)==32)

    train = [e for e in episodes if e["split"]=="train"]
    documents = {}
    for e in train:
        for key,v in zip(e["question_ids"],[*e["primes"],e["target"]],strict=True):
            q = words(question_tokens(v))
            assert key not in documents or documents[key]==q
            documents[key] = q
    idf, unseen = vocabulary(documents)
    prior = staged_rows(files[1],episodes,"prime",SPLITS,prime_field="s")
    raw = staged_rows(files[1],episodes,"prime",SPLITS,prime_field="mean_abs_drift")
    frac = {k:float((v>tau).mean()) for k,v in prior.items()}
    l1 = {k:float(np.log1p(v/scale).mean()) for k,v in raw.items()}
    centers = [float(np.mean([table[e["request"],w] for e in train for w in (0,1)])) for table in (frac,l1)]
    def features(e):
        target = e["target"]
        q = words(question_tokens(target))
        arr = []
        for w,p in enumerate(e["primes"]):
            key = e["request"],w
            sim = similarity(q,words(question_tokens(p)),idf,unseen)
            arr.append(donor_features(target,e["donors"][w],p,frac[key],sim,l1[key],centers))
        return np.stack(arr)
    pairs = {e["request"]:features(e) for e in episodes}
    sim_cut = np.quantile([pairs[e["request"]][w,7] for e in train for w in (0,1)], [1/3,2/3])
    x = np.stack([np.subtract(*pairs[e["request"]]) for e in train])
    target = staged_rows(files[1],episodes,"paired_target",("train",))
    y = np.array([np.subtract(*[(target[e["request"],w]>tau).sum() for w in (0,1)]) for e in train])
    families = Counter(e["family"] for e in train)
    weights = np.array([len(train)/(len(families)*families[e["family"]]) for e in train])
    fits = {a:ridge(x[:,cols],y,weights) for a,cols in COLS.items()}
    for arm,prev in (("M","metadata"),("H","failed"),("L","l1")):
        np.testing.assert_allclose(fits[arm],base["fits"][prev],atol=1e-9,rtol=1e-10)
    choices = []
    for e in episodes:
        if e["split"]=="train":
            continue
        p = pairs[e["request"]]
        dx = p[0]-p[1]
        gaps = {a:float(dx[cols]@fits[a]) for a,cols in COLS.items()}
        close = abs(gaps["M"])<=base["cut"]
        arms = {a:int((g if close else gaps["M"])>0) for a,g in gaps.items()}
        old = original[e["request"]]
        assert close==old["close"] and all(arms[a]==old["gated"][b]
                                         for a,b in (("M","metadata"),("H","failed"),("L","l1")))
        choices.append(dict(request=e["request"],family=e["family"],split=e["split"],close=close,arms=arms,
                            similarity=p[:,7].tolist(),prior_fraction=p[:,6].tolist()))
    return dict(archive={p.name:digest(p) for p in files}, parent=digest(parent), protocol=digest(OUT/"protocol.md"),
                tau=tau,cut=base["cut"],train_families=len(families),train_requests=len(train),
                train_question_ids=len(documents),vocabulary_size=len(idf),similarity_terciles=sim_cut.tolist(),
                training_centers=centers,fits={a:v.tolist() for a,v in fits.items()},choices=choices)


def contrast(rows,base,candidate,cost):
    grouped=defaultdict(list)
    diffs=[]
    for r in rows:
        a,b = r["arms"][base], r["arms"][candidate]
        delta = r[cost][a]-r[cost][b]
        grouped[r["family"]].append(delta)
        if a!=b:
            diffs.append(delta)
    values = [float(np.mean(vals)) for vals in grouped.values()]
    omit = [(sum(values)-v)/(len(values)-1) for v in values] if len(values)>1 else []
    return dict(**paired(values),changes=len(diffs),wins=sum(d>0 for d in diffs),
                ties=sum(d==0 for d in diffs),losses=sum(d<0 for d in diffs),
                omit_one_range=[min(omit),max(omit)] if omit else None)


def reliability(rows,cut):
    grouped = [defaultdict(list) for _ in range(3)]
    for r in rows:
        for sim,prior,current in zip(r["similarity"],r["prior_fraction"],r["target_fraction"],strict=True):
            bucket=int(np.searchsorted(cut,sim,side="right"))
            grouped[bucket][r["family"]].append(abs(prior-current))
    bins=[dict(pairs=sum(map(len,g.values())),articles=len(g),mae=float(np.mean([np.mean(v) for v in g.values()]))) for g in grouped]
    shared=sorted(set(grouped[0]) & set(grouped[2]))
    return dict(bins=bins,shared_articles=len(shared),low_minus_high_mae=paired([
                float(np.mean(grouped[0][f])-np.mean(grouped[2][f])) for f in shared]))


def evaluate():
    lock=json.loads((OUT/"lock.json").read_text())
    paths,eps=inputs(REPO,"N42")
    assert digest(OUT/"protocol.md")==lock["protocol"] and {p.name:digest(p) for p in paths}==lock["archive"]
    target=staged_rows(paths[1],eps,"paired_target",("validation","test"))
    rows=[]
    for r in lock["choices"]:
        s=[target[r["request"],w] for w in (0,1)]
        rows.append(dict(r,costs=[int((v>lock["tau"]).sum()) for v in s],target_fraction=[float((v>lock["tau"]).mean()) for v in s]))
    result={}
    for split in ("validation","test"):
        selected=[r for r in rows if r["split"]==split]
        result[split]=dict(n=len(selected),families=len({r["family"] for r in selected}),close=sum(r["close"] for r in selected),
                           contrasts={b+"-vs-"+a:contrast(selected,a,b,"costs") for a,b in CONTRASTS},
                           reliability=reliability(selected,lock["similarity_terciles"]),
                           mean_rows={arm:float(np.mean([r["costs"][r["arms"][arm]] for r in selected])) for arm in COLS})
    by_id={r["request"]:r for r in rows if r["split"]=="test"}
    path=Path("results/kv/paired_executor/test-articles/summary.json")
    timed=[]
    for t in json.loads(path.read_text())["rows"][1:]:
        r=by_id[t["request"]]
        assert t["passed"] and r["family"]==t["family"] and (r["arms"]["M"],r["arms"]["H"])==(t["metadata"],t["history"])
        timed.append(dict(r,ms=[t["timing"]["service_"+w+"_ms"] for w in "AB"]))
    assert len(timed)==len({r["family"] for r in timed})==24
    result["timed_test"]=dict(n=len(timed),sha256=digest(path),contrasts={b+"-vs-"+a:contrast(timed,a,b,"ms") for a,b in CONTRASTS})
    return dict(lock=digest(OUT/"lock.json"),results=result)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("freeze","audit","evaluate"))
    stage=p.parse_args().stage
    if stage=="freeze":
        assert not (OUT/"lock.json").exists()
        lock=freeze()
        write(OUT/"lock.json",lock)
        print("Frozen",len(lock["choices"]),"placements for each arm")
    elif stage=="audit":
        assert freeze()==json.loads((OUT/"lock.json").read_text())
        print("Reproduced all fitted coefficients, input hashes and decisions")
    else:
        result=evaluate()
        write(OUT/"summary.json",result)
        for split,r in result["results"].items():
            print(split,r["contrasts"]["QHx-vs-QH"])
