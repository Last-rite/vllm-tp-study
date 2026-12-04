"""Fit the verifier-history grid and write choices before fresh target scoring."""
import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from analysis.kv_e1_oracle import digest, positive_median

SIGNALS = ("bit", "margin", "logscore", "l1", "mse", "concentration", "neighbors")
META = ("length", "offset", "shift", "context")
PUBLIC = META + ("qdiff", "cdiff")
SCENARIOS = {"both": (1,1,"AB"), "A_only": (1,1,"A"), "B_only": (1,1,"B"),
             "neither": (1,1,""), "A90": (.90,1,"AB"), "B90": (1,.90,"AB"),
             "A75": (.75,1,"AB"), "B75": (1,.75,"AB")}


def jsonlines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def grid():
    yield "public", PUBLIC
    for n in range(1,len(SIGNALS)+1):
        for group in combinations(SIGNALS,n):
            for suffix, terms in (("none",()), ("q",("qdiff",)), ("c",("cdiff",)), ("qc",("qdiff","cdiff"))):
                names = PUBLIC + group + tuple(f"{t}*{s}" for t in terms for s in group)
                yield "+".join(group)+"/"+suffix, names


def jaccard(a,b):
    a,b=set(a),set(b)
    return len(a&b)/len(a|b) if a or b else 0.


def public_features(ep, target, worker, k):
    donor, prime = ep["donors"][worker], ep["primes"][worker]
    t,s = target["start"], donor["start"]
    if target["tokens"][t:t+k] != donor["tokens"][s:s+k]:
        raise ValueError("mismatched aligned passage")
    ctx = lambda p: p["tokens"][max(0,p["start"]-32):p["start"]]
    q = lambda p: [p["tokens"][i] for i in p["question"]]
    return dict(length=k,offset=np.arange(k)/max(1,k-1),shift=abs(t-s),context=jaccard(ctx(target),ctx(donor)),
                qdiff=1-jaccard(q(prime),q(target)),cdiff=1-jaccard(ctx(prime),ctx(target)))


def past_features(ep, target, worker, k, prior, tau, scales):
    values = public_features(ep, target, worker, k)
    score,e,l1 = prior[worker,:k].T.astype(float)
    bit = (score <= tau).astype(float)
    i=np.arange(k)
    lo, hi = np.maximum(i-4,0), np.minimum(i+5,k)
    sums = np.r_[0.,bit.cumsum()]
    count = hi-lo-1
    neighbors = np.divide(sums[hi]-sums[lo]-bit,count,out=np.zeros(k),where=count>0)
    values.update(bit=bit,margin=score/tau-1,logscore=np.log1p(score/tau),
                  l1=np.log1p(l1/scales["l1"]),mse=np.log1p(e/scales["mse"]),
                  concentration=np.log(np.maximum(1,e/np.maximum(l1*l1,1e-24))),neighbors=neighbors)
    for term in ("qdiff","cdiff"):
        for sig in SIGNALS:
            values[f"{term}*{sig}"]=values[term]*values[sig]
    return {name:np.broadcast_to(val,(k,)) for name,val in values.items()}


def matrix(values,names):
    return np.column_stack([values[name] for name in names])


def probs(values, model):
    z = matrix(values, model["columns"]) @ model["weights"] + model["offset"]
    return 1/(1+np.exp(-np.clip(z,-700,700)))


def old_data(assets):
    data={"train":[],"validation":[]}
    for ep in jsonlines(assets/"episodes.jsonl"):
        split=ep["split"]
        if split not in data:
            continue
        p=assets/"paired"/ep["request"]
        with np.load(str(p)+".prepare.npz") as f:
            prior=f["prior"]
            y=f["outcome"] if split=="train" else None
        if y is None:
            with np.load(str(p)+".reveal.npz") as f:
                y=f["outcome"]
        data[split].append((ep,prior,y))
    return data


def fit_grid(assets):
    data=old_data(assets)
    train=data["train"]
    tau=positive_median(np.concatenate([y[:,:,0].ravel() for _,_,y in train]))
    scales={name:positive_median(np.concatenate([p[:,:,j].ravel() for _,p,_ in train]))
            for name,j in (("l1",2),("mse",1))}
    def design(ep,p,w):
        return past_features(ep,ep["target"],w,ep["length"],p,tau,scales)
    features=[design(ep,p,w) for ep,p,_ in train for w in (0,1)]
    joined={k:np.concatenate([f[k] for f in features]) for k in features[0]}
    labels=np.concatenate([(y[:,:,0]<=tau).ravel() for _,_,y in train])
    weights=np.concatenate([np.full(y.shape[:2],1/ep["length"]).ravel() for ep,_,y in train])
    valid=[([design(ep,p,w) for w in (0,1)],y[:,:,0]<=tau) for ep,p,y in data["validation"]]
    fitted,ranking={},[]
    for arm,names in [("cold",META),*grid()]:
        x=matrix(joined,names)
        scaler=StandardScaler().fit(x,sample_weight=weights)
        solver=LogisticRegression(C=1,max_iter=1000,tol=1e-8)
        solver.fit(scaler.transform(x),labels,sample_weight=weights)
        coeff=solver.coef_[0]/scaler.scale_
        model={"columns":names,"weights":coeff.tolist(),"offset":float(solver.intercept_[0]-coeff@scaler.mean_)}
        fitted[arm]=model
        if arm=="cold":
            continue
        excess,brier=[],[]
        for fs,actual in valid:
            pred=np.stack([probs(f,model) for f in fs])
            choice=int(pred[1].sum()>pred[0].sum())
            passes=actual.sum(1)
            excess.append(int(max(passes)-passes[choice]))
            brier.append(float(np.square(pred-actual).mean()))
        ranking.append({"arm":arm,"val_excess":float(np.mean(excess)),"extra_terms":len(names)-len(PUBLIC),
                        "val_brier":float(np.mean(brier))})
    ranking.sort(key=lambda r:(r["val_excess"],r["extra_terms"],r["val_brier"],r["arm"]))
    return {"tau":tau,"scales":scales,"selected":ranking[0]["arm"],"models":fitted,"ranking":ranking}


def decision_record(ep,target,prior,fit,fracs,extra):
    """Both workers use the cold metadata model whenever their prior is withheld."""
    fA,fB,visible=fracs
    lengths=[int(ep["length"]*frac) for frac in (fA,fB)]
    views=[past_features(ep,target,w,k,prior,fit["tau"],fit["scales"]) for w,k in enumerate(lengths)]
    arms=list(dict.fromkeys(["public",fit["selected"],"cold","bit/none","margin+mse/q",*extra]))
    choices={}
    for arm in arms:
        saved=[float(probs(view,fit["models"][arm if name in visible else "cold"]).sum())
               for view,name in zip(views,"AB",strict=True)]
        choices[arm]=int(saved[1]>saved[0])
    return {"counts":lengths,"chosen":choices}


def freeze(assets, fresh, raw, out):
    if any(raw.glob("*.targets.npz")) or (out/"seal.json").exists():
        raise ValueError("use a fresh output for a new protocol")
    old_titles={e["family"] for e in jsonlines(assets/"episodes.jsonl")}
    episodes=jsonlines(fresh)
    if len(episodes)!=8 or len({e["family"] for e in episodes}-old_titles)!=8:
        raise ValueError("eight disjoint fresh families required")
    fit=fit_grid(assets)
    out.mkdir(parents=True,exist_ok=True)
    (out/"fits.json").write_text(json.dumps(fit,sort_keys=True)+"\n")
    rows=[]
    for ep in episodes:
        with np.load(raw/f'{ep["request"]}.prepare.npz') as f:
            if "outcome" in f:
                raise ValueError("target outcomes found in prior input")
            prior=f["prior"]
        for name,target in ep["variants"].items():
            records={scenario:decision_record(ep,target,prior,fit,fracs,
                     [a for a,_ in grid()] if scenario=="both" else [])
                     for scenario,fracs in SCENARIOS.items()}
            rows.append({"family":ep["family"],"request":ep["request"],"variant":name,
                         "tokens":len(target["tokens"]),"scenarios":records})
    pred=out/"predictions.jsonl"
    pred.write_text("".join(json.dumps(row,sort_keys=True)+"\n" for row in rows))
    seal={"episodes":digest(fresh),"predictions":digest(pred),"fits":digest(out/"fits.json"),
          "tau":fit["tau"],"selected":fit["selected"],"families":8,"targets":len(rows)}
    (out/"seal.json").write_text(json.dumps(seal,indent=2)+"\n")
    print(json.dumps(seal))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("assets","fresh","raw","out"):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    with threadpool_limits(limits=1):
        freeze(a.assets,a.fresh,a.raw,a.out)
