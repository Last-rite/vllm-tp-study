"""Check the development result across repositories, with matched shuffled-context controls."""

from collections import Counter
import numpy as np
from analysis.kv_trust_inputs import DEV, PREVIOUS, PACKET, OUT, similarity
from analysis.kv_overnight_screen import atomic_json, private_rows, fingerprint
from analysis.kv_cache_residency import digest


def assess():
    src = private_rows(DEV)["rows"]
    ys = private_rows(PREVIOUS / "scored.json.gz")["rows"]
    views = private_rows(PACKET)["views"]
    picked = {}
    for k in sorted(src, key=lambda i: fingerprint("trust-development-one-target", i)):
        r = src[k]
        if r["length"] >= 820:
            picked.setdefault((r["repo"], r["target"]), k)
    family = []
    s = []
    me = []
    he = []
    for (repo, z), k in picked.items():
        r = src[k]
        family.append(repo)
        s.append(similarity(views[z], views[r["last"]]))
        me.append(abs(min(r["length"], 4096 * r["predicted"]["metadata"]) - ys[k]))
        he.append(abs(min(r["length"], 4096 * r["predicted"]["history"]) - ys[k]))
    fam = np.array(family)
    s = np.asarray(s)
    m = np.asarray(me)
    h = np.asarray(he)
    groups = sorted(set(family))
    sizes = Counter(family)
    out = []
    shuffle = []
    rng = np.random.default_rng(137145)
    for repo in groups:
        train = fam != repo
        test = ~train
        st = s[train]
        w = np.array([1 / sizes[g] for g in fam[train]])
        w /= w.sum()
        ix = np.argsort(st)
        qs = st[ix[np.searchsorted(np.cumsum(w[ix]), [0.25, 0.5, 0.75])]]
        _, t = min(
            ((np.dot(w, np.where(st >= t, h[train], m[train])), t) for t in qs),
            key=lambda z: (z[0], -z[1]),
        )
        mt, ht = m[test], h[test]
        trust = s[test] >= t
        err = np.where(trust, ht, mt).mean()
        perm = np.argsort(rng.random((3000, len(mt))), axis=1)
        placebo = np.where(trust[perm], ht, mt).mean(axis=1)
        shuffle.append(placebo)
        out.append(
            dict(
                repo=repo,
                count=int(test.sum()),
                threshold=float(t),
                trusted=int(trust.sum()),
                metadata=float(mt.mean()),
                history=float(ht.mean()),
                gate=float(err),
                shuffled_gate=float(np.mean(placebo)),
            )
        )
    rng = np.random.default_rng(435871)
    ix = rng.integers(len(groups), size=(10000, len(groups)))

    def delta(a, b):
        v = np.array([r[a] - r[b] for r in out])
        return dict(
            mean=v.mean(),
            repository_interval95=np.quantile(
                v[ix].mean(axis=1), [0.025, 0.975]
            ).tolist(),
        )

    placebo = np.mean(shuffle, axis=0) - np.mean([r["gate"] for r in out])
    res = dict(
        source=digest(DEV),
        targets=len(s),
        repositories=len(groups),
        rows=out,
        errors={
            a: np.mean([r[a] for r in out])
            for a in ("metadata", "history", "gate", "shuffled_gate")
        },
        gain_over_metadata=delta("metadata", "gate"),
        gain_over_history=delta("history", "gate"),
        shuffled_minus_gate=delta("shuffled_gate", "gate"),
        permutation_difference_interval95=np.quantile(placebo, [0.025, 0.975]).tolist(),
        informative_repositories=sum(0 < r["trusted"] < r["count"] for r in out),
    )
    atomic_json(OUT / "development-cross-validation.json", res)
    print({k: v for k, v in res.items() if k not in ("rows", "source")}, flush=True)


if __name__ == "__main__":
    assess()
