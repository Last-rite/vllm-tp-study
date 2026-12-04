"""Reproduce the numbers in docs/KV_PAPER_REVIEW_2026-12-04.md.

Reads Ian's committed result files straight from git (commit 844c5ae on
origin/kv/ian-fresh-time-routing), so it needs no checkout and no GPU:

    git fetch origin
    python3 analysis/kv_paper_review_check.py

Sections:
  [C] ContractNLI 2,048-token span (contract_validation + contract_census)
  [O] OpenHands final panel (openhands_final)
"""

import collections
import gzip
import json
import statistics as st
import subprocess

COMMIT = "844c5ae"
med = st.median


def load(path):
    raw = subprocess.run(
        ["git", "show", f"{COMMIT}:results/kv/{path}"], capture_output=True, check=True
    ).stdout
    if path.endswith(".gz"):
        raw = gzip.decompress(raw)
    return json.loads(raw)


def contracts():
    print("[C] ContractNLI, span 2048")
    req = load("contract_validation/request-index.json.gz")
    dec = {
        d["i"]: d
        for d in load("contract_validation/decisions.json.gz")
        if d["n"] == 2048
    }

    # C2: where the contract starts and how long the exact prefixes are
    print("  contract start token: median %s, range %s-%s"
          % (med(r["start"] for r in req), min(r["start"] for r in req), max(r["start"] for r in req)))
    print("  prompt length: median %s" % med(r["length"] for r in req))
    print("  longest exact prefix per request: values %s"
          % dict(collections.Counter(max(r["pre"]) for r in req)))
    sw = [(req[i], d) for i, d in dec.items() if d["choices"]["A_plus"] != d["choices"]["B"]]
    lost = [r["pre"][d["choices"]["A_plus"] // 2] - r["pre"][d["choices"]["B"] // 2] for r, d in sw]
    print("  A+ -> B switches: %d; prefix tokens given up: %s"
          % (len(sw), dict(collections.Counter(lost))))

    # C5: arrival order
    docs = [r["doc"] for r in req]
    runs = 1 + sum(a != b for a, b in zip(docs, docs[1:]))
    print("  contracts: %d, contiguous runs in arrival order: %d" % (len(set(docs)), runs))

    # C1: ordinary prefill time vs the two workers' prefix lengths
    rows = []
    for src in ("contract_validation/service-raw.json", "contract_census/service-raw.json"):
        for card in load(src)["cards"]:
            for r in card["rows"]:
                if r["n"] == 2048:
                    rows.append((card["rank"], r))
    gap = collections.defaultdict(list)
    for _, r in rows:
        o = r["ordinary_ms"]
        if "0" in o and "1" in o:
            p = req[r["i"]]["pre"]
            gap[p[0] - p[1]].append(med(o["0"]) - med(o["1"]))
    print("  ordinary(w0) - ordinary(w1), same prompt and card, by prefix(w0) - prefix(w1):")
    for k in sorted(gap):
        print("    %+3d tokens: n=%3d  mean %+.2f ms" % (k, len(gap[k]), st.mean(gap[k])))

    noise = [abs(v[0] - v[1]) / med(v) for _, r in rows for v in r["ms"].values()]
    print("  repeat-to-repeat timing noise: median %.2f%%" % (100 * med(noise)))

    # C1: split each switch's saving into worker gap + same-worker reuse gain
    strata = collections.defaultdict(lambda: dict(total=[], gap=[]))
    for _, r in rows:
        d = dec[r["i"]]
        a, b = d["choices"]["A_plus"], d["choices"]["B"]
        o = r["ordinary_ms"]
        if a == b or "0" not in o or "1" not in o:
            continue
        ms = {int(k): med(v) for k, v in r["ms"].items()}
        kind = "ordinary->verify" if a % 2 == 0 else "donor->donor"
        strata[kind]["total"].append(ms[a] - ms[b])
        strata[kind]["gap"].append(med(o[str(a // 2)]) - med(o[str(b // 2)]))
    n = len(req)
    counts = {"ordinary->verify": 53, "donor->donor": 181}
    for kind, v in strata.items():
        t, g = st.mean(v["total"]), st.mean(v["gap"])
        c = counts[kind]
        if kind == "donor->donor":
            # Neither arm runs ordinary prefill here, so no gap split applies.
            print("  %-17s saving %.2f ms/switch, %.3f ms per arrival" % (kind, t, c * t / n))
            continue
        print("  %-17s saving %.2f ms/switch = ordinary gap between workers %.2f"
              " + same-worker reuse gain %.2f" % (kind, t, g, t - g))
        print("  %-17s per arrival: total %.3f ms = worker gap %.3f + reuse %.3f"
              % ("", c * t / n, c * g / n, c * (t - g) / n))

    res = load("contract_census/results.json")
    for arm in ("ordinary", "A_plus", "fallback", "B"):
        a = res["absolute"][arm]
        print("  %-9s mean prefill %.2f ms, readout accuracy %.1f%%"
              % (arm, a["ms"]["mean"], 100 * a["accuracy"]["mean"]))


def openhands():
    print("[O] OpenHands final panel")
    panel = {r["id"]: r for r in load("openhands_final/panel.json")["rows"]}
    svc = collections.defaultdict(list)
    for f in ("openhands_final/service-0.json", "openhands_final/service-1.json"):
        for r in load(f)["rows"]:
            svc[r["id"]].append(r)
    by = collections.defaultdict(list)
    for i, r in panel.items():
        if i not in svc:
            continue
        a = r["actions"]
        pre = [s["prefix"] for s in r["states"]]
        base = a["fallback"] if r["stratum"] == "stay" else a["A_plus"]
        new = a["B"]
        by[r["stratum"]].append((pre[new // 2], pre[base // 2], r["length"]))
    for k, v in by.items():
        print("  %-12s n=%2d  prefix on B's worker median %s, on baseline worker median %s,"
              " zero-prefix workers: %d"
              % (k, len(v), med(x[0] for x in v), med(x[1] for x in v),
                 sum(x[0] == 0 or x[1] == 0 for x in v)))

    t = load("openhands_final/timing.json")
    s = t["strata"]
    N = 41148
    print("  strata (mean ms saved, wins/n):",
          {k: (round(v["mean_ms"], 2), "%d/%d" % (v["wins"], v["n"])) for k, v in s.items()})
    print("  per-arrival vs A+: %.4f ms (reported)" % t["all_arrival_saved_ms"]["A_plus"])
    print("    = shared moves 141 x %.2f / N = %.4f" % (s["shared_move"]["mean_ms"], 141 * s["shared_move"]["mean_ms"] / N))
    print("    + donor changes 6 x %.2f / N = %.4f" % (s["other_donor"]["mean_ms"], 6 * s["other_donor"]["mean_ms"] / N))
    print("  per-arrival vs Fallback: %.4f ms" % t["all_arrival_saved_ms"]["fallback"])


if __name__ == "__main__":
    contracts()
    openhands()
