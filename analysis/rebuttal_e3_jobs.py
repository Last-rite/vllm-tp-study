"""Rebuttal E3 job packets for harness/rebuttal_e3_live.py (protocol: docs/REBUTTAL_E3_PROTOCOL.md).

  python3 -m analysis.rebuttal_e3_jobs calibrate          # job C: disjoint training contracts
  python3 -m analysis.rebuttal_e3_jobs fit                # after job C: service model + capacity
  python3 -m analysis.rebuttal_e3_jobs measure            # jobs M1..M4 (90%) and M5 (50%, 75%)
"""
import gzip
import json
from pathlib import Path
import sys

import numpy as np

from analysis.rebuttal_e3_inputs import PUB, WORK

JOBS = Path("../kv-exec-work")
STAGE = Path("../dad-e1")       # historical receiver modules (same stack as E1)
MODULES = ("kv_anchor_attention.py", "kv_cumulative_prefix.py", "kv_executor.py", "kv_four_arm_quality.py",
           "kv_full_prefix_precision.py", "kv_matched_prefix_service.py", "kv_packed_prefill.py",
           "kv_scale_receiver.py", "kv_stock_decode_repeat.py")
ARMS = ("local", "joint", "qjoint", "qord")
LATIN = (("local", "joint", "qjoint", "qord"), ("joint", "qord", "local", "qjoint"),
         ("qjoint", "local", "qord", "joint"), ("qord", "qjoint", "joint", "local"))
SEEDS = (73101, 73102, 73103, 73104)
EXTRA_SEEDS = (73106, 73107, 73108, 73109)   # second complete Latin square at 90% (M6-M9)
BUDGET_S = 285


def inputs():
    with gzip.open(WORK / "inputs.json.gz", "rt") as f:
        return json.load(f)


def base(part):
    from analysis.kv_selective_work import TAU
    local = {}
    for d, t in part["docs"].items():
        for j, rid in enumerate(t["members"]):
            local[rid] = [d, j]
    reqs = [dict(tokens=r["tokens"], start=r["start"], key=r["key"], doc=r["doc"], id=r["id"]) for r in part["requests"]]
    return dict(requests=reqs, local=[local[i] for i in range(len(reqs))],
                tables={d: dict(gain=t["gain"], sim=t["sim"]) for d, t in part["docs"].items()},
                tau=TAU, span=2048, budget_s=BUDGET_S)


def add_warm(p):
    """Append untimed warm-up requests from one calibration contract (disjoint from the measured
    contracts): a long and a short ordinary prefill, then one span origin and three verified targets."""
    from analysis.kv_overnight_screen import fingerprint
    cal = inputs()["calibrate"]["requests"]
    by = {}
    for r in cal:
        if r["key"]:
            by.setdefault(r["key"], []).append(r)
    key = min((k for k, v in by.items() if len(v) >= 4), key=lambda k: fingerprint("rebuttal-v1/e3-warm", k))
    group = by[key][:4]
    plain = sorted((r for r in cal if r["key"] is None), key=lambda r: len(r["tokens"]))
    extra = [plain[-1], plain[len(plain) // 2]]
    base_i = len(p["requests"])
    for r in extra + group:
        p["requests"].append(dict(tokens=r["tokens"], start=r["start"], key=r["key"], doc=r["doc"], id=r["id"]))
    p["warm"] = [[base_i, 0], [base_i + 1, 0], [base_i + 2, 0], [base_i + 3, 1], [base_i + 4, 1], [base_i + 5, 1]]


def poisson(rate, n, seed):
    gaps = np.random.default_rng(seed).exponential(1.0 / rate, n)
    return (np.cumsum(gaps) - gaps[0]).tolist()


def write(name, packet, design):
    d = JOBS / name
    d.mkdir(parents=True, exist_ok=True)
    packet["design"] = design
    with gzip.open(d / "packet.json.gz", "wt") as f:
        json.dump(packet, f)
    files = {m: str((STAGE / m).resolve()) for m in MODULES}
    files["rebuttal_e3_live.py"] = str(Path("harness/rebuttal_e3_live.py").resolve())
    files["packet.json.gz"] = str((d / "packet.json.gz").resolve())
    files["dynamo.tgz"] = str(dynamo_tarball())
    spec = dict(name=name, gpus=2, minutes=6, timeout_s=340, files=files,
                entry="rebuttal_e3_live.py", outputs=["live-result.json"], max_su=10.0)
    (d / "spec.json").write_text(json.dumps(spec, indent=1))
    print(name, len(packet["blocks"]), "blocks")


def dynamo_tarball():
    """Dynamo 1.6.0 runtime (abi3) as one file; the staging tool copies flat files only."""
    import tarfile
    out = WORK / "dynamo-1.6.0.tgz"
    if not out.exists():
        with tarfile.open(out, "w:gz") as t:
            t.add("../kv-four-arm-work/runtime/dynamo", "dynamo",
                  filter=lambda x: None if "__pycache__" in x.name else x)
    return out.resolve()


def calibrate():
    from analysis.kv_cache_residency import digest
    from analysis.kv_overnight_screen import fingerprint
    src = inputs()["calibrate"]
    p = base(src)
    n = len(p["requests"])
    order = sorted(range(n), key=lambda i: fingerprint("rebuttal-v1/e3-serial", i))
    serial = dict(label="serial", kind="serial", per_worker=[order[:90], order[90:180]], estimate_s=25)
    blocks = [serial]
    for s in (1, 2):
        stream = sorted(range(n), key=lambda i: fingerprint("rebuttal-v1/e3-capacity", s, i))[:420]
        blocks.append(dict(label=f"capacity-{s}", arm="local", seed=s, stream=stream,
                           arrival_ns=[0] * len(stream), drain_s=80, estimate_s=45))
    p["blocks"] = blocks
    p["service_fit"] = [0.0, 0.0, 0.0]
    write("rebuttal-e3-calibrate", p, digest(Path("docs/REBUTTAL_E3_PROTOCOL.md")))


def fit():
    from scipy.optimize import nnls
    res = json.loads((JOBS / "rebuttal-e3-calibrate" / "out" / "live-result.json").read_text())
    blocks = {b["label"]: b for b in res["blocks"]}
    # Deviation (protocol): the first request on each worker carries CUDA warm-up (~220 ms); drop it.
    seen, rows = set(), []
    for r in blocks["serial"]["rows"]:
        if r["worker"] in seen:
            rows.append(r)
        seen.add(r["worker"])
    n = np.array([r["tokens"] for r in rows], float)
    y = np.array([r["ms"] for r in rows])
    A = np.c_[np.ones_like(n), n, n * n]
    coef, _ = nnls(A, y)
    resid = y - A @ coef
    cap = []
    for s in (1, 2):
        b = blocks[f"capacity-{s}"]
        rs = [r for r in b["rows"] if "received" in r]
        span_s = (max(r["received"] for r in rs) - min(r["sent"] for r in rs)) / 1e9
        cap.append(len(rs) / span_s)
    out = dict(service_fit=coef.tolist(), fit_rmse_ms=float(np.sqrt(np.mean(resid ** 2))),
               fit_n=len(rows), capacity_rps=cap, capacity_mean_rps=float(np.mean(cap)),
               load_s=res.get("load_s"), workers=[w["uuid"] for w in res["workers"]])
    PUB.mkdir(parents=True, exist_ok=True)
    (PUB / "calibration.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


def measure(extend=False):
    from analysis.kv_cache_residency import digest
    cal = json.loads((PUB / "calibration.json").read_text())
    src = inputs()["measure"]
    cap = cal["capacity_mean_rps"]
    design = digest(PUB / "calibration.json")
    n = len(src["requests"])
    seeds, first = (EXTRA_SEEDS, 6) if extend else (SEEDS, 1)
    for j, (seed, order) in enumerate(zip(seeds, LATIN)):
        p = base(src)
        add_warm(p)
        p["service_fit"] = cal["service_fit"]
        rng = np.random.default_rng(seed)
        stream = rng.permutation(n).tolist()
        rate = 0.9 * cap
        arr = [int(x * 1e9) for x in poisson(rate, n, seed)]
        est = arr[-1] / 1e9 + 8
        p["blocks"] = [dict(label=f"s{seed}-90-{a}", arm=a, seed=seed, load=0.9, rate=rate, stream=stream,
                            arrival_ns=arr, drain_s=40, estimate_s=est) for a in order]
        write(f"rebuttal-e3-m{j + first}", p, design)
    if extend:
        return
    p = base(src)
    add_warm(p)
    p["service_fit"] = cal["service_fit"]
    seed = 73105
    stream = np.random.default_rng(seed).permutation(n).tolist()[:300]
    blocks = []
    for load in (0.5, 0.75):
        rate = load * cap
        arr = [int(x * 1e9) for x in poisson(rate, len(stream), seed + int(100 * load))]
        for a in LATIN[0 if load == 0.5 else 2]:
            blocks.append(dict(label=f"s{seed}-{int(100 * load)}-{a}", arm=a, seed=seed, load=load, rate=rate,
                               stream=stream, arrival_ns=arr, drain_s=40, estimate_s=arr[-1] / 1e9 + 8))
    p["blocks"] = blocks
    write("rebuttal-e3-m5", p, design)


if __name__ == "__main__":
    {"calibrate": calibrate, "fit": fit, "measure": measure,
     "extend": lambda: measure(extend=True)}[sys.argv[1]]()
