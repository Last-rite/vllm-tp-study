"""Rebuttal E3 report: client TTFT by arm and load from the collected live jobs (pilot).

  python3 -m analysis.rebuttal_e3_report     # writes results/rebuttal/e3/report.json and raw copies
"""
import json
from pathlib import Path
import shutil

import numpy as np
from scipy import stats

from analysis.rebuttal_e3_jobs import ARMS, JOBS
from analysis.rebuttal_e3_inputs import PUB

PCTL = (50, 95, 99)
CONTRASTS = (("joint", "local"), ("qjoint", "joint"), ("qjoint", "qord"), ("qjoint", "local"), ("qord", "local"))


def block_stats(b):
    rows = b["rows"]
    done = [r for r in rows if "received" in r]
    ttft = np.array([(r["received"] - r["scheduled"]) / 1e6 for r in done])
    wait = np.array([(r["worker_start"] - r["sent"]) / 1e6 for r in done])
    svc = np.array([(r["worker_end"] - r["worker_start"]) / 1e6 for r in done])
    late = np.array([(r["sent"] - r["scheduled"]) / 1e6 for r in rows])
    router = np.array([(r["dynamo_ns"] + r["decide_ns"]) / 1e6 for r in rows])
    p99 = np.percentile(ttft, 99)
    out = dict(
        label=b["label"], arm=b["arm"], seed=b["seed"], load=b["load"], rate=b["rate"],
        requests=b["requests"], completed=len(done), unfinished=b["unfinished"], wall_s=b["wall_s"],
        ttft={f"p{q}": float(np.percentile(ttft, q)) for q in PCTL} | dict(mean=float(ttft.mean()), max=float(ttft.max())),
        above_p99=int((ttft > p99).sum()),
        queue_wait=dict(mean=float(wait.mean()), p99=float(np.percentile(wait, 99))),
        service=dict(mean=float(svc.mean()), p50=float(np.median(svc))),
        router_ms=dict(p50=float(np.median(router)), p99=float(np.percentile(router, 99))),
        release_late_ms=dict(p50=float(np.median(late)), p99=float(np.percentile(late, 99)), max=float(late.max())),
        worker1_share=float(np.mean([r["worker"] for r in rows])),
        busy_share=[float(svc[[r["worker"] == w for r in done]].sum() / 1e3 / b["wall_s"]) for w in (0, 1)],
        verify_decided=float(np.mean([r["verify"] for r in rows])),
        verified_ran=float(np.mean([r.get("verified", False) for r in done])),
        evicted_before_run=int(sum(r.get("evicted_before_run", False) for r in done)),
        moved_from_native=float(np.mean([r["worker"] != r["native"] for r in rows])),
    )
    vs = [s for s, r in zip(svc, done) if r["verified"]]
    os_ = [s for s, r in zip(svc, done) if not r["verified"]]
    out["service"].update(verified_mean=float(np.mean(vs)) if vs else None, ordinary_mean=float(np.mean(os_)))
    return out


def main():
    raw = PUB / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    blocks, jobs, skipped = [], [], []
    for j in range(1, 10):
        d = JOBS / f"rebuttal-e3-m{j}"
        f = d / "out" / "live-result.json"
        if not f.exists():
            continue
        res = json.loads(f.read_text())
        shutil.copy(f, raw / f"m{j}-{res['job']}.json")
        receipt = json.loads((d / "receipt.json").read_text()) if (d / "receipt.json").exists() else {}
        jobs.append(dict(name=f"m{j}", job=res["job"], su=receipt.get("su"), total_s=res["total_s"],
                         load_s=res["load_s"], skipped=res["skipped"], workers=[w["uuid"] for w in res["workers"]],
                         warm=[round(w["ms"], 1) for w in res.get("warm", [])]))
        skipped += res["skipped"]
        for b in res["blocks"]:
            blocks.append(dict(block_stats(b), job=f"m{j}", position=res["blocks"].index(b)))
            # first-token agreement: verified runs vs ordinary runs of the same request in this job
        ordinary = {}
        for b in res["blocks"]:
            for r in b["rows"]:
                if "token" in r and not r["verified"]:
                    ordinary.setdefault(r["rid"], set()).add(r["token"])
        for b, s in zip(res["blocks"], blocks[-len(res["blocks"]):]):
            pairs = [(r["token"], ordinary[r["rid"]]) for r in b["rows"] if r.get("verified") and r["rid"] in ordinary]
            s["first_token_match"] = [sum(t in o for t, o in pairs), len(pairs)]
    contrasts = {}
    for load in sorted({b["load"] for b in blocks}):
        by = {}
        for b in blocks:
            if b["load"] == load:
                by.setdefault(b["seed"], {})[b["arm"]] = b
        for a, c in CONTRASTS:
            seeds = [s for s, v in by.items() if a in v and c in v]
            row = dict(seeds=len(seeds))
            for m in ("p50", "p95", "p99", "mean"):
                d = np.array([by[s][a]["ttft"][m] - by[s][c]["ttft"][m] for s in seeds])
                row[m] = dict(diffs=d.round(2).tolist(), mean=float(d.mean()) if len(d) else None)
                if len(d) >= 2:
                    h = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
                    row[m]["ci95"] = [float(d.mean() - h), float(d.mean() + h)]
            contrasts[f"{int(load * 100)}%:{a}-{c}"] = row
    by_arm = {}
    for load in sorted({b["load"] for b in blocks}):
        for a in ARMS:
            bs = [b for b in blocks if b["load"] == load and b["arm"] == a]
            if bs:
                by_arm[f"{int(load * 100)}%:{a}"] = {m: float(np.mean([b["ttft"][m] for b in bs])) for m in ("p50", "p95", "p99", "mean")} | dict(
                    blocks=len(bs), verified_ran=float(np.mean([b["verified_ran"] for b in bs])),
                    moved=float(np.mean([b["moved_from_native"] for b in bs])))
    out = dict(jobs=jobs, skipped=skipped, by_arm=by_arm, contrasts=contrasts, blocks=blocks,
               su=sum(j["su"] or 0 for j in jobs))
    (PUB / "report.json").write_text(json.dumps(out, indent=1) + "\n")
    for k, v in by_arm.items():
        print(f"{k:12s} p50 {v['p50']:7.1f} p95 {v['p95']:7.1f} p99 {v['p99']:7.1f} mean {v['mean']:6.1f} verified {v['verified_ran']:.3f} moved {v['moved']:.3f} (n={v['blocks']})")
    for k, v in contrasts.items():
        print(k, {m: (round(v[m]["mean"], 1) if v[m]["mean"] is not None else None, [round(x, 1) for x in v[m].get("ci95", [])]) for m in ("p50", "p95", "p99")})


if __name__ == "__main__":
    main()
