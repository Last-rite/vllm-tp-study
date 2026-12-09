"""Replay the submitted OpenHands snapshots. Run from the vllm-tp-study checkout."""

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import gzip
import heapq
import json
from pathlib import Path

from trace_input import groups, requests
from analysis.kv_cache_residency import PrefixCache
from analysis.kv_openhands_replay import Sidecar

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results/kv"
BASE = RESULTS / "openhands_fresh_cpu"
ARMS = ((32768, 32768), (32768, 192000), (192000, 32768), (192000, 192000))


def load(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as stream:
        return json.load(stream)


excluded = set(load(BASE / "coverage.json")["excluded_issues"])
archived = {(r["record"], r["turn"]): r for r in load(BASE / "donor-decisions.json.gz")}
paper_panel = load(RESULTS / "openhands_final/panel.json")["rows"]
ordinary_beta = load(RESULTS / "four_arm/decisions.json")["ordinary_beta"]
# Take every timed sole-donor observation irrespective of the archive's stratum labels.
fig1 = {
    r["id"]
    for r in paper_panel
    if sum(s["origin_hash"] is not None for s in r["states"]) == 1
}
assert len(fig1) == 47


def replay(group):
    admitted = requests(group)
    caches = {
        size: [PrefixCache(size), PrefixCache(size)] for size in {a[0] for a in ARMS}
    }
    banks = {arm: Sidecar(2048) for arm in ARMS}
    for arm, bank in banks.items():
        bank.slots = arm[1] // 2048
    pending, checks, samples = [], set(), []
    counts = {arm: Counter() for arm in ARMS}
    issues = Counter()
    for i, e in enumerate(group["clock"]):
        rec, turn, w = e["record"], e["turn"], e["w"]
        while pending and pending[0][0] <= e["t"]:
            _, _, dest, prior_ev, observations = heapq.heappop(pending)
            for pair in caches.values():
                pair[dest].dense_completion(prior_ev)
            for arm, bank in banks.items():
                bank.finish(observations[arm], dest)
        if (rec, turn) not in admitted:
            continue
        ev, span = admitted[rec, turn]
        n, lo = ev.length, None if span is None else span[2]
        pre = {
            size: tuple(16 * cache.match(ev) for cache in pair)
            for size, pair in caches.items()
        }
        keep = e["issue"] not in excluded
        request_id = f"{rec}/{turn}"
        observations = {}
        if keep:
            issues[e["issue"]] += 1
        for arm, bank in banks.items():
            p = pre[arm[0]]
            donors = []
            for j in range(2):
                entry = bank.workers[j].get(span[0]) if span else None
                donors.append(
                    entry[2] if entry and entry[0] != span[1] and p[j] <= lo else None
                )
            eligible = tuple(d is not None for d in donors)
            native_set = [j for j in range(2) if p[j] == max(p)]
            observations[arm] = bank.inspect(span, p, w, i, rec)
            if not keep:
                continue
            c = counts[arm]
            c.update(
                {
                    "turns": 1,
                    "prompt_tokens": n,
                    "prefix_tokens": max(p),
                    "any_prefix": int(max(p) > 0),
                    "any_donor": int(any(eligible)),
                    "two_donors": int(all(eligible)),
                }
            )
            c["remote_tie_averaged"] += sum(eligible[1 - j] for j in native_set) / len(
                native_set
            )
            c["sole_remote_tie_averaged"] += sum(
                eligible[1 - j] and not eligible[j] for j in native_set
            ) / len(native_set)
            if arm == ARMS[0]:
                base_state = (p, donors)
                row = archived.get((rec, turn))
                assert bool(row) == any(eligible), (rec, turn, eligible)
                native = native_set[0]
                mode = "ordinary"
                if row:
                    assert (
                        list(p) == row["prefixes"] and list(eligible) == row["donors"]
                    )
                    assert row["native"] in native_set
                    native = row["native"]
                    action = next(
                        o["A_plus"] for o in row["options"] if o["native"] == native
                    )
                    assert action // 2 == native
                    c["joint_moves"] += int(
                        next(o["B"] for o in row["options"] if o["native"] == native)
                        // 2
                        != native
                    )
                    guard_moves = (
                        not eligible[native]
                        and eligible[1 - native]
                        and p[native] - p[1 - native] < 2048
                    )
                    c["guard_moves"] += int(guard_moves)
                    mode = "verify" if action % 2 else "ordinary"
                    c["archived_remote"] += int(eligible[1 - native])
                    checks.add((rec, turn))
                prefix = p[native]
                suffix = n - prefix
                ordinary_ms = (
                    ordinary_beta[0]
                    + ordinary_beta[1] * suffix / 1000
                    + ordinary_beta[2] * suffix * (n + prefix) / 1e6
                )
                c["negative_absolute_ordinary_predictions"] += int(ordinary_ms < 0)
                length_band = (
                    "0-4095" if n < 4096 else "4096-8191" if n < 8192 else "8192+"
                )
                hit_band = (
                    "zero"
                    if prefix == 0
                    else "<50%"
                    if 2 * prefix < n
                    else "50-90%"
                    if 10 * prefix < 9 * n
                    else "90%+"
                )
                samples.append(
                    (request_id, e["issue"], n, prefix, mode, length_band, hit_band)
                )
            if request_id in fig1 and (p, donors) == base_state:
                c["fig1_same_prefixes_and_donor_origins"] += 1
        heapq.heappush(pending, (e["done"], i, w, ev, observations))
    return counts, checks, issues, samples


def main():
    total = {a: Counter() for a in ARMS}
    checked, issue_counts, strata = set(), Counter(), defaultdict(list)
    with ProcessPoolExecutor(max_workers=3) as pool:
        for counts, checks, issues, samples in pool.map(replay, groups(), chunksize=2):
            for a in ARMS:
                total[a].update(counts[a])
            checked.update(checks)
            issue_counts.update(issues)
            for rid, issue, n, p, mode, lb, hb in samples:
                strata[(mode, lb, hb)].append(
                    dict(id=rid, issue=issue, prompt=n, prefix=p)
                )
    assert checked == {k for k, v in archived.items() if v["issue"] not in excluded}
    assert issue_counts == {
        k: r["admitted"]
        for k, r in load(BASE / "issue-denominators.json").items()
        if k not in excluded and r.get("admitted", 0)
    }
    prime = total[ARMS[0]]
    assert (
        prime["turns"],
        prime["any_donor"],
        prime["archived_remote"],
        prime["two_donors"],
    ) == (41148, 310, 196, 32)
    assert (prime["joint_moves"], prime["guard_moves"]) == (147, 144)
    summary = {}
    for (p, b), c in total.items():
        c["prefix_token_fraction"] = c["prefix_tokens"] / c["prompt_tokens"]
        c["any_prefix_turn_fraction"] = c["any_prefix"] / c["turns"]
        summary[f"prefix_{p}_interior_{b}"] = dict(c)
    panel = []
    for (mode, length, hit), rows in sorted(strata.items()):
        rows.sort(
            key=lambda r: sha256(
                ("dad-rebuttal-baseline-v1/" + r["id"]).encode()
            ).digest()
        )
        panel.append(
            dict(
                mode=mode,
                length_band=length,
                prefix_fraction_band=hit,
                population=len(rows),
                sample=rows[:12],
            )
        )
    assert sum(s["population"] for s in panel) == 41148
    for name, data in (
        ("cache_sensitivity.json", summary),
        ("baseline_timing_panel.json", panel),
    ):
        (HERE / name).write_text(json.dumps(data, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)
    print(
        "Baseline timing panel:",
        sum(len(s["sample"]) for s in panel),
        "turns across",
        len(panel),
        "strata",
    )


if __name__ == "__main__":
    main()
