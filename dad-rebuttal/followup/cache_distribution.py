"""Run from the rebuttal/experiments checkout with PYTHONPATH=.:dad-rebuttal."""

from concurrent.futures import ProcessPoolExecutor
import heapq
import json
from pathlib import Path
from statistics import median

from analysis.kv_cache_residency import PrefixCache
from analysis.kv_openhands_replay import Sidecar
from replay_evidence import archived, excluded
from trace_input import groups, requests

ROOT = Path(__file__).resolve().parent


def replay(group):
    states = requests(group)
    result = {}
    for size in (32768, 192000):
        queue, prefix, bank = [], [PrefixCache(size), PrefixCache(size)], Sidecar(2048)
        bank.slots = size // 2048
        eligible, remote, actual_moves, stays = [], [], [], []
        admissions = prefix_sum = tokens = dual = 0
        evicting_completions = evicted_blocks = writes = 0

        def complete(dest, ev, obs):
            nonlocal evicting_completions, evicted_blocks, writes
            cache = prefix[dest]
            if ev.task not in excluded:
                added = sum(b not in cache.blocks for b in ev.blocks)
                removed = max(0, len(cache.blocks) + added - cache.limit)
                evicting_completions += int(removed > 0)
                evicted_blocks += removed
                writes += 1
            cache.dense_completion(ev)
            bank.finish(obs, dest)

        for i, row in enumerate(group["clock"]):
            rid = row["record"], row["turn"]
            w = row["w"]
            while queue and queue[0][0] <= row["t"]:
                _, _, dest, ev, obs = heapq.heappop(queue)
                complete(dest, ev, obs)
            if rid not in states:
                continue
            ev, span = states[rid]
            p = [16 * c.match(ev) for c in prefix]
            donors = [False, False]
            if span:
                for j in (0, 1):
                    held = bank.workers[j].get(span[0])
                    donors[j] = bool(held and held[0] != span[1] and p[j] <= span[2])
            if row["issue"] not in excluded:
                admissions += 1
                prefix_sum += max(p)
                tokens += ev.length
                if size == 32768:
                    assert any(donors) == (rid in archived)
                if any(donors):
                    ref = archived[rid]  # E4 independently found no newly eligible ID.
                    if size == 32768:
                        assert ref["prefixes"] == p and ref["donors"] == donors
                    n = ref["native"] if p[ref["native"]] == max(p) else p.index(max(p))
                    opts = [o for o in ref["options"] if o["native"] == ref["native"]]
                    assert len(opts) == 1
                    # Apply the archived Joint action only to summarize moves. E4 rescored both
                    # capacities and found an identical set of Joint-vs-Local disagreements.
                    moved = opts[0]["B"] // 2 != ref["native"]
                    eligible.append(rid)
                    dual += int(all(donors))
                    if donors[1 - n]:
                        lost = p[n] - p[1 - n]
                        remote.append(lost)
                        (actual_moves if moved else stays).append(lost)
                    else:
                        assert not moved
            ob = bank.inspect(span, p, w, i, rid[0])
            heapq.heappush(queue, (row["done"], i, w, ev, ob))
        while queue:
            _, _, dest, ev, obs = heapq.heappop(queue)
            complete(dest, ev, obs)
        assert writes == admissions
        result[size] = (
            admissions,
            prefix_sum,
            tokens,
            dual,
            eligible,
            remote,
            actual_moves,
            stays,
            evicting_completions,
            evicted_blocks,
        )
    return result


def summarize(xs):
    xs = sorted(xs)
    return dict(
        count=len(xs),
        zero=xs.count(0),
        one_to_1024=sum(0 < x <= 1024 for x in xs),
        between_1024_and_2048=sum(1024 < x < 2048 for x in xs),
        exactly_2048=xs.count(2048),
        above_2048=sum(x > 2048 for x in xs),
        p25=percentile(xs, 0.25),
        median=median(xs),
        p75=percentile(xs, 0.75),
        p90=percentile(xs, 0.90),
        maximum=max(xs),
    )


def percentile(xs, q):
    pos = q * (len(xs) - 1)
    k = int(pos)
    return round(xs[k] + (pos - k) * (xs[min(k + 1, len(xs) - 1)] - xs[k]), 2)


def main():
    results = {}
    with ProcessPoolExecutor(3) as pool:
        parts = list(pool.map(replay, groups(), chunksize=2))
    for size in (32768, 192000):
        rows = [part[size] for part in parts]
        admitted, prefix_sum, tokens, dual = [sum(r[i] for r in rows) for i in range(4)]
        ids, remote, moves, stays = [
            [v for r in rows for v in r[i]] for i in range(4, 8)
        ]
        assert len(ids) == len(set(ids)) == (310 if size == 32768 else 309)
        assert admitted == 41148 and len(moves) == 147
        results[size] = dict(
            admitted=admitted,
            eligible_turns=len(ids),
            eligible_worker_turns=len(ids) + dual,
            completions_evicting_prefix_blocks=sum(r[8] for r in rows),
            evicted_prefix_blocks=sum(r[9] for r in rows),
            two_donors=dual,
            prefix_hit=prefix_sum / tokens,
            remote_opportunity=summarize(remote),
            joint_moves=summarize(moves),
            joint_stays_with_remote=summarize(stays),
        )
    (ROOT / "cache_distribution.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
