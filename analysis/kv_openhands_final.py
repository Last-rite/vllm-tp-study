"""Reconstruct and seal the published OpenHands primary and sampled secondary panel."""

import asyncio
from collections import Counter
from hashlib import sha256
from pathlib import Path
from analysis import kv_openhands_fresh_cpu as cpu
from analysis.kv_cache_residency import digest, read
from analysis.kv_long_agent_external import keep
from analysis.kv_overnight_screen import atomic_json, private_rows
from analysis.kv_recurrence_inputs import token_hash
from analysis.kv_selective_work import TAU

OUT = Path("results/kv/openhands_final")
WORK = Path("../kv-four-arm-work/openhands-final")
PLAN = Path("docs/KV_FINAL_GPU_EXPERIMENT_SPLIT.md")


def rid(row):
    return f"{row['record']}/{row['turn']}"


def cohort(row):
    d = cpu.chosen(row)
    if d["B"] == d["fallback"]:
        return "agree" if d["B"] == d["A_plus"] else "shared_move"
    return "stay" if d["B"] == d["A_plus"] else "other_donor"


async def prepare():
    WORK.mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True)
    src = cpu.PUB / "donor-decisions.json.gz"
    full = private_rows(src)
    cov = read(cpu.PUB / "coverage.json")
    assert digest(src) == cov["decisions_sha256"]
    excluded = set(cov["excluded_issues"])
    fresh = {rid(r): r for r in full if r["issue"] not in excluded}
    pool = Counter(map(cohort, fresh.values()))
    assert pool == dict(stay=23, other_donor=6, shared_move=141, agree=140)
    selected = {k for k, r in fresh.items() if cohort(r) in ("stay", "other_donor")}
    shared = sorted(
        (k for k, r in fresh.items() if cohort(r) == "shared_move"),
        key=lambda k: sha256(("openhands-final-shared-v1/" + k).encode()).digest(),
    )
    selected.update(shared[:24])
    assert (
        cov["populations"]["fresh"]["admitted"]
        - sum(pool[k] for k in ("stay", "other_donor", "shared_move"))
        == 40978
    )
    draws = {(r["record"], r["turn"]): r["native"] for r in full}
    observed, dispatch, sealed, cases = set(), [], [], []

    def capture(row, tokens, start, workers):
        k = rid(row)
        if k not in fresh:
            return
        assert fresh[k] == row and k not in observed
        observed.add(k)
        dispatch.append(
            dict(
                id=k,
                tokens=tokens,
                start=start,
                workers=workers,
                native=row["native"],
                chosen=cpu.chosen(row),
            )
        )
        if k not in selected:
            return
        actions = {a: cpu.chosen(row)[a] for a in ("A_plus", "B", "fallback")}
        reduced = [dict(prefix=w["prefix"], origin=w["origin"]) for w in workers]
        for w in reduced:
            assert w["prefix"] > 0
        sealed.append(
            dict(
                id=k,
                issue=row["issue"],
                repo=cpu.repo(row["issue"]),
                record=row["record"],
                turn=row["turn"],
                tool=row["tool"],
                target=row["target"],
                length=len(tokens),
                start=start,
                native=row["native"],
                actions=actions,
                stratum=cohort(row),
                states=[
                    dict(
                        prefix=w["prefix"],
                        prefix_hash=token_hash(tokens[: w["prefix"]]),
                        origin_hash=token_hash(w["origin"]["tokens"])
                        if w["origin"]
                        else None,
                        origin_start=w["origin"]["start"] if w["origin"] else None,
                        prior=w["history_key"],
                    )
                    for w in workers
                ],
            )
        )
        cases.append(
            dict(
                id=k,
                native=row["native"],
                actions=actions,
                tokens=tokens,
                start=start,
                length=2048,
                workers=reduced,
                primary=cohort(row) != "shared_move",
            )
        )

    for j, events in enumerate(private_rows(cpu.WORK / "clock.json.gz")):
        if any(
            (e["record"], e["turn"]) in draws and e["issue"] not in excluded
            for e in events
        ):
            await cpu.replay((j, events, draws), capture)
    assert observed == set(fresh) and {r["id"] for r in sealed} == selected
    assert len({r["id"] for r in sealed}) == len(selected) == 53
    assert (
        len({(r["target"], tuple(w["prefix"] for w in r["states"])) for r in sealed})
        == 53
    )
    assert all(len(set(e["actions"].values())) == 2 for e in sealed)
    sealed.sort(key=lambda e: (e["stratum"] == "shared_move", e["record"], e["turn"]))
    by_id = {e["id"]: e for e in cases}
    f = OUT / "panel.json"
    keep(
        f,
        dict(
            protocol=digest(PLAN),
            source=digest(src),
            populations=dict(pool),
            admitted=41148,
            issues=2311,
            all_agree=40978,
            rows=sealed,
        ),
    )
    atomic_json(
        WORK / "packet.json.gz",
        dict(cases=[by_id[r["id"]] for r in sealed], design=digest(f), tau=TAU),
    )
    atomic_json(WORK / "dispatch.json.gz", dispatch)
    print(
        "Sealed",
        len(sealed),
        "requests;",
        len(dispatch),
        "donor-eligible dispatch timing inputs",
    )


if __name__ == "__main__":
    asyncio.run(prepare())
