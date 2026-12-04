"""Separate recurrence dose, paper length and cache size without using any verifier outcome."""

from collections import Counter
from analysis.kv_cache_residency import Event
from analysis.kv_joint_finish import options
from analysis.kv_overnight_screen import atomic_json, fingerprint
from analysis.kv_recurrence_replay import Cluster, PRIMARY, order_and_clock
from analysis.kv_shared_papers import OUT, SEEDS, corpus, table


def cold(e, ix):
    count = len(e.blocks)
    # Ordinary prefix IDs in the real table are positive. A negative ID cannot
    # match a real block or a block in a different cold prompt of this length.
    return Event(
        e.task,
        "modeled cold filler",
        e.length,
        tuple(-1 - ix * count - i for i in range(count)),
        f"cold-prompt-{ix}",
        f"cold-unit-{ix}",
        e.size,
        True,
    )


def run(tracks, width, seed, dose, capacity):
    order, ts = order_and_clock(tracks, width, seed)
    c = Cluster(PRIMARY)
    for w in c.workers:
        w.origins.limit = capacity
        w.prefix.limit = capacity // 16
    repeats = sorted(
        (fingerprint("qasper-dose-v1", seed, tracks[i]["unit"], j), ix)
        for ix, (i, j) in enumerate(order)
        if j
    )
    chosen = {ix for _, ix in repeats[: round(len(repeats) * dose / 100)]}
    counts = Counter(
        arrivals=len(order), ordinary=0, eligible=0, dual=0, repeats_kept=len(chosen)
    )
    families = set()
    for ix, ((i, j), t) in enumerate(zip(order, ts, strict=True)):
        e = tracks[i]["ids"][j]
        if j and ix not in chosen:
            e = cold(e, ix)
        ds, _, pre, _ = options(c, e, ix, t)
        if max(pre):
            counts["ordinary"] += 1
        elif any(ds):
            counts["eligible"] += 1
            families.add(e.task)
            counts["dual"] += bool(all(ds) and ds[0]["origin"] != ds[1]["origin"])
        c.dispatch(e, ix, t)
    return dict(
        counts,
        eligible_papers=len(families),
        paper_count=len(tracks),
        seed=seed,
        width=width,
        dose=dose,
        capacity_tokens=capacity,
    )


def main():
    sources, _, sep, cue = corpus()
    train = sources["train"]
    full = table(train, 4096, "question-first", sep, cue)
    dose = [run(full, 16, s, d, 32768) for s in SEEDS for d in (0, 25, 50, 75, 100)]
    sub = [p for p in train if len(p["body"]) >= 8192]
    size = []
    for N, cap in [(4096, 32768), (8192, 32768), (8192, 65536)]:
        tracks = table(sub, N, "question-first", sep, cue)
        size.extend(
            dict(N=N, **run(tracks, w, s, 100, cap)) for w in (4, 16, 64) for s in SEEDS
        )
    assert all(x["eligible"] == 0 for x in dose if x["dose"] == 0)
    from analysis.kv_cache_residency import read

    cen = read(OUT / "census.json")["results"]
    for x in dose:
        if x["dose"] == 100:
            orig = next(
                r
                for r in cen
                if r["N"] == 4096
                and r["split"] == "train"
                and r["width"] == 16
                and r["layout"] == "question-first"
            )
            c = next(c for c in orig["cells"] if c["seed"] == x["seed"])
            assert (x["eligible"], x["dual"]) == (c["any_prior"], c["dual_prior"])
    atomic_json(
        OUT / "workload-conditions.json",
        dict(followup_dose=dose, matched_long_papers=size),
    )


if __name__ == "__main__":
    main()
