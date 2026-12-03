"""Design-weighted matched service estimates and a past-only verifier prediction diagnostic."""

from collections import defaultdict, Counter
from statistics import mean, median
import math
import numpy as np
from analysis.kv_docqa_inputs import PUB, SIZES
from analysis.kv_cache_residency import read, digest
from analysis.kv_docqa_policy import ARMS
from analysis.kv_long_agent_external import keep

PAIRS = [("A_star", "A_plus"), ("A_plus", "B"), ("B", "C"), ("A_star", "C")]


def estimate(groups, values):
    """Variance for independent simple random sampling without replacement per stratum."""
    N = sum(h for h, vs in groups)
    mu = var = 0.0
    for h, vs in groups:
        x = np.array([values(r) for r in vs], dtype=float)
        k = len(x)
        assert 0 < k <= h
        mu += h / N * x.mean()
        if k < h:
            assert k >= 2
            var += (h / N) ** 2 * (1 - k / h) * x.var(ddof=1) / k
    se = math.sqrt(var)
    return float(mu), [float(mu - 1.96 * se), float(mu + 1.96 * se)]


def history(frame):
    raw = read(PUB / "history-eval.json")["rows"]
    ans = {}
    for n in SIZES:
        obs = [r for r in raw if r["n"] == n]
        if not obs:
            continue
        by_doc = defaultdict(list)
        for r in obs:
            by_doc[frame[r["i"]]["doc"]].append(r)
        grouped = [
            (
                len(items),
                sum(
                    abs(x["truth"] - x["mean"]) - abs(x["truth"] - x["carry"])
                    for x in items
                ),
            )
            for items in by_doc.values()
        ]
        g = np.array(grouped)
        draws = np.random.default_rng(407).integers(len(g), size=(5000, len(g)))
        ci = np.quantile(g[draws, 1].sum(1) / g[draws, 0].sum(1), [0.025, 0.975])
        ans[n] = dict(
            pairs=len(obs),
            guides=len(by_doc),
            sessions=len({frame[x["i"]]["session"] for x in obs}),
            across_sessions=sum(x["cross_session"] for x in obs),
            carry_mae_fraction=mean(abs(x["truth"] - x["carry"]) for x in obs),
            past_mean_mae_fraction=mean(abs(x["truth"] - x["mean"]) for x in obs),
            cluster_ci_mae_saved_fraction=ci.tolist(),
        )
    return ans


def main():
    frame = read(PUB / "frame.json")["rows"]
    dec = read(PUB / "decisions.json")["rows"]
    panel = read(PUB / "execution.json")
    assert digest(PUB / "panel.json") == panel["candidate"]
    assert digest(PUB / "decisions.json") == read(PUB / "panel.json")["decisions"]
    receipt = read(PUB / "service-cost.json")
    assert digest(PUB / "service-raw.json") == receipt["raw"]
    cards = sorted(read(PUB / "service-raw.json")["cards"], key=lambda c: c["rank"])
    assert 1 <= len(cards) <= 2
    observed = defaultdict(list)
    for t, *device_rows in zip(
        panel["tasks"], *(c["rows"] for c in cards), strict=True
    ):
        i, n = t["i"], t["n"]
        expected = set(t["choices"].values())
        for c in device_rows:
            assert (c["i"], c["n"]) == (i, n) and set(map(int, c["ms"])) == expected
            assert all(
                len(ts) == 2 and all(math.isfinite(v) and v > 0 for v in ts)
                for ts in c["ms"].values()
            )
        maps = {a: [median(c["ms"][str(a)]) for c in device_rows] for a in expected}
        row = dict(
            i=i,
            n=n,
            choices=t["choices"],
            ms={k: mean(maps[a]) for k, a in t["choices"].items()},
            mappings={
                k: [maps[a][(a // 2) ^ swap] for swap in (0, 1)]
                if len(cards) == 2
                else []
                for k, a in t["choices"].items()
            },
            quality=[c["quality"] for c in device_rows],
            ordinary_at_choice={
                k: mean(median(c["ordinary_ms"][str(a // 2)]) for c in device_rows)
                for k, a in t["choices"].items()
            },
            same_c=[c["same_C"] for c in device_rows],
        )
        observed[t["source"], n, t["group"]].append(row)
    summary = {}
    for src in sorted({r["source"] for r in frame}):
        source_frame = [r for r in frame if r["source"] == src]
        for n in SIZES:
            rows = [r for r in dec if r["source"] == src and r["n"] == n]
            strata = Counter(r["group"] for r in rows)
            groups = [(h, observed[src, n, k]) for k, h in strata.items()]
            N = len(rows)
            assert all(
                [h, len(observed[src, n, k])] == panel["strata"][f"{src}/{n}/{k}"]
                for k, h in strata.items()
            )
            sampled = [r for _, vs in groups for r in vs]
            ctrl = [
                v["forced_fresh"]
                for r in sampled
                for v in r["quality"][0].values()
                if v["forced_fresh"] is not None
            ]
            quality = [v["same"] for r in sampled for v in r["quality"][0].values()]
            mismatched_cards = (
                None
                if len(cards) == 1
                else sum(
                    a["same"] != r["quality"][1][w]["same"]
                    for r in sampled
                    for w, a in r["quality"][0].items()
                )
            )
            arms = {k: estimate(groups, lambda r: r["ms"][k])[0] for k in ARMS}
            pair = {}
            for a, b in PAIRS:
                eff, ci = estimate(groups, lambda r: r["ms"][a] - r["ms"][b])
                pair[b + "_vs_" + a] = dict(
                    changed=sum(r["choices"][a] != r["choices"][b] for r in rows),
                    saved_ms=eff,
                    frame_sampling_ci_ms=ci,
                    percent=100 * eff / arms[a],
                    by_mapping_saved_ms=[
                        estimate(
                            groups, lambda r: r["mappings"][a][j] - r["mappings"][b][j]
                        )[0]
                        for j in (range(2) if len(cards) == 2 else [])
                    ],
                )
            # All history disagreements were timed, so their exact matched differences
            # and the structural zeros recover the full frame, including its clusters.
            index = {x["i"]: x for x in sampled}
            clusters = defaultdict(list)
            switched = []
            for r in rows:
                delta = 0.0
                if r["choices"]["B"] != r["choices"]["C"]:
                    x = index[r["i"]]
                    delta = x["ms"]["B"] - x["ms"]["C"]
                    switched.append(
                        (
                            r["i"],
                            delta,
                            x["same_c"][0]["B"],
                            r["choices"]["B"] // 2 == r["choices"]["C"] // 2,
                        )
                    )
                clusters[frame[r["i"]]["doc"]].append(delta)
            g = np.array([(len(v), sum(v)) for v in clusters.values()])
            if switched:
                draws = np.random.default_rng(909).integers(len(g), size=(5000, len(g)))
                intervals = np.quantile(
                    g[draws, 1].sum(1) / g[draws, 0].sum(1), [0.025, 0.975]
                ).tolist()
            else:
                intervals = [0.0, 0.0]
            pair["C_vs_B"].update(
                guide_bootstrap_ci_ms=intervals,
                changed_guides=len({frame[i]["doc"] for i, _, _, _ in switched}),
                changed_sessions=len({frame[i]["session"] for i, _, _, _ in switched}),
                mean_on_changed_ms=mean(x[1] for x in switched) if switched else None,
                faster_on_changed=sum(x[1] > 0 for x in switched),
                slower_on_changed=sum(x[1] < 0 for x in switched),
                same_next_token_on_changed=sum(x[2] for x in switched),
                same_worker_on_changed=sum(x[3] for x in switched),
            )
            assert (
                abs(
                    sum(sum(v) for v in clusters.values()) / N
                    - pair["C_vs_B"]["saved_ms"]
                )
                < 1.0e-8
            )
            changed = {i: d for i, d, *_ in switched}
            bands = {}
            for lo, hi in [(0, 512), (512, 1024), (1024, 2048), (2048, 12289)]:
                ids = [r["i"] for r in rows if lo <= frame[r["i"]]["length"] < hi]
                b = [changed[i] for i in ids if i in changed]
                if ids:
                    bands[f"{lo}-{hi - 1}"] = dict(
                        requests=len(ids),
                        changed=len(b),
                        mean_saved_ms=sum(b) / len(ids),
                        mean_on_changed_ms=mean(b) if b else None,
                    )
            pair["C_vs_B"]["length_bands"] = bands
            summary[f"{src}/{n}"] = dict(
                requests=N,
                sampled=len(sampled),
                prompt_median=median(r["length"] for r in source_frame),
                eligible=sum(r["sizes"][str(n)]["eligible"] for r in source_frame),
                opportunity=sum(
                    any(o is not None for o, _ in r["sizes"][str(n)]["workers"])
                    for r in source_frame
                ),
                two_histories=sum(
                    all(p is not None for _, p in r["sizes"][str(n)]["workers"])
                    for r in source_frame
                ),
                verified={a: sum(r["choices"][a] % 2 for r in rows) for a in ARMS},
                mean_ms=arms,
                saved_vs_same_worker_ordinary_ms={
                    a: estimate(
                        groups, lambda r: r["ordinary_at_choice"][a] - r["ms"][a]
                    )
                    for a in ARMS
                },
                sampled_first_token_equal_to_C={
                    a: sum(r["same_c"][0][a] for r in sampled) for a in ARMS
                },
                comparisons=pair,
                forced_fresh=[sum(ctrl), len(ctrl)],
                next_token_matches_ordinary_same_split=[sum(quality), len(quality)],
                cards_differ_on_quality=mismatched_cards,
            )
    obs = read(PUB / "past-raw.json")["cards"]
    ck = [r["control"] for c in obs for r in c["rows"] if "control" in r]
    keep(
        PUB / "results.json",
        dict(
            frame=digest(PUB / "frame.json"),
            panel=digest(PUB / "execution.json"),
            service=receipt["raw"],
            summary=summary,
            history=history(frame),
            prior_controls=[sum(ck), len(ck)],
            complete_service_devices=[c["uuid"] for c in cards],
            su=sum(read(PUB / (k + "-cost.json"))["su"] for k in ["past", "service"]),
        ),
    )


if __name__ == "__main__":
    main()
