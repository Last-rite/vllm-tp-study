"""Design-weighted service estimates and checks for the ContractNLI four-way replay."""

from collections import Counter, defaultdict
from math import isfinite
from statistics import mean, median
from analysis.kv_cache_residency import digest, read
from analysis.kv_contract_four_arm import PUB, SIZES
from analysis.kv_docqa_policy import ARMS
from analysis.kv_docqa_report import estimate
from analysis.kv_long_agent_external import keep
from analysis.kv_overnight_screen import private_rows

PAIRS = (
    ("A_star", "A_plus"),
    ("A_plus", "B"),
    ("B", "C"),
    ("A_plus", "C"),
    ("A_star", "C"),
)


def report():
    panel = read(PUB / "service-panel.json")
    assert panel["decisions"] == digest(PUB / "decisions.json.gz") and panel[
        "past"
    ] == digest(PUB / "past-raw.json")
    decisions = private_rows(PUB / "decisions.json.gz")
    frame = private_rows(PUB / "request-index.json.gz")
    raw = sorted(read(PUB / "service-raw.json")["cards"], key=lambda c: c["rank"])
    assert len(raw) == 2 and raw[0]["uuid"] != raw[1]["uuid"]
    observed = defaultdict(list)
    slices = {}
    ordinary_control = {}
    for t, card0, card1 in zip(
        panel["tasks"], raw[0]["rows"], raw[1]["rows"], strict=True
    ):
        acts = t["choices"]
        cards = (card0, card1)
        for c in cards:
            assert (c["i"], c["n"]) == (t["i"], t["n"])
            assert set(map(int, c["ms"])) == set(acts.values())
            assert all(
                len(x) == 2 and all(isfinite(v) and v > 0 for v in x)
                for x in c["ms"].values()
            )
        ms = {a: mean(median(c["ms"][str(v)]) for c in cards) for a, v in acts.items()}
        physical = [
            {a: median(cards[(v // 2) ^ swap]["ms"][str(v)]) for a, v in acts.items()}
            for swap in (0, 1)
        ]
        assert cards[0]["quality"].keys() == cards[1]["quality"].keys()
        accepted = [
            (cards[0]["quality"][w]["accepted"], cards[1]["quality"][w]["accepted"])
            for w in cards[0]["quality"]
        ]
        assert all(0 <= v <= t["n"] for pair in accepted for v in pair)
        quality = [v for c in cards for v in c["quality"].values()]
        ctrls = [v["forced_fresh"] for v in quality if v["forced_fresh"] is not None]
        ordinary = {
            a: mean(median(c["ordinary_ms"][str(v // 2)]) for c in cards)
            for a, v in acts.items()
        }
        row = dict(
            i=t["i"],
            choices=acts,
            ms=ms,
            physical=physical,
            ctrl=ctrls,
            accepted=accepted,
            greedy=[v["same"] for v in quality],
            agree=[c["same_C"] for c in cards],
            ordinary=ordinary,
        )
        observed[t["n"], t["group"]].append(row)
    for n in SIZES:
        arr = [r for r in decisions if r["n"] == n]
        strata = Counter(r["group"] for r in arr)
        assert len(arr) == len(frame)
        groups = [(h, observed[n, g]) for g, h in strata.items()]
        for g, h in strata.items():
            assert panel["strata"][f"{n}/{g}"] == [h, len(observed[n, g])]
        sampled = [r for _, rs in groups for r in rs]
        arms = {a: estimate(groups, lambda r: r["ms"][a])[0] for a in ARMS}

        def changed(a, b):
            return [t for t in arr if t["choices"][a] != t["choices"][b]]

        effects = {}
        for a, b in PAIRS:
            eff, ci = estimate(groups, lambda r: r["ms"][a] - r["ms"][b])
            sw = changed(a, b)
            effects[f"{a}_to_{b}"] = dict(
                saved_ms=eff,
                percent=100 * eff / arms[a],
                sampling95_ms=ci,
                changes=len(sw),
                documents=len({frame[t["i"]]["doc"] for t in sw}),
                by_physical_mapping=[
                    estimate(
                        groups, lambda r: r["physical"][k][a] - r["physical"][k][b]
                    )[0]
                    for k in (0, 1)
                ],
            )
        quality = {
            a: estimate(groups, lambda r: mean(int(q[a]) for q in r["agree"]))[0]
            for a in ARMS
        }
        ctrl = [v for r in sampled for v in r["ctrl"]]
        greedy = [v for r in sampled for v in r["greedy"]]
        history_sw = changed("B", "C")
        history_sample = [
            r
            for (span, g), rs in observed.items()
            if span == n and g.split("-")[0][-1] == "1"
            for r in rs
        ]
        splits = Counter(
            (t["choices"]["B"] % 2, t["choices"]["C"] % 2) for t in history_sw
        )
        same_split = {
            a: estimate(groups, lambda r: r["ordinary"][a] - r["ms"][a])[0]
            for a in ARMS
        }
        details = {}
        for left, right in (("A_plus", "B"), ("B", "C")):

            def mode_pair(a):
                x, y = a[left], a[right]
                return (x % 2, y % 2) if x != y else None

            populations = Counter(mode_pair(r["choices"]) for r in arr)
            for pair, count in populations.items():
                if pair is None:
                    continue
                panel_rows = [r for r in sampled if mode_pair(r["choices"]) == pair]
                eff, interval = estimate(
                    groups,
                    lambda r: (
                        (r["ms"][left] - r["ms"][right])
                        if mode_pair(r["choices"]) == pair
                        else 0.0
                    ),
                )
                details[f"{left}_to_{right}/{pair[0]}_to_{pair[1]}"] = dict(
                    changed=count,
                    sampled=len(panel_rows),
                    wins=sum(r["ms"][left] > r["ms"][right] for r in panel_rows),
                    contribution_ms_per_arrival=eff,
                    conditional_saved_ms=eff * len(arr) / count,
                    conditional_sampling95_ms=[v * len(arr) / count for v in interval],
                )
        native_ordinary = estimate(groups, lambda r: r["ordinary"]["A_plus"])[0]
        vs_c, interval = estimate(
            groups, lambda r: r["ordinary"]["A_plus"] - r["ms"]["C"]
        )
        ordinary_control[str(n)] = dict(
            ordinary_on_dynamo_ms=native_ordinary,
            C_ms=arms["C"],
            saved_ms=vs_c,
            saved_percent=vs_c / native_ordinary * 100,
            sampling95_ms=interval,
        )
        slices[str(n)] = dict(
            requests=len(arr),
            sampled=len(sampled),
            sampled_documents=len({frame[t["i"]]["doc"] for t in sampled}),
            strata=dict(strata),
            arms=arms,
            verifier_selections={
                a: sum(r["choices"][a] % 2 for r in arr) for a in ARMS
            },
            effects=effects,
            mechanism=details,
            history_switch_modes={str(k): v for k, v in splits.items()},
            sampled_history=len(history_sample),
            sampled_history_wins=sum(
                r["ms"]["B"] > r["ms"]["C"] for r in history_sample
            ),
            first_token_agreement_with_C=quality,
            cross_card_accepted_count_mismatches=sum(
                x != y for r in sampled for x, y in r["accepted"]
            ),
            forced_fresh_passed=sum(ctrl),
            forced_fresh_total=len(ctrl),
            same_worker_top_equal=sum(greedy),
            same_worker_top_total=len(greedy),
            saved_vs_same_split_ordinary_ms=same_split,
        )
    result = dict(
        by_span=slices,
        measured_priors=len(read(PUB / "past-panel.json")["tasks"]),
        estimated_su=sum(
            read(PUB / (s + "-cost.json"))["su"] for s in ("past", "service")
        ),
        panel=digest(PUB / "service-panel.json"),
        raw=digest(PUB / "service-raw.json"),
    )
    keep(PUB / "results.json", result)
    keep(PUB / "ordinary-control.json", ordinary_control)
    import json

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    report()
