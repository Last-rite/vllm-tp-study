"""Analyze paired prefill times and bounded, schema-checked OpenHands continuations."""

from collections import Counter, defaultdict
from statistics import mean, median, stdev

import numpy as np
import pyarrow.parquet as pq
from jsonschema import Draft7Validator
from scipy.stats import t as student
from tokenizers import Tokenizer

from analysis.kv_openhands_final import OUT, cpu
from analysis.kv_openhands_final_job import STAGE, RECEIPT
from analysis.kv_cache_residency import read, digest
from analysis.kv_long_agent_external import keep
from analysis.kv_openhands_inputs import HASHES, TOKENIZER, WORK as RAW
from analysis.kv_scale_render import normalize
from analysis.kv_scale_tool_schema import valid
from harness.kv_four_arm_quality import tool_action, identity


def cluster_ci(sums, counts, seed):
    rng = np.random.default_rng(seed)
    v = np.array(sums)
    n = np.array(counts)
    out = []
    for _ in range(50):
        boot = rng.integers(0, len(v), (100, len(v)))
        out.extend(v[boot].sum(axis=1) / n[boot].sum(axis=1))
    return list(map(float, np.quantile(out, [0.025, 0.975])))


def paired():
    panel = read(OUT / "panel.json")
    cost = read(RECEIPT)
    cards = []
    for i in (0, 1):
        name = f"service-{i}.json"
        assert digest(OUT / name) == cost["raw"][name]
        cards.append({r["id"]: r for r in read(OUT / name)["rows"]})
    data = []
    passed = 0
    failed = []
    for e in panel["rows"]:
        picks = e["actions"]
        paths = set(picks.values())
        ds = [v[e["id"]] for v in cards]
        assert ds[0]["accepted"] == ds[1]["accepted"]
        times = []
        for card, r in enumerate(ds):
            assert set(map(int, r["ms"])) == paths
            assert set(map(int, r["controls"])) == {a // 2 for a in paths if a % 2}
            assert set(map(int, r["accepted"])) == {a for a in paths if a % 2}
            for w, z in r["controls"].items():
                exact = all(v == 0 for v in [*z["cache_max"].values(), *z["logit_max"]])
                assert z["passed"] == exact
                passed += int(exact)
                if not exact:
                    failed.append(dict(id=e["id"], card=card, worker=w, detail=z))
            assert all(len(v) == 4 and all(t > 0 for t in v) for v in r["ms"].values())
            times.append({a: median(r["ms"][str(a)]) for a in paths})
        comparisons = {}
        for arm in ("A_plus", "fallback"):
            a, b = picks[arm], picks["B"]
            maps = [
                times[(a // 2) ^ flip][a] - times[(b // 2) ^ flip][b] for flip in (0, 1)
            ]
            within = [ts[a] - ts[b] for ts in times]
            assert abs(mean(maps) - mean(within)) < 1e-9
            comparisons[arm] = dict(saving=mean(within), within=within, mappings=maps)
        data.append(
            dict(
                id=e["id"],
                repo=e["repo"],
                issue=e["issue"],
                tool=e["tool"],
                stratum=e["stratum"],
                actions=picks,
                arm_ms={name: mean(ts[a] for ts in times) for name, a in picks.items()},
                comparisons=comparisons,
                accepted=ds[0]["accepted"],
            )
        )
    keep(OUT / "numerical-controls.json", dict(passed=passed, failed=failed))
    if failed:
        raise ValueError(
            "Unqualified forced-fresh route; retain controls and analyze qualified contrast coverage separately."
        )
    primary = [r for r in data if r["stratum"] != "shared_move"]
    secondary = [r for r in data if r["stratum"] == "shared_move"]

    def stats(rows, arm):
        d = [r["comparisons"][arm] for r in rows]
        s = [v["saving"] for v in d]
        return dict(
            n=len(s),
            wins=sum(v > 0 for v in s),
            losses=sum(v < 0 for v in s),
            baseline_ms=mean(r["arm_ms"][arm] for r in rows),
            joint_ms=mean(r["arm_ms"]["B"] for r in rows),
            mean_ms=mean(s),
            median_ms=median(s),
            range_ms=[min(s), max(s)],
            within_card_means_ms=[mean(v["within"][i] for v in d) for i in (0, 1)],
            swapped_mapping_means_ms=[
                mean(v["mappings"][i] for v in d) for i in (0, 1)
            ],
        )

    def total(rows, arm):
        return sum(
            (141 / 24 if r["stratum"] == "shared_move" else 1)
            * r["comparisons"][arm]["saving"]
            for r in rows
        )

    denom = panel["admitted"]
    cov = read(cpu.PUB / "coverage.json")
    ds = read(cpu.PUB / "issue-denominators.json")
    issues = sorted(set(ds) - set(cov["excluded_issues"]))
    denom_issue = {i: ds[i].get("admitted", 0) for i in issues}
    assert sum(denom_issue.values()) == denom
    pri_issues = sorted({r["issue"] for r in primary})
    pi = [
        total([r for r in primary if r["issue"] == i], "fallback") for i in pri_issues
    ]
    pc = [sum(r["issue"] == i for r in primary) for i in pri_issues]
    pmap = dict(zip(pri_issues, pi, strict=True))
    primary_stats = stats(primary, "fallback")
    primary_stats.update(
        issue_bootstrap_ms=cluster_ci(pi, pc, 42848),
        workload_issue_bootstrap_ms=cluster_ci(
            [pmap.get(i, 0) for i in issues], list(denom_issue.values()), 42849
        ),
    )

    def leave(field, arm):
        keys = set(pri_issues if field == "issue" else [cpu.repo(i) for i in issues])
        if field == "issue":
            keys.update(r["issue"] for r in data)
        return {
            k: total([r for r in data if r[field] != k], arm)
            / (
                denom
                - sum(
                    n
                    for i, n in denom_issue.items()
                    if (i if field == "issue" else cpu.repo(i)) == k
                )
            )
            for k in sorted(keys)
        }

    weighted = {arm: total(data, arm) / denom for arm in ("A_plus", "fallback")}
    margins = (
        141
        / denom
        * student.ppf(0.975, 23)
        * stdev(r["comparisons"]["A_plus"]["saving"] for r in secondary)
        * ((1 - 24 / 141) / 24) ** 0.5
    )
    result = dict(
        rows=data,
        controls=passed,
        primary=primary_stats,
        strata={
            s: stats(
                [r for r in data if r["stratum"] == s],
                "A_plus" if s == "shared_move" else "fallback",
            )
            for s in ("stay", "other_donor", "shared_move")
        },
        all_arrival_saved_ms=weighted,
        secondary_sampling95_ms=[
            weighted["A_plus"] - margins,
            weighted["A_plus"] + margins,
        ],
        leave_one_repo_ms={arm: leave("repo", arm) for arm in weighted},
        leave_one_informative_issue_ms={arm: leave("issue", arm) for arm in weighted},
    )
    keep(OUT / "timing.json", result)


def annotation(panel):
    need = defaultdict(list)
    for r in panel:
        if r["stratum"] != "shared_move":
            need[r["record"]].append(r)
    paths = sorted(RAW.glob("*.parquet"))
    assert tuple(map(digest, paths)) == HASHES
    result = {}
    base = 0
    for path in paths:
        source = pq.ParquetFile(path)
        for g in range(source.metadata.num_row_groups):
            n = source.metadata.row_group(g).num_rows
            keys = [i for i in need if base <= i < base + n]
            if keys:
                group = source.read_row_group(
                    g, columns=["instance_id", "tools", "messages"]
                )
                for i in keys:
                    raw = group.slice(i - base, 1).to_pylist()[0]
                    messages, tools = normalize(raw)
                    db = {}
                    for t in tools:
                        f = t["function"]
                        schema = f.get(
                            "parameters", {"type": "object", "maxProperties": 0}
                        )
                        Draft7Validator.check_schema(schema)
                        db[f["name"]] = Draft7Validator(schema)
                    assistants = [m for m in messages if m["role"] == "assistant"]
                    for r in need[i]:
                        assert raw["instance_id"] == r["issue"]
                        gold = [
                            [a["function"]["name"], a["function"]["arguments"]]
                            for a in assistants[r["turn"]].get("tool_calls", [])
                        ]
                        result[r["id"]] = (db, gold)
            base += n
    assert len(result) == 29
    return result


def quality():
    panel = read(OUT / "panel.json")["rows"]
    ann = annotation(panel)
    tok = Tokenizer.from_file(str(TOKENIZER))
    costs = read(RECEIPT)
    out = {}
    for c in (0, 1):
        f = STAGE / f"quality-{c}.json"
        assert digest(f) == costs["raw"][f.name]
        out.update({r["id"]: r["outputs"] for r in read(f)["rows"]})
    assert set(out) == set(ann)
    rows = []
    for r in panel:
        k = r["id"]
        if k not in ann:
            continue
        db, gold = ann[k]
        code = dict(**r["actions"], ordinary=2 * r["native"])
        assert set(code.values()) == set(map(int, out[k]))
        arms = {}
        for name, a in code.items():
            o = out[k][str(a)]
            acts = tool_action(tok.decode(o["ids"], skip_special_tokens=False))
            assert acts == o["action"] and o["action_hash"] == (
                identity(acts) if acts else None
            )
            assert (
                (acts is not None) == (o["stop"] == "action")
                and len(o["ids"]) <= 256
                and (o["stop"] != "cap" or len(o["ids"]) == 256)
            )
            arms[name] = dict(
                stop=o["stop"],
                hash=o["action_hash"],
                tools=[x[0] for x in acts or []],
                valid=valid(db, acts),
                exact_gold=bool(gold and acts == gold),
            )
        rows.append(
            dict(
                id=k,
                issue=r["issue"],
                stratum=r["stratum"],
                arms=arms,
                gold_available=bool(gold),
                gold_valid=valid(db, gold),
            )
        )
    summary = {}
    for a in ("A_plus", "fallback", "B", "ordinary"):
        obs = [r["arms"][a] for r in rows]
        summary[a] = dict(
            parsed=sum(z["stop"] == "action" for z in obs),
            schema_valid=sum(z["valid"] for z in obs),
            stops=dict(Counter(z["stop"] for z in obs)),
            exact_gold=sum(z["exact_gold"] for z in obs),
        )

    def compare(a, b):
        pairs = [(r["arms"][a], r["arms"][b]) for r in rows]
        valid_pairs = [(x, y) for x, y in pairs if x["valid"] and y["valid"]]
        return dict(
            both_schema_valid=len(valid_pairs),
            same_tool_names=sum(x["tools"] == y["tools"] for x, y in valid_pairs),
            same_full_action=sum(x["hash"] == y["hash"] for x, y in valid_pairs),
            gained_valid=sum(not x["valid"] and y["valid"] for x, y in pairs),
            lost_valid=sum(x["valid"] and not y["valid"] for x, y in pairs),
        )

    keep(
        OUT / "quality.json",
        dict(
            rows=rows,
            summary=summary,
            gold_available=sum(r["gold_available"] for r in rows),
            gold_valid=sum(r["gold_valid"] for r in rows),
            vs_ordinary={a: compare("ordinary", a) for a in summary},
            fallback_to_joint=compare("fallback", "B"),
        ),
    )


if __name__ == "__main__":
    paired()
    quality()
