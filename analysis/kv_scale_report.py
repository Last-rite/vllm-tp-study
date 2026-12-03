"""Verify paired mappings, preserve unchanged issues, and audit full tool outputs separately."""

from collections import Counter, defaultdict
from statistics import median, mean
import math
import numpy as np
from tokenizers import Tokenizer
from analysis.kv_cache_residency import digest, read
from analysis.kv_scale_frame import PUB, WORK
from analysis.kv_openhands_inputs import TOKENIZER
from analysis.kv_long_agent_external import keep
from harness.kv_four_arm_quality import tool_action, identity

PAIRS = (
    ("A_star", "A_plus"),
    ("A_plus", "B"),
    ("B", "C"),
    ("A_star", "C"),
    ("A_plus", "C"),
)


def armstats(sample, before, after):
    x = np.array([r["ms"][before] for r in sample])
    y = np.array([r["ms"][after] for r in sample])
    delta = x - y
    repos = sorted({r["repo"] for r in sample})
    ix = np.random.default_rng(20261204).integers(len(x), size=(16000, len(x)))
    means = delta[ix].mean(axis=1)
    pct = 100 * delta[ix].sum(axis=1) / x[ix].sum(axis=1)
    return dict(
        issues=len(x),
        changed=sum(r["acts"][before] != r["acts"][after] for r in sample),
        faster=int(sum(delta > 0)),
        slower=int(sum(delta < 0)),
        mean_before_ms=float(x.mean()),
        mean_after_ms=float(y.mean()),
        saved_ms=float(delta.mean()),
        percent=float(100 * delta.sum() / x.sum()),
        issue_bootstrap_ms=np.quantile(means, [0.025, 0.975]).tolist(),
        issue_bootstrap_percent=np.quantile(pct, [0.025, 0.975]).tolist(),
        leave_one_repo_out_ms={
            repo: mean(
                r["ms"][before] - r["ms"][after] for r in sample if r["repo"] != repo
            )
            for repo in repos
            if any(r["repo"] != repo for r in sample)
        },
        by_mapping_mean_ms=[
            mean(r["mappings"][before][j] - r["mappings"][after][j] for r in sample)
            for j in (0, 1)
        ],
    )


def service():
    s = read(PUB / "decisions.json")
    raw = read(PUB / "service-raw.json")
    assert (
        digest(PUB / "service-raw.json") == read(PUB / "service-accounting.json")["raw"]
    )
    assert all(c["design"] == digest(PUB / "decisions.json") for c in raw["cards"])
    cards = [c["rows"] for c in raw["cards"]]
    assert all([r["id"] for r in c] == [r["id"] for r in s["rows"]] for c in cards)
    rows = []
    passed = failed = 0
    for i, d in enumerate(s["rows"]):
        chosen = d["actions"]
        maps = {a: [] for a in chosen}
        bad = set()
        evidence = []
        for card in (0, 1):
            r = cards[card][i]
            assert set(map(int, r["ms"])) == set(chosen.values())
            assert set(map(int, r["controls"])) == {
                a // 2 for a in chosen.values() if a % 2
            }
            for a, x in r["ms"].items():
                assert len(x) == 4 and all(math.isfinite(v) and v > 0 for v in x)
            for w, chk in r["controls"].items():
                if "logit_max" in chk:
                    assert chk["passed"] == all(
                        v == 0 for v in [*chk["logit_max"], *chk["cache_max"].values()]
                    )
                if chk["passed"]:
                    passed += 1
                else:
                    failed += 1
                    bad.add(int(w) * 2 + 1)
                    evidence.append(dict(card=card, worker=w, control=chk))
        for name, a in chosen.items():
            for flip in (0, 1):
                card = (a // 2) ^ flip
                maps[name].append(median(cards[card][i]["ms"][str(a)]))
        rows.append(
            dict(
                id=d["id"],
                repo=d["id"].rsplit("-", 1)[0],
                acts=chosen,
                ms={k: mean(v) for k, v in maps.items()},
                mappings=maps,
                unqualified=sorted(bad),
                failures=evidence,
            )
        )
    comparison = {}
    for first, second in PAIRS:
        resolved = [
            r
            for r in rows
            if not (set(r["unqualified"]) & {r["acts"][first], r["acts"][second]})
        ]
        key = f"{second}_vs_{first}"
        comparison[key] = armstats(resolved, first, second) if resolved else {}
        comparison[key]["unresolved"] = [r["id"] for r in rows if r not in resolved]
    keep(
        PUB / "service-results.json",
        dict(
            service=digest(PUB / "service-raw.json"),
            controls=[passed, failed],
            rows=rows,
            comparisons=comparison,
        ),
    )


def quality():
    dest = WORK / "quality/result.json"
    acc = read(PUB / "quality-accounting.json")
    assert digest(dest) == acc["raw"]
    data = read(dest)
    s = read(PUB / "decisions.json")
    snaps = {r["id"]: r for r in read(PUB / "snapshots.json")["rows"]}
    outputs = {}
    tok = Tokenizer.from_file(str(TOKENIZER))
    for c in data["cards"]:
        assert c["design"] == digest(PUB / "decisions.json") and c["job"] == acc["job"]
        assert [r["id"] for r in c["rows"]] == [
            r["id"] for i, r in enumerate(s["rows"]) if i % 2 == c["card"]
        ]
        for r in c["rows"]:
            assert r["id"] not in outputs
            outputs[r["id"]] = r["outputs"]
    rows = []
    for d in s["rows"]:
        i = d["id"]
        rs = outputs[i]
        assert set(map(int, rs)) == set(d["actions"].values()) | {2 * d["native"]}
        local = {}
        for key, r in rs.items():
            result = tool_action(tok.decode(r["ids"], skip_special_tokens=False))
            assert result == r["action"] and r["action_hash"] == (
                identity(result) if result else None
            )
            assert (result is not None) == (r["stop"] == "action")
            assert len(r["ids"]) <= 256 and (r["stop"] != "cap" or len(r["ids"]) == 256)
            local[key] = dict(
                stop=r["stop"],
                tokens=len(r["ids"]),
                action=r["action_hash"],
                valid=result is not None,
                tools=[a[0] for a in result or []],
                recorded=r["action_hash"] == snaps[i]["gold"]
                if snaps[i]["gold"]
                else None,
            )
        rows.append(
            dict(
                id=i,
                routes=local,
                choices=dict(**d["actions"], ordinary=2 * d["native"]),
            )
        )
    summary = {}
    for arm in rows[0]["choices"]:
        obs = [r["routes"][str(r["choices"][arm])] for r in rows]
        ref = [r["routes"][str(r["choices"]["ordinary"])] for r in rows]
        together = [(a, b) for a, b in zip(obs, ref) if a["valid"] and b["valid"]]
        summary[arm] = dict(
            total=len(obs),
            parsed=sum(a["valid"] for a in obs),
            caps=sum(a["stop"] == "cap" for a in obs),
            exact_recorded=sum(a["recorded"] is True for a in obs),
            available_recorded=sum(a["recorded"] is not None for a in obs),
            both_parsed=len(together),
            same_ordinary=sum(a["action"] == b["action"] for a, b in together),
            same_tool_names=sum(a["tools"] == b["tools"] for a, b in together),
        )
    pairs = {}
    for a, b in PAIRS:
        ra = [r["routes"][str(r["choices"][a])] for r in rows]
        rb = [r["routes"][str(r["choices"][b])] for r in rows]
        pairs[f"{b}_vs_{a}"] = dict(
            new_parse=sum(y["valid"] and not x["valid"] for x, y in zip(ra, rb)),
            lost_parse=sum(x["valid"] and not y["valid"] for x, y in zip(ra, rb)),
            different_complete=sum(
                x["valid"] and y["valid"] and x["action"] != y["action"]
                for x, y in zip(ra, rb)
            ),
        )
    keep(
        PUB / "quality-results.json",
        dict(raw=acc["raw"], summary=summary, pairs=pairs, rows=rows),
    )


if __name__ == "__main__":
    import sys

    {"service": service, "quality": quality}[sys.argv[1]]()
