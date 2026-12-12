"""Audit the released results using just the Python standard library. Run from repo root."""

from collections import Counter, defaultdict
from hashlib import sha256
import gzip
import json
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
TRACE = ROOT / "dad-rebuttal/inputs/trace.jsonl.gz"
DB = ROOT / "results/kv/openhands_fresh_cpu"


def load(p):
    with gzip.open(p, "rt") if p.suffix == ".gz" else p.open() as f:
        return json.load(f)


def main():
    archived = {
        (r["record"], r["turn"]): r for r in load(DB / "donor-decisions.json.gz")
    }
    excluded = set(load(DB / "coverage.json")["excluded_issues"])
    evidence = HERE / "results"
    expected = load(evidence / "main/summary.json")
    by_group = []
    totals = defaultdict(Counter)
    shared = Counter()
    protected = []
    with gzip.open(TRACE, "rt") as f:
        for line in f:
            group = json.loads(line)
            ids = {}
            for row, event in zip(group["clock"], group["events"], strict=True):
                if event is None or row["issue"] in excluded:
                    continue
                rid = row["record"], row["turn"]
                ids[rid] = event
                if rid not in archived:
                    continue
                a = archived[rid]
                donors = [j for j, hit in enumerate(a["donors"]) if hit]
                native = a["native"]
                joint = next(v["B"] for v in a["options"] if v["native"] == native)
                # With a single segment, idle homes and equal token affinity, worker order breaks ties.
                home = donors[0]
                p = a["prefixes"]
                sole_remote = native not in donors
                uncovered = p[native] <= event[2][2]
                if sole_remote and joint // 2 == native:
                    protected.append((row["issue"], max(p) - p[home]))
                shared.update(
                    dict(
                        donor_turns=1,
                        sole_donor=int(len(donors) == 1),
                        joint_moves=int(joint // 2 != native),
                        nebula_moves=int(home != native),
                        joint_verified=joint % 2,
                        nebula_planned_remote=0,
                        different_home=int(home != joint // 2),
                        joint_prefix_forgone=max(p) - p[joint // 2],
                        nebula_prefix_forgone=max(p) - p[home],
                        fixed_native_remote=int(sole_remote),
                        fixed_native_whole_uncovered=int(sole_remote and uncovered),
                        remote_sole=int(sole_remote),
                        joint_stays_remote_sole=int(
                            sole_remote and joint // 2 == native
                        ),
                        joint_stays_remote_sole_whole_uncovered=int(
                            sole_remote and joint // 2 == native and uncovered
                        ),
                        joint_stays_protected_tokens=(max(p) - p[home])
                        if sole_remote and joint // 2 == native
                        else 0,
                    )
                )
            by_group.append(ids)
    shared["fixed_native_planned_dense_kv_bytes"] = (
        shared["fixed_native_remote"] * 2048 * 36 * 8 * 128 * 2 * 2
    )
    assert dict(shared) == expected["frozen"]
    assert expected["trace_sha256"] == sha256(TRACE.read_bytes()).hexdigest()
    assert len(set(issue for issue, _ in protected)) == 23
    assert median(loss for _, loss in protected) == 3360
    artifacts = sorted(evidence.glob("*/summary.json"))
    assert {a.parent.name for a in artifacts} == {"fast", "slow", "reverse", "main"}
    for artifact in artifacts:
        summary = load(artifact)
        raw = artifact.with_name("decisions.jsonl.gz")
        assert sha256(raw.read_bytes()).hexdigest() == summary["audit_sha256"]
        assert summary["frozen"] == dict(shared)
        seen = set()
        totals.clear()
        pairs = defaultdict(Counter)
        previous_group = None
        references = {}
        with gzip.open(raw, "rt") as stream:
            for line in stream:
                batch = json.loads(line)
                g, a = batch["group"], batch["arm"]
                assert (g, a) not in seen
                seen.add((g, a))
                if previous_group != g:
                    references.clear()
                    previous_group = g
                group = by_group[g]
                rids = []
                actions = []
                for values in batch["rows"]:
                    d = dict(zip(summary["audit_fields"], values, strict=True))
                    rid = d["record"], d["turn"]
                    rids.append(rid)
                    length, _, span = group[rid]
                    w = d["home"]
                    n = d["native"]
                    src = d["source"]
                    p = [d["first_prefix"], d["second_prefix"]]
                    loss = max(p) - p[w]
                    hit = d["directory_mask"] != 0
                    transfer = int(src >= 0 and src != w)
                    assert (
                        p[n] == max(p)
                        and d["selected_prefix"] == p[w]
                        and d["prefix_forgone"] == loss
                    )
                    assert (
                        d["transfer_tokens"] == 2048 * transfer
                        and d["done"] - d["tick"] >= summary["ticks"]
                    )
                    assert (src != -1) == bool(d["reused"])
                    assert not d["reused"] or d["directory_mask"] & (1 << src)
                    actions.append((w, p[w], d["reused"]))
                    totals[a].update(
                        dict(
                            turns=1,
                            prompt_tokens=length,
                            marked=int(span is not None),
                            eligible_turns=int(bool(d["eligible_mask"])),
                            directory_hits=int(hit),
                            reuse=d["reused"],
                            moves=int(w != n),
                            moves_on_miss=int(w != n and not hit),
                            positive_loss=int(loss > 0),
                            prefix_forgone=loss,
                            selected_prefix=p[w],
                            loss_on_directory_miss=loss if not hit else 0,
                            loss_on_directory_hit=loss if hit else 0,
                            transfer_events=transfer,
                            transfer_tokens=transfer * 2048,
                            planned_dense_kv_bytes=transfer
                            * 2048
                            * 36
                            * 8
                            * 128
                            * 2
                            * 2,
                            limited=d["limited"],
                        )
                    )
                assert rids == sorted(group)
                if a in ("joint", "joint_publish_all"):
                    references[a] = actions
                reference = references[
                    "joint_publish_all" if a == "matched_publish_all" else "joint"
                ]
                fields = [
                    "different_home",
                    "different_selected_prefix",
                    "different_reuse",
                ]
                for j, name in enumerate(fields):
                    pairs[a][name] += sum(
                        x[j] != y[j] for x, y in zip(actions, reference, strict=True)
                    )
        assert seen == {(g, a) for g in range(len(by_group)) for a in summary["arms"]}
        assert dict(totals) == summary["arms"] and dict(pairs) == summary["paired"]
        assert all(row["turns"] == 41148 for row in totals.values())
        print(
            f"{artifact.parent.name}: {len(by_group)} groups, {len(totals)} arms, 41148 identical scored IDs per arm; aggregates verified."
        )
    print(
        "Frozen cohort: 310 donor turns, upstream and archived Joint counts independently reconstructed."
    )


if __name__ == "__main__":
    main()
