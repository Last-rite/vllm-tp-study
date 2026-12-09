"""E4 CPU report: per-setting counts, row-level changes against the submitted 2,048 / 32,768 setting,
retention of the timed OpenHands-final panel snapshots, and the common-geometry set for the
span crossover (donor-eligible at every span with the same start, donor origin and prefixes).

  python3 -m analysis.rebuttal_e4_report
"""
import json
from pathlib import Path

from analysis.kv_cache_residency import read
from analysis.kv_overnight_screen import atomic_json, private_rows
from analysis.rebuttal_e4_sweep import PUB, SETTINGS, SPANS, WORK, arms, name

BASE = (2048, 32768, 32768, None)


def load(s):
    rows = private_rows(WORK / f"rows-{name(s)}.json.gz")
    return {(r["record"], r["turn"]): r for r in rows}


def main():
    base = load(BASE)
    for r in base.values():
        r["arms"] = arms(r, 2048)
    panel = read(Path("results/kv/openhands_final/panel.json"))["rows"]
    ids = [tuple(map(int, p["id"].split("/"))) if "/" in str(p["id"]) else None for p in panel]
    out = dict(settings={}, changes={}, panel_retention={})
    for s in SETTINGS:
        n = name(s)
        out["settings"][n] = read(PUB / f"screen-{n}.json")
        cur = load(s)
        for r in cur.values():
            r["arms"] = arms(r, s[0])
        new = set(cur) - set(base)
        lost = set(base) - set(cur)
        both = set(cur) & set(base)
        g = lambda r: (r["prefixes"], r["start"], [o and o[1] for o in r["origins"]],  # noqa: E731
                       [o and o[0] for o in r["origins"]] if s[0] == 2048 else None)
        geom = {k for k in both if g(cur[k]) != g(base[k])}
        act = {k for k in both if cur[k]["arms"] != base[k]["arms"]}
        dis = lambda rows, k: rows[k]["arms"]["Joint"] != rows[k]["arms"]["Local"]  # noqa: E731
        out["changes"][n] = dict(
            new_donor_rows=len(new), lost_donor_rows=len(lost), changed_geometry=len(geom),
            changed_actions=len(act),
            joint_local_new=sum(dis(cur, k) for k in new), joint_local_lost=sum(dis(base, k) for k in lost),
            joint_local_flipped=sum(dis(cur, k) != dis(base, k) for k in both),
            changed_geometry_keys=sorted(geom), changed_geometry_joint_local=sum(dis(cur, k) for k in geom))
        if s[0] == 2048:
            kept = [k for k in ids if k in base]
            out["panel_retention"][n] = dict(
                panel_rows_matched=len(kept),
                still_donor=sum(k in cur for k in kept),
                same_geometry=sum(k in cur and k not in geom for k in kept),
                same_actions=sum(k in cur and k not in geom and k not in act for k in kept))
    spans = {S: load((S, 32768, 32768, None)) for S in SPANS}
    common = set.intersection(*(set(v) for v in spans.values()))
    same = [k for k in common
            if len({json.dumps([spans[S][k]["prefixes"], spans[S][k]["start"],
                                [o and o[1] for o in spans[S][k]["origins"]]]) for S in SPANS}) == 1]
    out["span_crossover_common"] = dict(eligible_all_spans=len(common), same_geometry=len(same),
                                        issues=len({spans[2048][k]["issue"] for k in same}),
                                        keys=sorted(same))
    atomic_json(PUB / "report.json", out)
    print(json.dumps({k: v for k, v in out.items() if k != "span_crossover_common"}, indent=1))
    print({k: v for k, v in out["span_crossover_common"].items() if k != "keys"})


if __name__ == "__main__":
    main()
