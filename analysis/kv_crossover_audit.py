"""Verify denominators, distinct subjects, chronology, and the role separation of the H100 packet."""

from collections import Counter
from analysis.kv_cache_residency import read, digest, BLOCK
from analysis.kv_overnight_screen import private_rows, atomic_json
from analysis.kv_crossover_screen import SELECTED, FRAME, PRIOR, settings
from analysis.kv_crossover_sources import SOURCE, STREAM, OUT
from analysis.kv_crossover_measure import audit_inputs
from analysis.kv_recurrence_inputs import token_hash


def main():
    sources = read(SOURCE)
    jobs = sources["rows"]
    tags = {x["tag"] for x in jobs}
    previous = set(sources["excluded_segments"])
    assert len(tags) == len(jobs) == 24 and not tags & previous
    assert set(Counter(x["shard"] for x in jobs).values()) == {2}
    f = private_rows(FRAME)
    spec = read(PRIOR)
    assert spec["frame"] == digest(FRAME)
    banned, hashes, units, *_ = settings()
    assert not {r["repo"] for r in f["natural"] + f["controls"]} & banned
    rs = spec["cases"]
    by = {
        k: {r["repo"] for r in rs if r["panel"] == k}
        for k in ("natural", "stable", "switched")
    }
    assert by["stable"] == by["switched"] and not by["natural"] & by["stable"]
    focals = {r["target"] for r in rs}
    early = {h for r in spec["rows"] for h in (r["origin"], r["last"])}
    assert not focals & early and not (focals | early) & hashes
    templates = {r["repo"]: r for r in spec["control_templates"]}
    n = 0
    for tag in {r["tag"] for r in rs}:
        packet = private_rows(STREAM / (tag + ".json.gz"))
        v = private_rows(SELECTED / (tag + ".json.gz"))["views"]
        for r in [r for r in rs if r["tag"] == tag]:

            def source_record(ix):
                return packet["records"][packet["orders"]["8"][ix]]

            tgt = source_record(r["ordinal"])
            assert (
                tgt[4] == r["unit"]
                and r["unit"] not in units
                and tgt[0].rsplit("-", 1)[0] == r["repo"]
            )
            z = v[r["target"]]
            assert token_hash(z["tokens"]) == r["target"] and len(z["tokens"]) == 4096
            for w, d in enumerate(r["ds"]):
                assert d["origin_ix"] < d["prior_ix"] < r["ordinal"]
                source = source_record(d["origin_ix"])
                prior = source_record(d["prior_ix"])
                assert source[3] == d["origin"] and source[4] == prior[4] == r["unit"]
                assert all(s[0].rsplit("-", 1)[0] == r["repo"] for s in [source, prior])
                o = v[d["origin"]]
                p = v[d["last"]]
                assert (
                    o["tokens"][o["start"] :]
                    == p["tokens"][p["start"] :]
                    == z["tokens"][z["start"] :]
                )
                assert o["tokens"][:BLOCK] != z["tokens"][:BLOCK]
                if r["panel"] == "natural":
                    assert tgt[3] == r["target"] and prior[3] == d["last"]
                else:
                    t = templates[r["repo"]]
                    assert t["base"][2:] == [prior[3], tgt[3]]
                    origin = v[r["ds"][r["favored_worker"]]["origin"]]
                    other = v[r["ds"][1 - r["favored_worker"]]["origin"]]
                    expect = origin if r["panel"] == "stable" else other
                    for got, base, copy in [
                        (p, packet["views"][prior[3]], origin),
                        (z, packet["views"][tgt[3]], expect),
                    ]:
                        k = got["start"]
                        a = copy["start"]
                        assert got["tokens"][: k - 1024] == base["tokens"][: k - 1024]
                        assert (
                            got["tokens"][k - 1024 : k] == copy["tokens"][a - 1024 : a]
                        )
                        assert got["tokens"][k:] == base["tokens"][k:]
                    assert p["tokens"][:BLOCK] != z["tokens"][:BLOCK]
                n += 1
    audit_inputs("prior")
    atomic_json(
        OUT / "audit.json",
        dict(
            frame=digest(FRAME),
            prior=digest(PRIOR),
            segments=len(tags),
            earlier_segments_excluded=len(previous),
            heldout_repository_exclusions=len(banned),
            unique_selected_families=len(by["natural"] | by["stable"]),
            checked_donor_chronologies=n,
            focal_hashes=len(focals),
            prior_origin_or_request_hashes=len(early),
            focal_overlap_with_prior_packet=len(focals & early),
            matched_control_families=len(templates),
        ),
    )
    print(
        "verified",
        n,
        "donor chronologies and zero overlap between the prior packet and the focal targets",
    )


if __name__ == "__main__":
    main()
