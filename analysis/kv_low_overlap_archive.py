"""Reuse measured pairs by exact model input identities and record the evidence."""

from analysis.kv_cache_residency import read, digest
from analysis.kv_recurrence_prior import archived_failed
from analysis.kv_overnight_screen import fingerprint, OUT as OLD
from analysis.kv_joint_finish import OUT as JOINT, TRAIN
from analysis.kv_trust_inputs import PREVIOUS, OUT as TRUST
from analysis.kv_joint_finish_breakpoints import banks
from analysis.kv_trust_results import timing_bank


def prior_counts(candidates):
    old, proofs = archived_failed(candidates)
    accepted = {k: candidates[k]["length"] - v for k, v in old.items()}
    for folder, manifest, stage in [
        (PREVIOUS, "natural-priors-design", "independent-recurrence-priors"),
        (JOINT, "prior-design", "joint-finish-prior"),
        (JOINT, "grid-prior-design", "joint-finish-grid-prior"),
        (TRUST, "prior-design", "context-trust-prior"),
        (TRUST, "residual-prior-design", "context-trust-residual-prior"),
        (TRUST, "target-count-design", "context-trust-target-count"),
    ]:
        design = folder / (manifest + ".json")
        raw = folder / (stage + "-raw.json")
        if not read(design)["rows"]:
            continue
        d = read(raw)
        assert d["design"] == digest(design)
        proofs[stage] = digest(raw)
        for x, y in zip(read(design)["rows"], d["rows"], strict=True):
            assert y["id"] == x["prior"] and y["n"] == x["length"]
            k = fingerprint(x["origin"], x["last"], x["length"])
            if k in candidates:
                value = y["n"] - y["failed"]
                assert k not in accepted or accepted[k] == value
                accepted[k] = value
    return accepted, proofs


def timed_pairs():
    bank = banks()
    for k, v in timing_bank().items():
        assert k not in bank
        bank[k] = v
    for stage in TRAIN:
        design = OLD / (stage + "-design.json")
        raw = read(OLD / (stage + "-raw.json"))
        assert raw["design"] == digest(design)
        for x, v in zip(read(design)["rows"], raw["rows"], strict=True):
            assert x["id"] == v["id"]
            if v["N"] == 4096:
                bank.setdefault(fingerprint(x["origin"], x["target"]), v)
    return bank
