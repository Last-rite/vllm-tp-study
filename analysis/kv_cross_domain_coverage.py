"""mini-SWE-agent coverage beside one-attempt OpenHands (docs/KV_MINI_SWE_PROTOCOL.md, "Reported").
Reads only committed CPU outputs; writes results/kv/mini_swe/coverage.json.

  python3 -m analysis.kv_cross_domain_coverage
"""
import gzip
import json
from pathlib import Path

MINI = Path("results/kv/mini_swe")
OH = Path("results/kv/openhands_long/scenarios.json")


def main():
    oh = json.loads(OH.read_text())
    inputs = json.loads((MINI / "inputs.json").read_text())
    out = {}
    for limit in ("12288", "24576"):
        den = json.loads((MINI / f"issue-denominators-{limit}.json").read_text())
        with gzip.open(MINI / f"donor-decisions-{limit}.json.gz", "rt") as f:
            donors = json.load(f)
        arrivals = sum(v["arrivals"] for v in den.values())
        admitted = sum(v["admitted"] for v in den.values())
        assert admitted == inputs[limit]["admitted"]
        o = oh[f"first_attempt/{limit}"]
        t = oh[f"two_attempts/{limit}"]
        row = lambda a, adm, cand, d, iss: dict(  # noqa: E731
            arrivals=a, admitted=adm, admitted_fraction=round(adm / a, 4), candidates_2048=cand,
            donor_eligible=d, donor_per_1000_admitted=round(1000 * d / adm, 3), issues_with_donor=iss)
        out[limit] = {
            "mini_swe": row(arrivals, admitted, inputs[limit]["candidates_2048"], len(donors),
                            len({d["issue"] for d in donors})),
            "openhands_first_attempt": row(o["arrivals"], o["admitted"], None, o["donor_eligible"],
                                           o["issues_with_donor"]),
            "openhands_two_attempts": row(t["arrivals"], t["admitted"], None, t["donor_eligible"],
                                          t["issues_with_donor"]),
        }
        out[limit]["mini_swe"]["candidates_512_discovery"] = inputs[limit]["candidates_512_discovery"]
        for k in ("openhands_first_attempt", "openhands_two_attempts"):
            src = o if k.endswith("first_attempt") else t
            out[limit][k]["changed_per_1000_admitted"] = src.get("per_1000_admitted", {})
    (MINI / "coverage.json").write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
