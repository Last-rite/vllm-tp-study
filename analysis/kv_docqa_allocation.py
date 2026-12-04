"""Fix a timing allocation from measured prior cost and the sealed dispatch-only strata."""

from collections import defaultdict
from analysis.kv_docqa_inputs import PUB
from analysis.kv_docqa_run import make
from analysis.kv_cache_residency import read, digest
from analysis.kv_long_agent_external import keep
from analysis.kv_overnight_screen import fingerprint


def main():
    p = read(PUB / "panel.json")
    strata = defaultdict(list)
    for t in p["tasks"]:
        strata[t["source"], t["n"], t["group"]].append(t)
    short = []
    counts = {}
    for (src, n, g), grp in strata.items():
        key = f"{src}/{n}/{g}"
        seq = sorted(grp, key=lambda r: fingerprint("docqa-panel-v1", src, n, r["i"]))
        sub = seq if g.endswith("1") else seq[:40]
        counts[key] = [p["strata"][key][0], len(sub)]
        short.extend(sub)
    short.sort(key=lambda r: fingerprint("docqa-timing-order-v1", r["i"], r["n"]))
    f = PUB / "execution.json"
    keep(f, dict(candidate=digest(PUB / "panel.json"), strata=counts, tasks=short))
    assert all(h == s for k, (h, s) in counts.items() if k.endswith("1"))
    make("service", short, f)
    print("timing tasks", len(short), flush=True)


if __name__ == "__main__":
    main()
