"""Recover a complete card after a job timeout and select an outcome-blind replication."""

from analysis.kv_docqa_inputs import WORK, PUB
from analysis.kv_docqa_run import make
from analysis.kv_cache_residency import read, digest
from analysis.kv_overnight_screen import fingerprint
from analysis.kv_overnight_device import ssh, scp
from analysis.kv_long_agent_external import keep


def main():
    mode = "service"
    d = WORK / mode
    s = read(PUB / "service-job.json")
    j = s["job"]
    acct = ssh(
        "sacct -X -n -P -j " + j + " -o JobIDRaw,State,ExitCode,ElapsedRaw,AllocTRES"
    ).split("|")
    assert acct[:2] == [j, "TIMEOUT"] and "gres/gpu=2" in acct[4].split(",")
    for n in ["checksums", "card-1.json", "slurm-" + j + ".log"]:
        scp(["nano5:" + s["remote"] + "/" + n, d / n])
    assert digest(d / "checksums") == s["inputs"]
    a = read(d / "card-1.json")
    assert (
        a["rank"] == 1
        and a["job"] == j
        and a["seal"] == digest(PUB / "execution.json")
        and "H100" in a["device"]
    )
    tasks = read(PUB / "execution.json")["tasks"]
    assert [(r["i"], r["n"]) for r in a["rows"]] == [(r["i"], r["n"]) for r in tasks]
    keep(PUB / "service-raw.json", dict(cards=[a], timed_out_rank=0))
    keep(
        PUB / "service-cost.json",
        dict(
            accounting=acct, su=int(acct[3]) / 36, raw=digest(PUB / "service-raw.json")
        ),
    )
    groups = {"history": [], "placement512": [], "placement2048": []}
    for t in tasks:
        if t["choices"]["B"] != t["choices"]["C"]:
            groups["history"].append(t)
        elif t["choices"]["A_plus"] != t["choices"]["B"]:
            groups["placement" + str(t["n"])].append(t)
    requests = []
    for k, v in groups.items():
        requests.extend(
            sorted(
                v, key=lambda r: fingerprint("docqa-confirm-time-v1", r["i"], r["n"])
            )[: 12 if k == "history" else 4]
        )
    requests.sort(key=lambda r: fingerprint("docqa-confirm-order-v1", r["i"], r["n"]))
    dest = PUB / "replicate-panel.json"
    keep(dest, dict(first=a["uuid"], seconds=60, tasks=requests))
    make("replicate", requests, dest)


if __name__ == "__main__":
    main()
