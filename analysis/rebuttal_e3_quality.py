"""Rebuttal E3 quality check: ContractNLI label accuracy and agreement, dense vs verified reuse.

Population: every span-candidate request in the 32 measured contracts that have one (544
requests). In each contract, the donor origin is the request with the lowest
fingerprint("rebuttal-v1/e3-quality", id). The other 16 are targets (512 targets). Every request
gets:
- **dense:** an ordinary prefill;
- **verified (targets only):** `kv_scale_receiver.verified` with the origin's span KV, the same
  executor and tau as the E3 live runs, and no cached prefix.

From each path's decode cache it reads:
- the first generated token (argmax);
- the classification label: the cue of `kv_contract_four_arm.packet` is appended, and the argmax is
  taken over the logits of " A" (entailment), " B" (contradiction) and " C" (not mentioned).

The gold label is the SCROLLS `output` field. Reported:
- dense and verified accuracy, with a paired McNemar exact test;
- label agreement and first-token agreement, with Clopper-Pearson intervals;
- accepted-row counts.

  python3 -m analysis.rebuttal_e3_quality build     # job packet in ../kv-exec-work/rebuttal-e3-quality
  python3 -m analysis.rebuttal_e3_quality report    # after collect -> results/rebuttal/e3/quality.json
"""
import gzip
import json
from pathlib import Path
import sys
import zipfile

from analysis.rebuttal_e3_inputs import PUB
from analysis.rebuttal_e3_jobs import JOBS, MODULES, STAGE, inputs

NAME = "rebuttal-e3-quality"
LABELS = {"Entailment": 0, "Contradiction": 1, "Not mentioned": 2}
CUE = ("I will classify the statement at the beginning using the contract that follows it. A means the contract "
       "entails the statement, B means the contract contradicts it, and C means the contract does not mention it. "
       "The correct option is")


def gold():
    from analysis.kv_scrolls_input_screen import WORK
    out = {}
    with zipfile.ZipFile(WORK / "contract_nli.zip") as z, z.open("contract_nli/validation.jsonl") as f:
        for line in f:
            r = json.loads(line)
            out[r["id"]] = LABELS[r["output"]]
    return out


def build():
    from tokenizers import Tokenizer
    from analysis.kv_ide_screen import TOKENIZER
    from analysis.kv_overnight_screen import fingerprint
    from analysis.kv_selective_work import TAU
    tok = Tokenizer.from_file(str(TOKENIZER))
    letters = [tok.encode(" " + c, add_special_tokens=False).ids for c in "ABC"]
    assert all(len(v) == 1 for v in letters) and len({v[0] for v in letters}) == 3
    reqs = inputs()["measure"]["requests"]
    labels = gold()
    groups = {}
    for i, r in enumerate(reqs):
        if r["key"]:
            groups.setdefault(r["key"], []).append(i)
    plan = []
    for key, members in sorted(groups.items(), key=lambda kv: fingerprint("rebuttal-v1/e3-quality-order", kv[0])):
        assert len({reqs[i]["doc"] for i in members}) == 1
        origin = min(members, key=lambda i: fingerprint("rebuttal-v1/e3-quality", reqs[i]["id"]))
        plan.append(dict(origin=origin, targets=[i for i in members if i != origin]))
    used = sorted({i for g in plan for i in [g["origin"], *g["targets"]]})
    packet = dict(
        requests={str(i): dict(tokens=reqs[i]["tokens"], start=reqs[i]["start"], id=reqs[i]["id"],
                               label=labels[reqs[i]["id"]]) for i in used},
        groups=plan, span=2048, tau=TAU,
        readout=dict(cue=tok.encode(CUE, add_special_tokens=False).ids, letters=[v[0] for v in letters]))
    d = JOBS / NAME
    d.mkdir(parents=True, exist_ok=True)
    with gzip.open(d / "packet.json.gz", "wt") as f:
        json.dump(packet, f)
    files = {m: str((STAGE / m).resolve()) for m in MODULES}
    files["rebuttal_e3_quality.py"] = str(Path("harness/rebuttal_e3_quality.py").resolve())
    files["packet.json.gz"] = str((d / "packet.json.gz").resolve())
    spec = dict(name=NAME, gpus=2, minutes=6, timeout_s=340, files=files, entry="rebuttal_e3_quality.py",
                outputs=["card-0.json", "card-1.json"], max_su=10.0)
    (d / "spec.json").write_text(json.dumps(spec, indent=1))
    print(NAME, len(plan), "contracts", sum(len(g["targets"]) for g in plan), "targets", len(used), "requests")


def report():
    import numpy as np
    from scipy.stats import beta, binomtest
    d = JOBS / NAME / "out"
    rows = [r for k in (0, 1) for r in json.loads((d / f"card-{k}.json").read_text())["rows"]]
    dense = {r["rid"]: r for r in rows if r["kind"] == "dense"}
    ver = [r for r in rows if r["kind"] == "verified"]

    def cp(k, n):
        return [float(beta.ppf(0.025, k, n - k + 1)) if k else 0.0, float(beta.ppf(0.975, k + 1, n - k)) if k < n else 1.0]

    n = len(ver)
    dl = np.array([dense[r["rid"]]["label"] for r in ver])
    vl = np.array([r["label"] for r in ver])
    g = np.array([r["gold"] for r in ver])
    dt = np.array([dense[r["rid"]]["token"] for r in ver])
    vt = np.array([r["token"] for r in ver])
    b = int(((dl == g) & (vl != g)).sum())   # dense right, verified wrong
    c = int(((dl != g) & (vl == g)).sum())
    all_dense = list(dense.values())
    out = dict(
        targets=n, contracts=len({r["origin"] for r in ver}),
        dense_accuracy_targets=float((dl == g).mean()), verified_accuracy=float((vl == g).mean()),
        accuracy_difference=float((vl == g).mean() - (dl == g).mean()),
        discordant=dict(dense_right_verified_wrong=b, verified_right_dense_wrong=c,
                        mcnemar_exact_p=float(binomtest(b, b + c, 0.5).pvalue) if b + c else 1.0),
        label_agreement=dict(k=int((dl == vl).sum()), n=n, rate=float((dl == vl).mean()), ci95=cp(int((dl == vl).sum()), n)),
        first_token_agreement=dict(k=int((dt == vt).sum()), n=n, rate=float((dt == vt).mean()), ci95=cp(int((dt == vt).sum()), n)),
        first_token_disagreement_label_kept=int(((dt != vt) & (dl == vl)).sum()),
        dense_accuracy_all=float(np.mean([r["label"] == r["gold"] for r in all_dense])), dense_requests=len(all_dense),
        accepted_rows=dict(median=float(np.median([r["accepted"] for r in ver])), p10=float(np.percentile([r["accepted"] for r in ver], 10))),
        gold_counts=np.bincount(g, minlength=3).tolist(),
        jobs=[json.loads((d / f"card-{k}.json").read_text())["job"] for k in (0, 1)],
        devices=[json.loads((d / f"card-{k}.json").read_text())["uuid"] for k in (0, 1)],
    )
    PUB.mkdir(parents=True, exist_ok=True)
    (PUB / "quality.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    {"build": build, "report": report}[sys.argv[1]]()
