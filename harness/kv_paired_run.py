"""Run the frozen correctness and single-H100 paired service pilot."""
import argparse
from collections import Counter
import gzip
import json
import os
from pathlib import Path
import re
import string
import time

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

import kv_executor as refcode
from kv_packed_prefill import FIRST_UPPER, packed_prefill, prepare_reference


def save(path, payload):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=1, allow_nan=False) + "\n")
    tmp.replace(path)


def maxerr(a, b):
    return float((a - b).abs().max())


def calibrated(model, case):
    tokens = case["tokens"]
    a, _, _ = refcode.prefill(model, tokens)
    b, _, _ = refcode.prefill(model, tokens)
    diffs = [maxerr(a, b)]
    for pad in (1, 17, 65):
        ids = torch.tensor([tokens + [0]*pad], device=model.device)
        out = model(input_ids=ids, use_cache=True).logits[0, len(tokens)-1].float()
        diffs.append(maxerr(a, out))
    return a, diffs


def greedy(model, logits, cache, eos, n):
    ids = refcode.greedy_after(model, cache, int(logits.argmax()), n, eos)
    return [int(x) for x in ids]


def qa_score(answer, golds):
    def words(s):
        s = s.lower().translate(str.maketrans("", "", string.punctuation))
        return re.sub(r"\b(a|an|the)\b", " ", s).split()
    a = words(answer)
    scores = []
    for g in golds:
        b = words(g)
        both = sum((Counter(a) & Counter(b)).values())
        f1 = 2*both/(len(a)+len(b)) if a or b else 1.
        scores.append((a == b, f1))
    return {"em":max(x[0] for x in scores), "f1":max(x[1] for x in scores)}


def fullcase(row):
    row["unmatched"] = sorted(set(range(len(row["tokens"]))) - set(row["matched"]) - set(row["mandatory"]))
    for d in row["donors"].values():
        d["map"] = {p:d["start"]+j for j,p in enumerate(row["matched"])}
    return row


def compare(model, case, donor, tau, forced, ref, tolerance, eos, tok, steps):
    lg, cache, pos, shapes, scores = packed_prefill(model, case, donor, tau, forced, inspect=True)
    actual = pos.tolist()
    if forced is None:
        ss, _, _ = ref.gate(case, donor[1])
        expected = sorted(set(case["unmatched"] + case["mandatory"] +
                          [t for t,s in zip(case["matched"],ss) if s > tau]))
        gate_flags_ok = torch.equal(scores > tau, torch.tensor(ss, device=lg.device) > tau)
    else:
        expected = sorted(forced)
        gate_flags_ok = True
    reference = ref.run(case, expected, donor[0], record_keys=False)
    err = maxerr(lg, reference["logits"])
    n = len(case["tokens"])
    shape_ok = all(shapes[f"{i}/{kind}"] == (n if i < FIRST_UPPER else len(expected))
                   for i in range(model.config.num_hidden_layers) for kind in ("q","mlp"))
    keys = shapes.pop("key_checks")
    causal_ok = all(v["future_max"] == 0 for v in keys.values())
    if n <= 8:
        causal_ok = causal_ok and all(v["visible_keys"] == list(range(q+1)) for q,v in keys.items())
    ids = greedy(model, lg, cache, eos, steps)
    ref_ids = greedy(model, reference["logits"], reference["cache"], eos, steps)
    ok = (shape_ok and causal_ok and actual == expected and gate_flags_ok and err <= tolerance and ids[0] == ref_ids[0])
    result = dict(ok=ok, active=actual, observed_shapes=shapes, length=n,
                  gate_flags_match=gate_flags_ok, key_checks=keys, max_logit_error=err, tolerance=tolerance,
                  first_token_match=ids[0]==ref_ids[0], greedy_match=ids==ref_ids,
                  greedy_ids=ids, reference_ids=ref_ids)
    if tok:
        answer = tok.decode(ids, skip_special_tokens=True).strip()
        result.update(answer=answer, reference_answer=tok.decode(ref_ids, skip_special_tokens=True).strip())
        if case.get("answers"):
            result.update(quality=qa_score(answer,case["answers"]))
    return result


def selftest(fixture):
    torch.manual_seed(741)
    config = Qwen3Config(vocab_size=512, hidden_size=64, intermediate_size=128, num_hidden_layers=8,
                         num_attention_heads=4, num_key_value_heads=2, head_dim=16)
    config._attn_implementation = "eager"
    model = Qwen3ForCausalLM(config).float().eval()
    case = refcode.fixture_case(fixture)
    ref = refcode.Reference(model,FIRST_UPPER)
    for w in "AB":
        donor = ref.donor_kv(case,w)
        for forced in (case["expected"][w],list(range(len(case["tokens"]))),None):
            result = compare(model,case,donor,0.0001,forced,ref,2e-5,set(),None,4)
            assert result["ok"] and result["greedy_match"], result
    print("CPU FP32 fixture passed both donor masks, all-fresh, verifier gate, layer shapes and 4-token decode.")


def service(model,case,donor,tau,forced):
    torch.cuda.synchronize()
    t0=time.perf_counter_ns()
    output=packed_prefill(model,case,donor,tau,forced)
    torch.cuda.synchronize()
    elapsed=(time.perf_counter_ns()-t0)*1.e-6
    del output
    return elapsed


@torch.inference_mode()
def run(args):
    prepare_reference()
    if args.cpu:
        selftest(args.fixture)
        return
    assert os.environ.get("SLURM_JOB_ID") and torch.cuda.is_available() and "H100" in torch.cuda.get_device_name()
    out=Path("out"); out.mkdir(exist_ok=False)
    model,tok=refcode.load_hf(str(Path("model").resolve()),"cuda","bfloat16")
    model.eval()
    ref=refcode.Reference(model,FIRST_UPPER)
    with gzip.open("cases.json.gz", "rt") as stream:
        payload=json.load(stream)
    if payload.get("prior_controls"):
        checks = []
        for control in payload["prior_controls"]:
            n = len(control["tokens"])
            start = control["start"]
            w = control["worker"]
            case = fullcase(dict(tokens=control["tokens"], matched=list(range(start,n-32)),
                                 anchors=list(range(n-32,n)), mandatory=list(range(n-32,n)),
                                 donors={w:control["donor"]}))
            _, donor_probe = ref.donor_kv(case,w)
            actual, _, _ = ref.gate(case,donor_probe)
            a, b = torch.tensor(actual), torch.tensor(control["scores"])
            equal = torch.equal(a > payload["tau"], b > payload["tau"])
            checks.append(dict(task=control["task"], worker=w, rows=len(a), equal_flags=equal,
                               max_score_error=maxerr(a,b)))
        save(out/"prior-controls.json",checks)
        assert all(c["equal_flags"] for c in checks), checks
    fixture=refcode.fixture_case(args.fixture)
    cases=[fixture,*map(fullcase,payload["cases"])]
    eos={tok.eos_token_id,tok.convert_tokens_to_ids("<|im_end|>")}
    save(out/"job.json",dict(job=os.environ["SLURM_JOB_ID"],gpu=torch.cuda.get_device_name(),
                             torch=str(torch.__version__),tau=payload["tau"]))
    fixture_passed=False
    for i,case in enumerate(cases):
        n=len(case["tokens"])
        dense,noise=calibrated(model,case)
        tolerance=max(noise)
        donors={w:ref.donor_kv(case,w) for w in "AB"}
        tau=payload["tau"]
        all_fresh=list(range(n))
        fresh,dcache,_,_,_=packed_prefill(model,case,donors["A"],tau,all_fresh)
        dense_err=maxerr(dense,fresh)
        base_logits,base_cache,_=refcode.prefill(model,case["tokens"])
        base_ids=greedy(model,base_logits,base_cache,eos,32)
        dense_answer=tok.decode(base_ids,skip_special_tokens=True).strip()
        # Generate an identical, equal-position donor independently of the target.
        same=dict(case,donors={"S":dict(tokens=case["tokens"],map={p:p for p in case["matched"]})})
        same_kv=ref.donor_kv(same,"S")
        ident,_,_,_,_=packed_prefill(model,case,same_kv,tau,case["mandatory"]+case["unmatched"])
        ident_err=maxerr(dense,ident)
        anchors_ok=(n-1 in case["mandatory"] and not(set(case["mandatory"]) & set(case["matched"])))
        forced=case["expected"] if i==0 else {"A":None,"B":None}
        checked={w:compare(model,case,donors[w],tau,forced[w],ref,tolerance,eos,tok,32) for w in "AB"}
        if payload.get("prior_controls"):
            for d in checked.values():
                d["greedy_matches_dense"] = d["greedy_ids"] == base_ids
                d["first_matches_dense"] = d["greedy_ids"][0] == base_ids[0]
        controls=(anchors_ok and dense_err<=tolerance and ident_err<=tolerance
                  and int(dense.argmax())==int(ident.argmax())==int(fresh.argmax()))
        passed=controls and all(r["ok"] for r in checked.values())
        if i==0:
            fixture_passed=passed
        report=dict(request=case["request"],group=case.get("group","fixture"),dense_padding_errors=noise,
                    tolerance=tolerance,all_fresh_error=dense_err,identical_donor_error=ident_err,
                    anchors_ok=anchors_ok,dense_answer=dense_answer,workers=checked,passed=passed)
        if case.get("answers"):
            report["dense_quality"]=qa_score(dense_answer,case["answers"])
            report["gold"]=case["answers"]
        save(out/f"checks-{i}.json",report)
        print("checked",i,case["request"],"rows",[len(checked[w]["active"]) for w in "AB"],"pass",passed,flush=True)
        if i and passed and fixture_passed:
            profiles={}
            for w in "AB":
                service(model,case,donors[w],tau,forced[w])
                events={k:torch.cuda.Event(enable_timing=True) for k in ("start","probe","selected","end")}
                packed_prefill(model,case,donors[w],tau,forced[w],events=events)
                torch.cuda.synchronize()
                profiles[w]={k:events[a].elapsed_time(events[b]) for k,a,b in
                            (("through_block_4_ms","start","probe"),("select_rows_ms","probe","selected"),
                             ("upper_and_head_ms","selected","end"))}
            save(out/f"profile-{i}.json",profiles)
            timings=[]
            for rep in range(8):
                order="AB" if rep%2==0 else "BA"
                for comparison in (("AB","AA") if rep%2==0 else ("AA","AB")):
                    for slot in order:
                        donor=slot if comparison=="AB" else "A"
                        ms=service(model,case,donors[donor],tau,forced[donor])
                        timings.append(dict(rep=rep,pair=comparison,slot=slot,donor=donor,ms=ms))
            save(out/f"times-{i}.json",timings)
        del dcache, donors, same_kv
    save(out/"complete.json",dict(requests=len(cases),fixture_passed=fixture_passed))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--cpu",action="store_true")
    p.add_argument("--fixture",default="kv_handoff.json")
    run(p.parse_args())
