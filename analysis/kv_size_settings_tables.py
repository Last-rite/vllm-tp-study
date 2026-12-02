"""Render human-readable setting tables from the measured results."""
import json
from pathlib import Path

from analysis.kv_size_input_settings import OUT


def fmt(x):
    return f"{x:+.2f}" if x else "0.00"


def interval(x):
    lo,hi=x["family_bootstrap_95"]
    return f"{fmt(x['mean'])} [{fmt(lo)}, {fmt(hi)}]"


def generate(report):
    cells=report["cells"]
    changes=report["paired_changes"]
    lines=["# Input-setting results","",
           "Positive savings mean fewer active rows with metadata + L1 than with exact metadata alone. All fits use the same 16 evaluation articles. Intervals use paired resampling by article.","",
           "## Fresh, fully recurring and extended contexts","",
           "| Context | Question | Gain, train 8 | Gain, train 16 | Gain, train 32 [95% interval] | Metadata rows, train 32 | L1 rows, train 32 | Metadata headroom, train 32 |",
           "|---|---|---:|---:|---:|---:|---:|---:|"]
    for level,name in (("0","Fresh"),("40","Fully recurring"),("extended","Extended fresh")):
        for q in ("new","repeat"):
            r=cells[q+"_"+level]["sizes"]
            full=r["32"]
            lines.append(f"| {name} | {q} | {fmt(r['8']['gain']['mean'])} | {fmt(r['16']['gain']['mean'])} | {interval(full['gain'])} | {full['metadata_rows']:.2f} | {full['l1_rows']:.2f} | {full['metadata_headroom']:.2f} |")
    lines.extend(["","## What improved when training grew from 8 to 32 articles?","",
                  "Each entry compares the two training sizes on exactly the same test inputs. Positive values mean fewer active rows at size 32. The last column measures how much adding L1 gained or lost as training grew.","",
                  "| Context | Question | Metadata improvement | Metadata + L1 improvement | Change in incremental L1 gain [95% interval] |",
                  "|---|---|---:|---:|---:|"])
    for level,name in (("0","Fresh"),("40","Fully recurring"),("extended","Extended fresh"),("all","Five-dose mixture")):
        for q in ("new","repeat"):
            cell=cells[q+"_"+level]
            a,b=cell["sizes"]["8"],cell["sizes"]["32"]
            lines.append(f"| {name} | {q} | {fmt(a['metadata_rows']-b['metadata_rows'])} | {fmt(a['l1_rows']-b['l1_rows'])} | {interval(cell['gain_change_32_minus_8'])} |")
    lines.extend(["","## Extent and position of overlap","",
                  "Near copies the last tokens before the fixed delimiter. Far copies the first tokens of the 40-token context. At zero and 40 copied tokens the two placements produce one identical prompt. Gains at each fit size average the two placements equally.","",
                  "| Question | Copied tokens | Train 8 | Train 16 | Train 32 [95% interval] | Near, train 32 | Far, train 32 | Near minus far, train 32 [95% interval] |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|"])
    for q in ("new","repeat"):
        for k in (0,10,20,30,40):
            key=f"{q}_{k}"
            r=cells[key]["sizes"]
            near,far=(cells[key+"_"+s]["sizes"]["32"]["gain"]["mean"] for s in ("near","far"))
            lines.append(f"| {q} | {k} | {fmt(r['8']['gain']['mean'])} | {fmt(r['16']['gain']['mean'])} | {interval(r['32']['gain'])} | {fmt(near)} | {fmt(far)} | {interval(changes[key+'_near_minus_far']['32'])} |")
    lines.extend(["","## Paired changes in L1 savings","",
                  "| Comparison | Train 8 | Train 16 | Train 32 [95% interval] |","|---|---:|---:|---:|"])
    labels=[("new_full_minus_novel","Full minus fresh, new question"),("repeat_full_minus_novel","Full minus fresh, repeated question"),
            ("new_extended_minus_novel","Extended minus fresh, new question"),("repeat_extended_minus_novel","Extended minus fresh, repeated question"),
            ("repeat_minus_new_all","Repeated minus new question, equal dose mixture"),("repeat_minus_new_0","Repeated minus new question, fresh context"),
            ("repeat_minus_new_40","Repeated minus new question, full recurrence"),("repeat_minus_new_extended","Repeated minus new question, extended context"),
            ("recurrence_by_question","Full-minus-fresh change for repeated question minus that for new question")]
    for key,label in labels:
        vals=changes[key]
        lines.append(f"| {label} | {fmt(vals['8']['mean'])} | {fmt(vals['16']['mean'])} | {interval(vals['32'])} |")
    lines.extend(["","## What changed when only the question changed?","",
                  "A gate flip is one donor row switching between reusable and active. A strict reversal means A was cheaper under one question and B cheaper under the other. The best-donor comparison is within a question, so the total number of question tokens cancels.","",
                  "| Copied tokens / condition | Changed donor rows | Gate flip rate | Strict reversals | To/from tied cost | Distinct prompt pairs |","|---|---:|---:|---:|---:|---:|"])
    for key in ("0","10","20","30","40","extended"):
        t=report["changing_only_question"][key]
        lines.append(f"| {key} | {t['gate_flips']} / {t['donor_rows']} | {100*t['gate_flips']/t['donor_rows']:.1f}% | {t['strict_best_donor_reversals']} | {t['tie_transitions']} | {t['prompt_pairs']} |")
    return "\n".join(lines)+"\n"


if __name__=="__main__":
    (OUT/"tables.md").write_text(generate(json.loads((OUT/"report.json").read_text())))
