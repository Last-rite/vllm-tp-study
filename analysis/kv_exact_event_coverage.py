"""Count exact-prior matches on every eligible arrival, including all repeated arrivals per task."""
import argparse
from collections import Counter, defaultdict

from analysis.kv_final_confirmation import OUT as FINAL, WORK as FW
from analysis.kv_natural_ambiguity import WORK as DW
from analysis.kv_replication_series import DISC, REP, NEW, NW, matches, read, representatives, save_check


def count(which):
    first={"replication":3,"exact":6,"final":9}[which]
    out,source,earlier={3:(REP,DW,()),6:(NEW,NW,(DISC,REP)),9:(FINAL,FW,(DISC,REP,NEW))}[first]
    prior=[r for d in earlier for r in read(d/"cohort.json")["roster"]]
    counts=Counter()
    tasks=defaultdict(set)
    def visit(e):
        n=sum(matches(e))
        counts[n]+=1
        tasks[n].add(e["task"])
    rows,inv=representatives(source,first,prior,on_ambiguous=visit)
    assert inv["funnel"]==read(out/"cohort.json")["funnel"]
    assert sum(counts.values())==inv["funnel"]["metadata_close"]["events"] and len(rows)==len(set.union(*tasks.values()))
    return dict(scanned_arrivals=inv["funnel"]["arrivals"]["events"],ambiguous_arrivals=sum(counts.values()),
                by_exact_donors={str(n):counts[n] for n in range(3)},tasks_with_any_exact=len(tasks[1]|tasks[2]),
                tasks_with_ambiguity=len(rows),comment="Every qualifying arrival. Task memberships may overlap between strata.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("cohort",choices=("replication","exact","final"))
    a=p.parse_args().cohort
    d=count(a)
    out={"replication":REP,"exact":NEW,"final":FINAL}[a]
    save_check(out/"event-coverage.json",d)
    print(a,d)
