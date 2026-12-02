"""Attribute CUPTI kernel times to CPU NVTX shape and upper-projection launch ranges."""
import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
from pathlib import Path
import sqlite3
from statistics import mean,median

from analysis.kv_replication_series import ROOT, digest, read, save_check

OUT=ROOT/"shape_trace"
WORK=Path("../kv-shape-trace-work")


def located(t,ranges,starts):
    i=bisect_right(starts,t)-1
    return ranges[i][2] if i>=0 and t<ranges[i][1] else None


def summarize(sqlite):
    manifest={name:sha for sha,name in map(str.split,(OUT/"output-sha256").read_text().splitlines())}
    for name in ("ordinary.json","trace.json"):
        assert digest(OUT/name)==manifest[name]
    if (sqlite.parent/"shapes.nsys-rep").is_file():
        assert digest(sqlite.parent/"shapes.nsys-rep")==manifest["shapes.nsys-rep"]
    ordinary,trace=[read(OUT/(s+".json")) for s in ("ordinary","trace")]
    assert ordinary["job"]==trace["job"] and ordinary["gpu"]==trace["gpu"] and ordinary["task"]==trace["task"]
    def walls(report,n):
        seq=report["samples"]
        assert [(r["rep"],r["active"]) for r in seq]==[(i,k) for i in range(n) for k in ((832,831) if i%2 else (831,832))]
        a,b=([r["ms"] for r in seq if r["active"]==k] for k in (831,832))
        differences=[y-x for x,y in zip(a,b,strict=True)]
        return dict(medians_ms=[median(a),median(b)],mean_delta_ms=mean(differences),deltas_ms=differences)
    with sqlite3.connect(sqlite.as_uri()+"?mode=ro",uri=True) as con:
        labels=dict(con.execute("select id,value from StringIds"))
        ranges=defaultdict(list)
        nvtx=con.execute('select start,end,globalTid,text,textId from NVTX_EVENTS where end is not null')
        for start,end,tid,text,textid in nvtx:
            name=text or labels.get(textid,"")
            if name.startswith(("linear/","shape/")):
                ranges[tid,name.split("/")[0]].append((start,end,name))
        for group in ranges.values():
            group.sort()
            assert all(first[1]<=second[0] for first,second in zip(group,group[1:]))
        starts={k:[a for a,b,n in v] for k,v in ranges.items()}
        launches={}
        for kind in ("DRIVER","RUNTIME"):
            table="CUPTI_ACTIVITY_KIND_"+kind
            if not con.execute("select name from sqlite_master where name=?",(table,)).fetchone():
                continue
            for corr,tid,t in con.execute("select correlationId,globalTid,start from "+table):
                sk=tid,"shape"
                if sk not in ranges:
                    continue
                shape=located(t,ranges[sk],starts[sk])
                if shape:
                    lk=tid,"linear"
                    op=located(t,ranges.get(lk,[]),starts.get(lk,[])) or "outside_linear"
                    launches[corr]=(shape,op)
        kernels=con.execute("select correlationId,end-start,shortName,demangledName,globalPid from CUPTI_ACTIVITY_KIND_KERNEL")
        by_shape=defaultdict(Counter)
        by_op=defaultdict(Counter)
        by_name=defaultdict(Counter)
        count=Counter()
        pids=set()
        omitted=0
        total=0
        for corr,dt,short,full,pid in kernels:
            total+=1
            pids.add(pid)
            if corr not in launches:
                omitted+=1
                continue
            shape,op=launches[corr]
            _,k,rep=shape.split("/")
            ms=dt*1e-6
            by_shape[k][rep]+=ms
            by_op[k][op]+=ms
            by_name[k][labels[full if full is not None else short]]+=ms
            count[k]+=1
        assert len(pids)==1 and set(by_shape)=={"831","832"}
        assert all(set(v)==set("0123") for v in by_shape.values()) and omitted==0,(omitted,total)
    def table(groups):
        rows=[]
        for key in sorted(set(groups["831"])|set(groups["832"])):
            a,b=[groups[k][key]/4 for k in ("831","832")]
            rows.append(dict(key=key,at831_ms=a,at832_ms=b,delta_ms=b-a))
        return sorted(rows,key=lambda r:-abs(r["delta_ms"]))
    return dict(job=ordinary["job"],task=ordinary["task"],ordinary=walls(ordinary,8),profiled=walls(trace,4),
                traced_kernels=total,unassigned=omitted,invocation_kernels={k:v/4 for k,v in count.items()},
                summed_gpu_ms={k:mean(v.values()) for k,v in by_shape.items()},projection_groups=table(by_op),
                kernel_names=table(by_name),sqlite_sha256=digest(sqlite))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("sqlite",type=Path)
    args=p.parse_args()
    result=summarize(args.sqlite.resolve())
    save_check(OUT/"summary.json",result)
    print({k:v for k,v in result.items() if k not in ("kernel_names","projection_groups")})
    print(result["projection_groups"][:4])
