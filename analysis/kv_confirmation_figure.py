"""Draw family-level service contrasts for the three independently timed routing studies."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from analysis.kv_final_confirmation import OUT
from analysis.kv_replication_series import REP,NEW,read


def main():
    rep=read(REP/"summary.json")["timing"]
    fresh=read(NEW/"summary.json")["timing"]
    confirm=read(OUT/"summary.json")
    points=[
        ("Carry vs metadata","Replication · 12 tasks",rep["vs_metadata"]["carry"]),
        ("Exact count vs metadata","Exact-match pilot · 12 tasks",fresh["vs_metadata"]["exact"]),
        ("Exact count vs metadata","Final holdout · 24 tasks",confirm["vs_candidate"]["metadata"]),
        ("Exact count vs repeat + recency","Final holdout · 24 tasks",confirm["primary"]),
    ]
    fig,ax=plt.subplots(figsize=(9,3.9),layout="constrained")
    ax.axvline(0,color="#44515b",lw=1)
    for i,(_,_,value) in enumerate(points):
        metric=value["saved_ms"]
        low,high=metric["family_bootstrap_95"]
        x=metric["mean"]
        color="#007267" if i==3 else "#365b86"
        ax.errorbar(x,i,xerr=[[x-low],[high-x]],fmt="o",ms=7,lw=2,capsize=4,color=color)
        ax.annotate(f"{x:+.3f}",(x,i),xytext=(0,-15),textcoords="offset points",ha="center",fontsize=9,color=color)
    ax.set_yticks(range(len(points)),[f"{label}\n{cohort}" for label,cohort,_ in points],fontsize=9)
    ax.set_ylim(len(points)-.35,-.65)
    ax.set_xlabel("Mean prefill time saved per request (ms), with 95% family-bootstrap intervals")
    ax.set_title("Incremental value of historical verifier information on one H100",loc="left",weight="bold",fontsize=12)
    ax.grid(axis="x",alpha=.17)
    ax.spines[["top","left","right"]].set_visible(False)
    ax.tick_params(axis="y",length=0)
    fig.savefig(OUT/"service-comparisons.png",dpi=170)
    plt.close(fig)


if __name__=="__main__":
    main()
