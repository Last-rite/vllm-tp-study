"""Plot incremental L1 savings and the remaining headroom on the common holdout."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


if __name__ == "__main__":
    folder = Path("results/kv/training_size")
    sizes = [8,16,32]
    data = json.loads((folder/"report.json").read_text())["overall"]["sizes"]
    rows = [data[str(n)] for n in sizes]
    fig, (left,right) = plt.subplots(1,2,figsize=(8.6,3.9),layout="constrained")
    means = [r["gain"]["mean"] for r in rows]
    lo,hi = zip(*(r["gain"]["family_bootstrap_95"] for r in rows))
    left.errorbar(sizes,means,yerr=[[m-l for m,l in zip(means,lo)], [h-m for m,h in zip(means,hi)]],
                  fmt="o-",capsize=4,color="#165885")
    left.axhline(0,color="black",linewidth=.7)
    left.set(ylabel="Rows saved by adding prior L1",title="Incremental value of L1")
    for key, label, marker, color in (("metadata_headroom","Exact metadata","o","#aa5526"),
                                    ("l1_headroom","Exact metadata + L1","s","#165885")):
        right.plot(sizes,[r[key] for r in rows],marker=marker,color=color,label=label)
    right.legend(frameon=False,fontsize=9)
    right.set(ylabel="Extra active rows above best donor",title="Remaining routing headroom",ylim=(0,None))
    for axis in (left,right):
        axis.set(xlabel="Independent training articles",xticks=sizes)
        axis.grid(axis="y",alpha=.18)
        axis.spines[["top","right"]].set_visible(False)
    fig.savefig(folder/"learning_curve.png",dpi=180)
    plt.close(fig)
