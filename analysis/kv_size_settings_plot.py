"""Plot L1 savings over partial overlap on a common vertical scale for the two questions."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


if __name__=="__main__":
    out=Path("results/kv/size_input_settings")
    cells=json.loads((out/"report.json").read_text())["cells"]
    fig,axes=plt.subplots(1,2,figsize=(9,3.8),sharey=True,layout="constrained")
    doses=[0,10,20,30,40]
    for ax,q,title in zip(axes,("new","repeat"),("New question","Repeated question")):
        for n,c,marker in (("8","#999999","s"),("16","#ad5626","^"),("32","#155681","o")):
            data=[cells[f"{q}_{k}"]["sizes"][n]["gain"] for k in doses]
            ax.plot(doses,[r["mean"] for r in data],color=c,marker=marker,label=f"Train {n}")
            if n=="32":
                lo,hi=zip(*(r["family_bootstrap_95"] for r in data))
                ax.fill_between(doses,lo,hi,color=c,alpha=.10,label="Train 32, 95% interval")
        ax.axhline(0,color="black",linewidth=.8)
        ax.set(xlabel="Copied context tokens (of 40)",xticks=doses,title=title)
        ax.grid(axis="y",alpha=.18)
        ax.spines[["top","right"]].set_visible(False)
    axes[0].set_ylabel("Rows saved per request by adding L1")
    axes[1].legend(frameon=False,fontsize=8)
    fig.savefig(out/"input_savings.png",dpi=180)
    plt.close(fig)
