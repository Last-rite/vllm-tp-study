"""Recreate the two principal figures from the sealed path and hardware measurements."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
from analysis.kv_cache_residency import read
OUT=Path('results/kv/overnight_residency')

FIGURES=Path('docs/figures')
COLOR='#234d68';GREEN='#177564';RED='#b24f3a';GREY='#576372'


def render():
    FIGURES.mkdir(exist_ok=True)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.titlelocation':'left','font.family':'DejaVu Sans'})
    d=read(OUT/'light-load-chronology.json');r=d['blocks'];x=[0]+[b['end_exclusive'] for b in r]
    def series(k):return np.r_[0,np.cumsum([b[k] for b in r])]
    fig,axes=plt.subplots(2,1,figsize=(8.8,6.4),sharex=True,layout='constrained')
    fig.suptitle('A routing change at arrival 13,071 altered later cache contents',fontsize=15,ha='left',x=.04)
    for ax in axes:
        ax.axvline(d['first_ordinal'],ls=':',lw=1.35,color=GREY);ax.grid(axis='y',alpha=.18);ax.set_axisbelow(True)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v,_:f'{v:,.0f}'))
    axes[0].plot(x,series('source_changes'),color=COLOR,label='Different resident origins or histories',lw=1.9)
    axes[0].plot(x,series('route_changes'),color=GREEN,label='Different worker assignments',lw=2.1)
    axes[0].legend(loc='upper left',frameon=False);axes[0].set_ylabel('Cumulative requests')
    axes[1].axhline(0,color=GREY,lw=.9)
    axes[1].plot(x,series('exact_prefix_delta'),color=COLOR,label='Ordinary prefix coverage',lw=1.9)
    axes[1].plot(x,series('raw_candidate_delta'),color=RED,label='Total candidate rows before verification',lw=1.9)
    axes[1].legend(frameon=False,loc='lower left');axes[1].set_ylabel('Cumulative rows\nhistory minus context');axes[1].set_xlabel('Arrival ordinal in the released 34,987-request stream')
    axes[1].xaxis.set_major_formatter(FuncFormatter(lambda v,_:f'{v:,.0f}'))
    axes[0].set_xlim(0,d['arrivals']);fig.savefig(FIGURES/'kv-dec3-light-load-path.png',dpi=165);plt.close(fig)
    data=read(OUT/'long-agent-results.json')['arms']['development_median'];rows=data['rows']
    keys=['context','context_history','signed_metadata','l1','mse','carry','row_metadata','suffix']
    names=['Full context','Full context + failed fraction','Signed geometry','Row L1','Row MSE','Carry last failed fraction','Row geometry','Common suffix']
    oracle=np.array([min(r['failed']) for r in rows]);n=len(rows)
    rng=np.random.default_rng(418);idx=rng.integers(n,size=(10000,n))
    fig,ax=plt.subplots(figsize=(8.8,4.8),layout='constrained')
    for j,(k,label) in enumerate(zip(keys,names)):
        v=np.array([r['costs'][k] for r in rows])-oracle;avg=v.mean();lo,hi=np.quantile(v[idx].mean(axis=1),[.025,.975])
        col=GREEN if j==0 else RED if j==1 else COLOR
        ax.errorbar(avg,j,xerr=[[avg-lo],[hi-avg]],fmt='o',color=col,ms=6,capsize=3,lw=1.4)
    ax.set_yticks(np.arange(len(keys)),names);ax.invert_yaxis();ax.axvline(0,color=GREY,lw=1)
    ax.grid(axis='x',alpha=.2);ax.set_axisbelow(True)
    ax.set_title('Full context left less than one repair row per request to recover',fontsize=14,pad=12)
    ax.set_xlabel('Additional repair rows over the better worker, mean and 95% repository interval')
    fig.savefig(FIGURES/'kv-dec3-natural-donor-regret.png',dpi=165);plt.close(fig)


if __name__=='__main__':render()
