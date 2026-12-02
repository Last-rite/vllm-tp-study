"""Plot the action space and attainable gain on two separate queue experiments."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
import numpy as np

from analysis.kv_cache_residency import read
from analysis.kv_overnight_figures import BLUE, GRAY, INK, TEAL, clean
from analysis.kv_overnight_screen import OUT


def draw():
    configs=read(OUT/'multi-passage-online-results.json')['conditions']
    conditions=sorted((r for r in configs if r['budget']==65536 and r['queue']=='remaining'),key=lambda r:r['load_percent'])
    trials=read(OUT/'near-tie-ceiling-results.json')['trials']
    placebo=read(OUT/'near-tie-placebo-results.json')['trials']
    fig,axes=plt.subplots(1,2,figsize=(11,4.6),layout='constrained')
    ax=axes[0];clean(ax,'Two-passage opportunities across 34,987 arrivals')
    x=np.arange(3)
    series=[([c['window']['multiple_at_tie'] for c in conditions],'Two passages and a queue tie',BLUE,'o'),
            ([c['window']['bounded_full_event'] for c in conditions],'Also meets benchmark geometry',TEAL,'s'),
            ([len(c['greedy_roster']) for c in conditions],'New disjoint cases selected',GRAY,'^')]
    for i,(vals,name,color,marker) in enumerate(series):
        ax.plot(x,vals,label=name,color=color,marker=marker,linewidth=1.8,markersize=7,alpha=.9)
        for j,v in enumerate(vals):
            # At 95% load two series have one request. Label their shared value once.
            if j==2 and i==2:continue
            shift=(0,7) if i<2 else (0,-15)
            ax.annotate(str(v),(j,v),xytext=shift,textcoords='offset points',ha='center',fontsize=9,color=color)
    ax.set_yscale('log');ax.set_ylim(.49,2400)
    ax.set_xticks(x,[f"{c['load_percent']}%" for c in conditions]);ax.set_xlabel('Modeled offered load · 64K cache per worker')
    ax.set_ylabel('Arrival or selected-case count (log scale)')
    ax.legend(loc='lower left',bbox_to_anchor=(-.02,-.41),frameon=False,fontsize=9)
    ax=axes[1];clean(ax,'Maximum attainable p95 saving on four schedules')
    def at(conditions,margin):return next(r['attained_saving_percent'] for r in conditions if r['margin_ms']==margin)
    y=np.arange(4)
    curves=([at(s['conditions'],0) for s in trials],
            [at(s['conditions'],128) for s in trials],
            [at(s['controls']['both_workers_identical']['conditions'],128) for s in placebo])
    for dx,vs,lab,c,mark in zip((-.16,0,.16),curves,('Exact ties only','128 ms margin','128 ms margin, identical worker costs'),(BLUE,TEAL,GRAY),('o','s','^')):
        ax.scatter(y+dx,vs,label=lab,color=c,marker=mark,s=42)
    ax.axhline(5,color='#a15036',linestyle='--',linewidth=1)
    ax.text(-.28,5.08,'5% project target',fontsize=9,color='#92432b')
    ax.set_ylim(-.22,5.65);ax.set_xlim(-.43,3.43)
    ax.set_xticks(y,[str(i+1) for i in y]);ax.set_xlabel('Frozen 32-arrival schedule')
    ax.set_ylabel('Maximum p95 reduction (%)')
    ax.legend(loc='lower left',bbox_to_anchor=(-.02,-.41),frameon=False,fontsize=9)
    for a in axes:a.tick_params(labelsize=9)
    fig.savefig(Path('figures/kv_overnight_queue_headroom.png'),dpi=145,facecolor='white',bbox_inches='tight')
    plt.close(fig)


if __name__=='__main__':draw()
