"""Render the main overnight experimental contrasts in their native units."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.ticker import MaxNLocator

DIR=Path('results/kv/overnight_residency')
def read(name):return json.loads((DIR/(name+'.json')).read_text())
TEAL='#097b77';BLUE='#416788';GRAY='#556271';INK='#162b39';RED='#b05236'


def clean(ax,title):
    ax.set_title(title,loc='left',fontsize=13,pad=14,color=INK,weight='semibold')
    for edge in ('top','right','left'):ax.spines[edge].set_visible(False)
    ax.spines['bottom'].set_color('#b4bec6');ax.tick_params(axis='y',length=0)
    ax.grid(axis='y',color='#dde3e6',linewidth=.7);ax.set_axisbelow(True)


def effects(ax,labels,metrics,unit):
    for i,d in enumerate(metrics):
        m=d['mean'];lo,hi=d['family_bootstrap_95'];color=TEAL if m>0 else RED if m<0 else GRAY
        ax.errorbar(i,m,yerr=[[m-lo],[hi-m]],fmt='o',color=color,lw=2,capsize=5,ms=7)
    ax.axhline(0,color=GRAY,lw=.8);ax.set_xlim(-.5,len(labels)-.5);ax.set_xticks(range(len(labels)),labels)
    ax.set_ylabel(unit);ax.yaxis.set_major_locator(MaxNLocator(5))


def main():
    fig,axes=plt.subplots(2,2,figsize=(11,7.2),layout='constrained')
    ax=axes[0,0];clean(ax,'How often two verified donors survive')
    coverage=read('arrival-bounds')['bounds'];rag=read('rag-residency')['runs']
    data={}
    for pol in ('round_robin','affinity'):
        c=coverage[pol];values=[100*c['both']/c['arrivals']]
        for b in (16384,65536):
            counts=next(r for r in rag if r['placement']==pol and r['budget']==b)['counts'];values.append(100*counts['changed_2']/counts['arrivals'])
        data[pol]=values
    x=np.arange(3)
    for i,(p,title,col) in enumerate([('round_robin','Round robin',BLUE),('affinity','Affinity',TEAL)]):
        bars=ax.bar(x+(i-.5)*.32,data[p],width=.31,label=title,color=col)
        for rect,v in zip(bars,data[p]):
            text=f'{v:.3g}%' if v<1 else f'{v:.1f}%'
            ax.annotate(text,(rect.get_x()+rect.get_width()/2,rect.get_height()),xytext=(0,3),textcoords='offset points',ha='center',fontsize=8)
    ax.set_xticks(x,['SWE · 16K','RAG · 16K','RAG · 64K']);ax.set_ylabel('Share of all arrivals (%)');ax.legend(frameon=False,loc='upper left',fontsize=9);ax.set_ylim(0,26)
    ax=axes[0,1];clean(ax,'Changed SWE prompts · 88 held-out families')
    dev=read('device-results')['groups']['B']['2']['arms']
    signed=read('gap-results')['groups']['2']['arms']['history']['gain']
    effects(ax,['Carry forward','Fitted history','Signed-gap fit'],[dev['carry']['proxy_gain'],dev['history']['proxy_gain'],signed],'Estimated service saved (ms/request)')
    ax=axes[1,0];clean(ax,'Long RAG prompts · 17 held-out articles')
    r=read('row-history-results')['arms']['development_median']['mse_over']
    effects(ax,['Row metadata','Signed metadata','Equal-size L1','Row shuffle'],[r[k]['saving'] for k in ('row_metadata','signed_metadata','l1','shuffled')],'Repair rows saved by margin + MSE')
    ax=axes[1,1];clean(ax,'Full-model answer check · 16 articles')
    q=read('quality-results')['thresholds'];li=['fixed','development_median'];k=np.arange(2)
    for i,(key,lbl,col,den) in enumerate([('exact_dense_sequence','Same output as dense',BLUE,32),('lost_correct_answers','Lost dense-correct answer',RED,20)]):
        vals=[q[h][key] for h in li]
        bars=ax.bar(k+(i-.5)*.32,[100*v/den for v in vals],.31,color=col,label=lbl)
        for b,v in zip(bars,vals):ax.text(b.get_x()+b.get_width()/2,b.get_height()+2,f'{v}/{den}',ha='center',fontsize=8)
    ax.set_xticks(k,['Short-prompt threshold','Long-context threshold']);ax.set_ylabel('Share of paired donor options (%)');ax.set_ylim(0,125);ax.legend(frameon=False,fontsize=8,ncol=2,loc='upper center')
    dest=Path('figures/kv_overnight_routing.png');fig.savefig(dest,dpi=170,facecolor='white');plt.close(fig)


def transfer_figure():
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.4), layout='constrained')
    small = read('row-history-results')['arms']['development_median']['mse_over']
    large = read('capacity-transfer-results')['arms']['development_median']['overall']['effects']
    devices = read('physical-swap-result')['metrics']['wall_ms']['effects']
    single = read('long-service-result')['metrics']['wall_ms']['effects']
    for ax, title, ylabel, series, labels in [
        (axes[0], 'Repair work on new articles', 'Rows saved per eligible request',
         (small, large), ('16K cache · 17 articles', '64K cache · 96 articles')),
        (axes[1], 'Full prefill on the 17-article cohort', 'Milliseconds saved per eligible request',
         (single, devices), ('One H100', 'Two H100s · donor swap')),
    ]:
        clean(ax, title)
        ax.axhline(0, color=GRAY, linewidth=1)
        for i, (data, label, color, marker) in enumerate(zip(series, labels, (BLUE, TEAL), ('o', 's'))):
            for j, arm in enumerate(('signed_metadata', 'row_metadata')):
                key = 'saving' if ax is axes[0] else 'savings_ms'
                measure = data[arm][key]
                value = measure['mean']; low, high = measure['family_bootstrap_95']
                ax.errorbar(j + (i - .5)*.18, value, yerr=[[value-low], [high-value]],
                            fmt=marker, color=color, ms=7, capsize=4, linewidth=1.8,
                            label=label if j == 0 else None)
        ax.set_xlim(-.45, 1.45)
        ax.set_xticks([0, 1], ['Signed-gap metadata', 'Row-level metadata'])
        ax.set_ylabel(ylabel)
        ax.yaxis.set_major_locator(MaxNLocator(6))
        ax.legend(frameon=False, loc='upper center', bbox_to_anchor=(.5, -.10), fontsize=9)
    fig.savefig(Path('figures/kv_overnight_transfer.png'), dpi=165, facecolor='white')
    plt.close(fig)


def arrival_figure():
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.3), layout='constrained')
    ax = axes[0]
    clean(ax, 'When two usable histories survive')
    eligibility = read('feedback-lag-results')['conditions']
    for budget, color in ((16384, BLUE), (65536, TEAL)):
        for placement, style, marker in [('round_robin', '-', 'o'), ('affinity', '--', 's')]:
            rows = sorted((r for r in eligibility if r['mode']=='full_completion' and
                          (r['budget'],r['placement'])==(budget,placement)), key=lambda r:r['lag'])
            label = f"{budget//1024}K · " + ('round robin' if placement=='round_robin' else 'affinity')
            ax.plot([r['lag'] for r in rows], [100*r['fraction'] for r in rows], linestyle=style,
                    marker=marker, color=color, label=label, linewidth=1.8, markersize=4.5)
    ax.set(xticks=[0,2,8,32], xlabel='Later arrivals before publishing a completion',
           ylabel='Eligible requests in the released trace (%)', ylim=(-.6,23))
    ax.legend(frameon=False, loc='center', bbox_to_anchor=(.56,.31), fontsize=8, ncol=2)
    ax = axes[1]
    clean(ax, 'When the queue asks for a donor choice')
    results = read('arrival-pattern-results')['summaries']
    order = ('regular','exponential','groups_of_four','ragpulse_timing')
    x = np.arange(len(order))
    for i,(arm,label,color) in enumerate([('count_metadata','Outstanding count',GRAY),
                                         ('remaining_metadata','Estimated remaining work',TEAL)]):
        values = [100*results[t]['means'][arm]['tie_fraction'] for t in order]
        bars=ax.bar(x+(i-.5)*.34,values,width=.32,color=color,label=label)
        ax.bar_label(bars,labels=[f'{v:.1f}' for v in values],fontsize=8,padding=2)
    ax.set(xticks=x, xticklabels=['Regular','Exponential','Groups of 4','RAGPulse'],
           ylim=(0,60),ylabel='Dispatches reaching the donor tie-breaker (%)',xlabel='Arrival pattern at equal mean rate')
    ax.legend(frameon=False,loc='upper center',fontsize=8,ncol=2)
    fig.savefig(Path('figures/kv_overnight_arrivals.png'),dpi=165,facecolor='white')
    plt.close(fig)


if __name__=='__main__':
    main()
    transfer_figure()
    arrival_figure()
