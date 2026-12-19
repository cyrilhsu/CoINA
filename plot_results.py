"""Generate reproducible error-bar plots from seed-level benchmark results."""
import argparse
import csv
from pathlib import Path
import statistics as st

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter


def plot_results(source, output):
    with open(source, newline='') as f:
        rows = list(csv.DictReader(f))
    widths = sorted({int(r['width']) for r in rows})
    models = ['standard', 'coina']
    colors = ['#2A64AF', '#208A70']
    labels = ['Conventional cross-attention', 'CoINA']
    seeds = {int(r['seed']) for r in rows}
    keys = [(r['model'], int(r['width']), int(r['seed'])) for r in rows]
    expected = {(m,h,s) for m in models for h in widths for s in seeds}
    assert len(keys) == len(set(keys)) and set(keys) == expected
    assert len(seeds) >= 2
    oracle = 100 * float(rows[0]['oracle_accuracy'])
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), sharey=True)
    for model, label, color, offset, marker in zip(models, labels, colors, [-.06,.06], ['o','s']):
        groups = [[r for r in rows if r['model']==model and int(r['width'])==h] for h in widths]
        acc = [[float(r['test_accuracy'])*100 for r in g] for g in groups]
        means = [st.mean(a) for a in acc]
        stds = [st.stdev(a) for a in acc]
        counts = [int(g[0]['params']) for g in groups]
        for ax,x in zip(axes,[[i+offset for i in range(len(widths))],counts]):
            ax.errorbar(x,means,yerr=stds,fmt=marker+'-',color=color,markersize=6,
                        linewidth=2,elinewidth=1.6,capsize=4,capthick=1.4,label=label,zorder=3)
    axes[0].set_xticks(range(len(widths)),[str(h) for h in widths])
    axes[0].set_xlabel('Hidden dimension')
    axes[0].set_ylabel('Test accuracy (%)')
    axes[0].set_title('At matching hidden dimensions',loc='left',fontweight='semibold')
    axes[1].set_xscale('log')
    axes[1].set_xlabel('Trainable parameters (log scale)')
    axes[1].set_title('At actual parameter counts',loc='left',fontweight='semibold')
    if widths == [8, 16, 32, 64]:
        axes[1].set_xticks([3000,6000,10000,30000,60000])
    axes[1].xaxis.set_major_formatter(FuncFormatter(lambda x,pos:f'{x/1000:g}k'))
    for ax in axes:
        ax.axhline(oracle,color='#5D6A75',linestyle='--',linewidth=1.4,label=f'Bayes reference ({oracle:.2f}%)')
        ax.axhline(12.5,color='#9C9C9C',linestyle=':',linewidth=1.2,label='Random baseline (12.5%)')
        ax.set_ylim(0,100)
        ax.set_yticks(range(0,101,20))
        ax.grid(axis='y',color='#d9dfe5',alpha=.7)
        ax.set_axisbelow(True)
        ax.spines[['top','right']].set_visible(False)
        ax.spines[['bottom','left']].set_color('#aab2bd')
    handles, legend_labels = axes[0].get_legend_handles_labels()
    order = [legend_labels.index(x) for x in labels+[f'Bayes reference ({oracle:.2f}%)','Random baseline (12.5%)']]
    fig.legend([handles[i] for i in order],[legend_labels[i] for i in order],loc='lower center',
               ncol=4,fontsize=9,frameon=False,bbox_to_anchor=(0.5,.015))
    fig.suptitle('Query-conditioned candidate selection',fontsize=16,fontweight='bold',y=.99)
    fig.text(.5,.925,f'Mean ± 1 sample standard deviation across {len(seeds)} training seeds',ha='center',fontsize=10,color='#53606d')
    fig.tight_layout(rect=(0,.10,1,.88))
    output=Path(output)
    for suffix in ['.png','.svg']:
        fig.savefig(output.with_suffix(suffix),dpi=220,bbox_inches='tight',facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('source',type=Path)
    p.add_argument('--output',type=Path,default=Path('accuracy_vs_parameters'))
    args=p.parse_args()
    plot_results(args.source,args.output)
