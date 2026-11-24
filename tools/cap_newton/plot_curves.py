"""Draw matched training and validation trajectories for all four bottle-cap policies."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

def plot(root):
    colors={'open':'#166a96','close':'#ad552a'}
    fig,(loss,val)=plt.subplots(1,2,figsize=(11,4.6))
    for direction in ('open','close'):
        for variant in ('core','expanded'):
            folder=root/(direction+'-'+variant)
            logged={}
            for line in (folder/'train.log').read_text().splitlines():
                if line.startswith('{"step":'):
                    row=json.loads(line);logged[row['step']]=row['weighted_mse']
            steps=sorted(logged);y=[logged[s] for s in steps]
            trend=[sum(y[max(0,i-49):i+1])/min(50,i+1) for i in range(len(y))]
            style=dict(color=colors[direction],ls='-' if variant=='core' else '--',lw=1.7)
            loss.plot(steps,trend,label=f'{direction.capitalize()} · {variant}',**style)
            sel=json.loads((folder/'selection.json').read_bytes());points=sorted((int(k),s) for k,s in sel['scores'].items())
            val.plot(*zip(*points),marker='o',ms=4,**style)
            selected=sel['step'];val.scatter([selected],[sel['scores'][str(selected)]],s=60,facecolor='white',edgecolor=colors[direction],zorder=5)
    loss.set_yscale('log');loss.set_title('Training loss');loss.set_ylabel('Weighted MSE · rolling mean')
    val.set_title('Validation on successful demonstrations');val.set_ylabel('Weighted error relative to hold')
    val.axhline(1,color='#555555',lw=.9);val.text(29500,1.003,'Hold',ha='right',fontsize=8)
    for ax in (loss,val):
        ax.set_xlabel('Optimizer updates');ax.xaxis.set_major_formatter(FuncFormatter(lambda v,_:f'{int(v/1000)}k' if v else '0'))
        ax.grid(alpha=.18);ax.spines[['top','right']].set_visible(False)
    handles,labels=loss.get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',ncol=4,frameon=False,bbox_to_anchor=(.5,.04))
    fig.text(.5,.01,'Loss is smoothed over 50 log entries. Hollow markers identify the selected validation checkpoint for each run.',ha='center',fontsize=8,color='#444444')
    fig.tight_layout(rect=(0,.15,1,1));fig.savefig(root/'training_curves.png',dpi=160);plt.close(fig)
if __name__=='__main__':
    import sys
    plot(Path(sys.argv[1]))
