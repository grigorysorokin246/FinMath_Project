"""Final experiment figures."""
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from .runs import METRICS

LABELS = {'expected_shortfall_95':'Expected shortfall 95% (%)',
          'maximum_drawdown':'Maximum drawdown (%)',
          'forced_liquidation_volume':'Forced sales / initial holdings (%)',
          'margin_calls':'Margin calls per run', 'margin_call_days':'Days with margin calls',
          'mean_active_contracts':'Mean active contracts'}


def scale(metric):
    return 100 if metric in METRICS else 1


def save(fig, path):
    fig.tight_layout()
    fig.savefig(path,dpi=160,bbox_inches='tight')
    plt.show()
    plt.close(fig)


def margin_curves(summary, metrics, path):
    fig,axes = plt.subplots(1,len(metrics),figsize=(5*len(metrics),4.3),squeeze=False)
    for ax,metric in zip(axes[0],metrics):
        for model,sub in summary[summary.metric==metric].groupby('model'):
            sub = sub.sort_values('margin_coefficient')
            x = 100*sub.margin_coefficient.to_numpy()
            f = scale(metric)
            line, = ax.plot(x,f*sub['mean'],marker='o',label=f'Model {model}')
            ax.fill_between(x,f*sub.ci_low,f*sub.ci_high,alpha=.16,color=line.get_color())
        ax.set(xlabel='Margin coefficient (%)',ylabel=LABELS[metric],xticks=[10,15,20,25,30])
        ax.grid(alpha=.2)
        ax.legend()
    save(fig,path)


def distribution_diagnostics(frame, model, path):
    fig,axes = plt.subplots(3,4,figsize=(15,10))
    for i,metric in enumerate(METRICS):
        for j,m in enumerate((.15,.25)):
            x = frame.loc[(frame.model==model)&(frame.margin_coefficient==m),metric].to_numpy()*scale(metric)
            ax = axes[i,2*j]
            ax.hist(x,bins=12,edgecolor='white')
            ax.set_title(f'{LABELS[metric]} | m={m:.0%}',fontsize=9)
            ax.set_ylabel('Runs')
            ax = axes[i,2*j+1]
            if np.ptp(x)>0:
                stats.probplot(x,dist='norm',plot=ax)
                ax.set_title(f'Normal Q–Q | m={m:.0%}',fontsize=9)
            else:
                ax.text(.5,.5,'Constant sample\nQ–Q not informative',ha='center',va='center',transform=ax.transAxes)
                ax.set_axis_off()
    fig.suptitle(f'Model {model}: distribution diagnostics (50 independent runs per margin)')
    save(fig,path)


def buffer_curves(summary, metrics, path):
    fig,axes = plt.subplots(1,len(metrics),figsize=(5*len(metrics),4.3),squeeze=False)
    for ax,metric in zip(axes[0],metrics):
        for margin,sub in summary[summary.metric==metric].groupby('margin_coefficient'):
            sub=sub.sort_values('buffer_fraction')
            x=100*sub.buffer_fraction.to_numpy()
            f=scale(metric)
            line,=ax.plot(x,f*sub['mean'],marker='o',label=f'Margin {margin:.0%}')
            ax.fill_between(x,f*sub.ci_low,f*sub.ci_high,alpha=.16,color=line.get_color())
        ax.set(xlabel='Liquidity buffer (%)',ylabel=LABELS[metric],xticks=[2.5,5,10,15,20])
        ax.grid(alpha=.2)
        ax.legend()
    save(fig,path)


def contrast_curves(contrasts,path):
    fig,axes=plt.subplots(1,3,figsize=(15,4.2))
    for ax,metric in zip(axes,METRICS):
        sub=contrasts[contrasts.metric==metric].sort_values('buffer_fraction')
        x=100*sub.buffer_fraction.to_numpy()
        ax.plot(x,100*sub.difference,marker='o')
        ax.fill_between(x,100*sub.ci_low,100*sub.ci_high,alpha=.18)
        ax.axhline(0,color='black',lw=1,ls='--')
        ax.set(xlabel='Liquidity buffer (%)',ylabel=LABELS[metric]+' difference',xticks=[2.5,5,10,15,20])
        ax.grid(alpha=.2)
    fig.suptitle('Margin 25% minus margin 15%: pointwise 95% bootstrap intervals')
    save(fig,path)
