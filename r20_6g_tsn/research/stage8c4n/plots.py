"""Standalone research figures; no policy or analysis changes."""
from rl_training.stage8c4n_reporting import np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .common import *
from .analyze import num

def main():
    a=read(OUT/'analysis.json');c=read(CONFIG)
    colors=dict(zip(c['variants'],['#7f7f7f','#dd8452','#937860','#55a868','#4c72b0','#8172b3','#c44e52']))
    fig,axes=plt.subplots(2,2,figsize=(11,7),constrained_layout=True)
    for ax,key,title in zip(axes.flat,('on_time_ratio','average_excess','worst_flow_miss','time_excess'),
                           ('Validation on-time delivery','Validation positive SLA excess','Validation worst-flow miss','Validation availability excess')):
        for v in c['variants']:
            values=np.array([[q['validation'][key] for q in a['learning_curves'] if q['variant']==v and q['seed']==seed] for seed in c['seeds']])*100
            mean=values.mean(0);sd=values.std(0,ddof=1);x=np.array(c['evaluation_episodes'])
            ax.plot(x,mean,label=v,color=colors[v],marker='o',lw=1.8)
            ax.fill_between(x,mean-sd,mean+sd,color=colors[v],alpha=.10)
        ax.axhline(num(a['teacher_validation'][key])*100,color='black',ls='--',lw=1.2,label='Teacher')
        ax.set_title(title,fontsize=11);ax.set_xlabel('Registered update episodes');ax.set_ylabel('%');ax.grid(alpha=.2)
    axes[0,0].legend(ncol=4,fontsize=8)
    fig.suptitle('Stage 8C-4N | Fixed development tapes, mean ± policy-seed SD\nUpdate-budget axis; teacher collection cost reported separately',fontsize=12)
    fig.savefig(OUT/'learning_curves.png',dpi=220);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,4),constrained_layout=True)
    for ax,key,title in zip(axes,('sum_t_Z','sum_t_Y_ticks'),('Training average-deadline debt','Training availability debt')):
        for v in c['variants']:
            if v=='B5':continue
            vals=[]
            for seed in c['seeds']:
                vals.append([read(OUT/v/f'seed{seed}'/f'trajectory{j+1}.json')['debt'][key] for j in range(c['episodes'])])
            mean=np.array(vals).mean(0)
            ax.plot(np.arange(1,7),mean,label=v,color=colors[v],marker='o',lw=1.8)
        ax.set_title(title,fontsize=11);ax.set_xlabel('Episode (normal, joint, stress repeated)');ax.set_ylabel('Sum Z packet debt' if key=='sum_t_Z' else 'Sum Y tick debt')
        ax.grid(alpha=.2);ax.legend(ncol=3,fontsize=8)
    fig.suptitle('Stage 8C-4N | No outcome-driven tuning; BC has no own training trajectory',fontsize=12)
    fig.savefig(OUT/'training_debt.png',dpi=220);plt.close(fig)
    print('Scientific figures exported',flush=True)

if __name__=='__main__':main()
