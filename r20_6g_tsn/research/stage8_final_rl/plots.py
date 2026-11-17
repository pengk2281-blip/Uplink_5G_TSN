"""Static evidence figures; no experiment, policy or criterion changes."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .common import *

def main():
    s=read(OUT/'N1_scalability.json');c=read(OUT/'compression.json')
    fig,axes=plt.subplots(1,2,figsize=(13,4.6),constrained_layout=True)
    xs=list(range(len(s['rows'])));tt=[];ss=[];labels=[]
    for r in s['rows']:
        rr=[q for q in r['timing']['rows'] if q['variant']=='B4']
        tt.append(sum(q['teacher']['mean_ns'] for q in rr)/len(rr)/1e6)
        ss.append(sum(q['student']['mean_ns'] for q in rr)/len(rr)/1e6)
        labels.append(f"N={r['N']}\nA:B={r['A']}:{r['N']-r['A']}")
    ax=axes[0];ax.plot(xs,tt,'o-',label='Structured teacher',color='#264653');ax.plot(xs,ss,'o-',label='Frozen B4 student',color='#e76f51')
    ax.set_xticks(xs,labels,fontsize=8);ax.set_ylabel('Complete inference, ms');ax.grid(alpha=.2);ax.legend(fontsize=9)
    ax.set_title('Scale audit: fixed resources and contracts\nAll B4 scale cells failed registered NI',fontsize=10)
    ax=axes[1];bottom=[0.]*len(c['rows']);x=list(range(len(bottom)))
    stages=[('H removed','raw_slots','H_slots','#457b9d'),('Dominance removed','H_slots','dominance_slots','#a8dadc'),('G ranking removed','dominance_slots','reasonable_slots','#f4a261')]
    for label,a,b,color in stages:
        vals=[100*(r['census'][a]-r['census'][b])/r['census']['raw_slots'] for r in c['rows']]
        ax.bar(x,vals,bottom=bottom,label=label,color=color);bottom=[a+b for a,b in zip(bottom,vals)]
    vals=[100*r['census']['reasonable_slots']/r['census']['raw_slots'] for r in c['rows']]
    ax.bar(x,vals,bottom=bottom,label='Remaining reasonable slots',color='#e9c46a')
    ax.set_xticks(x,[r['config'].split('/')[-1].replace('dev-','') for r in c['rows']],rotation=25,ha='right',fontsize=8)
    ax.set_ylabel('Raw action slots, %');ax.set_ylim(0,105);ax.legend(fontsize=8,loc='upper left',bbox_to_anchor=(1,1))
    ax.set_title('Teacher reasonable-set census (G is a soft prior)\nNear-tie freedom is not a demonstrated RL benefit',fontsize=10)
    fig.suptitle('Stage 8C-Final-RL | Three frozen policy seeds; no policy updates',fontsize=12)
    fig.savefig(OUT/'final_evidence.png',dpi=200);plt.close(fig)
    print('Final scientific figure generated',flush=True)

if __name__=='__main__':main()
