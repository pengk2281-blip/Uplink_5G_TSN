"""Reporting only: static scientific evidence plot, no inference/training changes."""
from fractions import Fraction as F
from .common import *

def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    f=read(OUT/'freedom.json');core=read(OUT/'core_C1.json');p=read(OUT/'prospective_analysis.json')
    fig,axes=plt.subplots(1,3,figsize=(16,5.6),gridspec_kw={'width_ratios':[1.65,1,1]})
    ss=configurations();xx=[];hh=[];nd=[]
    for s in ss:
        rows=[r for r in f['rows'] if r['scenario']==s['id']];n=sum(r['decisions'] for r in rows)
        xx.append(s['id'].replace('4j-','').replace('class-separated','sep').replace('continuous','cont'))
        hh.append(100*sum(r['H_multi'] for r in rows)/n);nd.append(100*sum(r['ND_multi'] for r in rows)/n)
    axes[0].barh(range(len(xx)),hh,label='HFR',color='#ccdbe7');axes[0].plot(nd,range(len(xx)),'o',color='#155c87',label='SFR')
    axes[0].set_yticks(range(len(xx)),xx,fontsize=8);axes[0].invert_yaxis();axes[0].set_xlabel('Fraction of all UL decisions (%)');axes[0].legend(fontsize=8)
    axes[0].set_title('All 16 development F/B configurations')
    rows=[r for r in core['rows'] if r['retained']]
    for q in rows:
        x=float(F(q['vector'][0]));y=float(F(q['vector'][4]));label='B / C' if q['action']=='B' else q['action']
        if q['action']=='C':continue
        axes[1].scatter(x,y,s=90,color='#b33b35' if q['known_core_error'] else '#155c87')
        axes[1].annotate(label,(x,y),xytext=(5,7),textcoords='offset points')
    axes[1].set_xlim(.962,1.004);axes[1].set_ylim(.785,1.01);axes[1].set_xlabel('Expected known service X_A');axes[1].set_ylabel('Expected known service X_C')
    axes[1].set_title('C1: incomparable retained actions');axes[1].text(.05,.05,'A retained; teacher regret = 0.30438\nPareto set does not guarantee C1 safety',transform=axes[1].transAxes,fontsize=8)
    names=['Sampled roots','Stable differences','Safe winner','RFR confirmed'];vals=[p['roots'],p['long_difference_roots'],p['actionable_roots'],p['confirmed_RFR_roots']]
    axes[2].bar(range(4),vals,color=['#8499a8','#155c87','#528985','#b33b35']);axes[2].set_xticks(range(4),names,rotation=35,ha='right',fontsize=8)
    for i,n in enumerate(vals):axes[2].text(i,n+.5,str(n),ha='center')
    axes[2].set_title('Prospective three-CRN sample');axes[2].set_ylabel('Root states');axes[2].text(.02,.88,'Sample zero is not population zero',transform=axes[2].transAxes,fontsize=8)
    fig.suptitle('Stage 8C-Gated: structural freedom and training admission',fontsize=14);fig.tight_layout()
    fig.savefig(OUT/'gated_evidence.png',dpi=170);plt.close(fig)

if __name__=='__main__':main()
