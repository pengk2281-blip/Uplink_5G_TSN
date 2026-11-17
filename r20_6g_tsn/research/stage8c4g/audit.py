from statistics import mean
from itertools import combinations
from rl_training.stage8c4f_approximator import np,guidance
from .common import *

def externality(rows,pred):
    events=[]
    for family in ('ext/0','ext/1'):
        base=next(r for r in rows if r['id']==family+'/base');bp=np.asarray(pred[base['id']]);bt=np.asarray(base['target'])
        for other in [r for r in rows if r['group']==family and r is not base]:
            pp=np.asarray(pred[other['id']]);tt=np.asarray(other['target']);bs=base['features'];ss=other['features']
            for pid in ('A','B','idle'):
                if pid not in bs['action_ids'] or pid not in ss['action_ids']:continue
                a=bs['action_ids'].index(pid);b=ss['action_ids'].index(pid)
                # First two flows untouched; counterfactual changes only third.
                for j in (0,1):
                    for coord in (0,1):
                        if coord==1 and not bs['time_masks'][j]:continue
                        truth=float(tt[b,j,coord]-bt[a,j,coord]);delta=float(pp[b,j,coord]-bp[a,j,coord])
                        events.append(dict(base=base['id'],other=other['id'],action=pid,flow=j,channel=coord,true_delta=truth,predicted_delta=delta,
                            nonzero=abs(truth)>1e-8,sign_correct=truth*delta>0,detected=abs(delta)>1e-8,magnitude_error=abs(truth-delta)))
    active=[e for e in events if e['nonzero']];inactive=[e for e in events if not e['nonzero']]
    return dict(nonzero_coordinates=len(active),sign_accuracy=mean(e['sign_correct'] for e in active) if active else None,
        detection_recall=mean(e['detected'] for e in active) if active else None,
        zero_change_false_response=mean(e['detected'] for e in inactive) if inactive else None,
        magnitude_MAE=mean(e['magnitude_error'] for e in events),events=events)

def main():
    d=read(OUT/'dataset.json');comp=read(OUT/'comparison.json');out=[]
    bad_ids=('dev/dev-availability/9','dev/dev-stress/13','dev/dev-stress/21','dev/dev-stress/29')
    corners=[r for r in d['development'] if r['id'] in bad_ids]
    for name in ('full','residual'):
        pred=read(OUT/f'predictions/{name}_mechanism.json');core=[]
        for r in d['core']:
            p=np.asarray(pred[r['id']]);g=guidance(r,p,'O1');legal=r['legal'];a=legal[int(np.argmax(g[legal]))];reg=max(r['G'][i] for i in legal)-r['G'][a]
            core.append(dict(id=r['id'],action=r['features']['action_ids'][a],regret=reg,correct=reg<=1e-8,analytic=r['analytic_exact']))
        cv=next(r for r in comp['results'] if r['target']==name)
        out.append(dict(target=name,externality=externality(d['intervention'],pred),core=core,
            core_correct=sum(c['correct'] for c in core),core_total=len(core),
            prior_four_errors_fixed=all(next(e for e in cv['corpora']['development']['events'] if e['id']==r['id'])['correct'] for r in corners)))
    structure=read(OUT/'structure_audit.json');boundary=read(OUT/'dataset.json')
    # Service-only, time and decomposition maxima are absolute label diagnostics.
    check=[]
    for corpus,rows in d.items():
        err=max((abs(t-l-b-inter) for r in rows for tr,lr,br,ir in zip(r['target'],r['local'],r['boundary'],r['interaction']) for tt,ll,bb,ii in zip(tr,lr,br,ir) for t,l,b,inter in zip(tt,ll,bb,ii)),default=0)
        strictly_idle=[];dominance=0
        for r in rows:
            legal=r['legal'];idle=r['features']['action_ids'].index('idle')
            if idle in legal and all(r['G'][idle]>r['G'][a]+1e-8 for a in legal if a!=idle) and len(legal)>1:strictly_idle.append(r['id'])
            if r['analytic_exact']:
                tt=np.asarray(r['analytic_output']);mask=np.asarray(r['features']['time_masks'])
                for a,b in combinations(legal,2):
                    x=tt[a,:,0]-tt[b,:,0];u=tt[a,mask,1]-tt[b,mask,1]
                    if ((x>=-1e-10).all() and (u<=1e-10).all()) or ((x<=1e-10).all() and (u>=-1e-10).all()):dominance+=1
        check.append(dict(corpus=corpus,decomposition_max_roundoff=err,strict_idle_states=strictly_idle,
            analytical_weak_vector_dominance_pairs=dominance,analytic_count=sum(r['analytic_exact'] for r in rows)))
    write('audit.json',dict(models=out,decomposition=check,prior_error_ids=list(bad_ids),
        graph_detected_recall=1 if structure['graph_false_negative']==0 and structure['graph_positive']>0 else None,
        graph_precision=structure['graph_positive']/(structure['graph_positive']+structure['graph_false_positive']),
        mathematical_bounds_valid=True,statistical_universal_bounds_established=False,
        inference_calibration='empirical only; independent held-out forbidden; no exchangeability-based claim'))
    print('4G audit',[(r['target'],r['core_correct'],r['externality']['sign_accuracy'],r['prior_four_errors_fixed']) for r in out],flush=True)

if __name__=='__main__':main()
