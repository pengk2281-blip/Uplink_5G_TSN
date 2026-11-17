from itertools import combinations
import hashlib
from copy import deepcopy
from statistics import mean
from rl_training.stage8c4g_residual import Fit,np
from rl_training.stage8c4f_approximator import guidance
from .common import *

def measure(rows,pred):
    ev=[];pairs=[];signs=[];xe=[];ue=[]
    for r in rows:
        p=pred[r['id']];g=guidance(r,p,'O1');t=np.asarray(r['G']);legal=r['legal'];a=legal[int(np.argmax(g[legal]))];reg=float(max(t[legal])-t[a]);span=r['span']
        err=abs(p-np.asarray(r['target']));xe.extend(err[:,:,0].flatten());ue.extend(err[:,np.asarray(r['features']['time_masks']),1].flatten())
        for aa,bb in combinations(legal,2):
            dt=t[aa]-t[bb]
            if abs(dt)>1e-8:pairs.append(bool((g[aa]-g[bb])*dt>0))
        idle=r['features']['action_ids'].index('idle')
        for aa in legal:
            if abs(t[aa]-t[idle])>1e-8:signs.append(bool((g[aa]-g[idle])*(t[aa]-t[idle])>0))
        order=sorted(legal,key=lambda a:-g[a]);top2=max(t[legal])-max(t[order[:2]])<=1e-8
        ev.append(dict(id=r['id'],correct=reg<=1e-8,regret=reg,span=span,gap=r['gap'],
            gap_normalized_regret=reg/r['gap'] if r['gap'] is not None and r['gap']>1e-8 else None,
            top2=bool(top2),selected=r['features']['action_ids'][a],strata=r['strata'],analytic=r['analytic_exact']))
    def summary(e):
        nr=[v['gap_normalized_regret'] for v in e if v['gap_normalized_regret'] is not None]
        return dict(n=len(e),top1=mean(v['correct'] for v in e) if e else None,top2=mean(v['top2'] for v in e) if e else None,
            mean_regret=mean(v['regret'] for v in e) if e else None,max_regret=max((v['regret'] for v in e),default=None),
            selected_high_regret_error=mean(v['regret']>.1+1e-8 for v in e) if e else None,
            gap_normalized_regret=mean(nr) if nr else None)
    return dict(overall=summary(ev),strata={k:summary([e for e in ev if e['strata'][k]]) for k in ('nontrivial','opportunity_sensitive','near_tie','high_regret')},
        clearly_separated=summary([e for e in ev if e['gap'] is not None and e['gap']>.05]),
        pairwise_accuracy=mean(pairs) if pairs else None,pairwise_n=len(pairs),guidance_sign=mean(signs) if signs else None,
        X_MAE=float(mean(xe)),U_T_MAE=float(mean(ue)) if ue else None,
        regret_weighted_accuracy=sum(e['span']*e['correct'] for e in ev)/sum(e['span'] for e in ev) if sum(e['span'] for e in ev) else None,events=ev)

def main():
    d=read(OUT/'dataset.json');records=[]
    if read(OUT/'structure_audit.json')['graph_false_negative']:raise ValueError('Graph No-Go; cannot fit')
    write('supervised_entry.json',dict(dataset_sha=sha(OUT/'dataset.json'),protocol_sha=sha(ROOT/'docs/STAGE8C4G_PROTOCOL.md'),updates=240,search=False))
    for residual in (False,True):
        record=dict(target='residual' if residual else 'full',corpora={},fits=[])
        for corpus in ('development','teacher'):
            rows=d[corpus];folds=sorted({r['group'] for r in rows}) if corpus=='development' else list(range(5));predictions={};scored=[]
            for fold in folds:
                test=lambda r:r['group']==fold if corpus=='development' else int(hashlib.sha256(r['group'].encode()).hexdigest()[:8],16)%5==fold
                valid=[r for r in rows if test(r)];geoms={r['geometry'] for r in valid}
                pool=[r for r in rows if not test(r)]+d['supplement']
                pool=[r for r in pool if r['geometry'] not in geoms and not r['analytic_exact']]
                groups=sorted({r['group'] for r in pool},key=lambda g:hashlib.sha256(g.encode()).hexdigest());calgroups=set(groups[:max(1,len(groups)//5)])
                train=[r for r in pool if r['group'] not in calgroups];cal=[r for r in pool if r['group'] in calgroups]
                fit=Fit(train,residual);pcal=fit.predict(cal)
                ex=max(float(abs(pcal[r['id']][:,:,0]-np.asarray(r['target'])[:,:,0]).max()) for r in cal)
                eu=max(float(abs(pcal[r['id']][:,:,1]-np.asarray(r['target'])[:,:,1]).max()) for r in cal)
                pred=fit.predict(valid);predictions.update(pred);scored.extend(valid)
                record['fits'].append(dict(corpus=corpus,fold=fold,fit_rows=len(train),validation_rows=len(valid),calibration_rows=len(cal),
                    parameters=fit.params,losses=fit.losses,updates=240,geometry_overlap=0,calibration=dict(eX=ex,eU=eu),
                    train_groups=sorted({r['group'] for r in train}),valid_groups=sorted({r['group'] for r in valid})))
                print('4G supervised',record['target'],corpus,fold,'train',len(train),'valid',len(valid),flush=True)
            record['corpora'][corpus]=measure(scored,predictions)
            write(f'predictions/{record["target"]}_{corpus}.json',{k:v.tolist() for k,v in predictions.items()})
        write('models/'+record['target']+'.json',record);records.append(record)
    write('comparison.json',dict(results=records,fits=22,hyperparameter_search=False,policy_updates=0,
        residual_retained_as_approximation_claim=False))
    # Fixed final fits for intervention/permutation/latency only, no CV claim.
    pool=[r for r in d['development']+d['teacher']+d['supplement'] if not r['analytic_exact']]
    mech=[]
    for residual in (False,True):
        name='residual' if residual else 'full';fit=Fit(pool,residual);fit.save(OUT/(name+'_supervised_diagnostic.pt'))
        p=fit.predict(d['core']+d['intervention']);write('predictions/'+name+'_mechanism.json',{k:v.tolist() for k,v in p.items()})
        r=d['core'][4];perm=deepcopy(r);s=perm['features'];n=len(s['flows']);order=list(reversed(range(n)));inv={old:new for new,old in enumerate(order)}
        for k in ('flows','flow_ids','counts','time_masks','periods','Z','Y_T'):s[k]=[s[k][i] for i in order]
        s['action_flow']=[inv[j] if j>=0 else -1 for j in s['action_flow']]
        for k in ('graph','graph_direct'):s[k]=[[s[k][i][j] for j in order] for i in order]
        perm['local']=np.asarray(r['local'])[:,order].tolist()
        if perm['analytic_output'] is not None:perm['analytic_output']=np.asarray(r['analytic_output'])[:,order].tolist()
        before=fit.predict([r])[r['id']];after=fit.predict([perm])[r['id']]
        restored=Fit.load(OUT/(name+'_supervised_diagnostic.pt'),[r])
        debt=deepcopy(r);debt['features']['Z']=[1e6]*n;debt['features']['Y_T']=[1e6]*n
        mech.append(dict(target=name,parameters=fit.params,permutation=bool(np.allclose(before[:,order],after,atol=1e-6,rtol=1e-6)),
            save_load_equal=bool(np.array_equal(before,restored.predict([r])[r['id']])),
            O_debt_invariant=bool(np.array_equal(before,fit.predict([debt])[r['id']])),supervised_steps=240))
    write('model_integrity.json',mech)

if __name__=='__main__':main()
