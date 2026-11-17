"""Preregistered supervised targets/models, group validation and causal fallback."""
from fractions import Fraction as F
from itertools import combinations
from statistics import mean
from dataclasses import replace
import hashlib
from time import perf_counter_ns
from rl_training.stage8c4f_approximator import public_state,fingerprint,samples,Fitted,reconstruct,guidance,np,MODEL
from r20_6g_tsn.research.stage8c3c.test_structured import fixture
from .common import *

def build_row(rid,group,ob,ct,op,override=None):
    s=public_state(ob,ct,op.depth,override)
    if (s['action_ids'],s['mask'],s['H'],s['time_masks'])!=(op.action_ids,op.legal_mask,op.H,op.time_masks):raise ValueError('cheap public H/mask mismatch '+rid)
    target=[[[float(x),float(u/v.contract.period)] for x,u,v in zip(xx,uu,ob.flows)] for xx,uu in zip(op.X,op.U)]
    truth=[sum(float(v.Z)*p[0]-float((v.Y or 0)/v.contract.period)*p[1] for v,p in zip(ob.flows,row)) for row in target]
    legal=[a for a,k in enumerate(s['mask']) if k];g=[truth[a] for a in legal];rank=sorted(g,reverse=True)
    span=max(g)-min(g);gap=rank[0]-rank[1] if len(rank)>1 else None
    debt=[s['Z'][s['action_flow'][a]] if s['action_flow'][a]>=0 else 0 for a in legal]
    ad=legal[max(range(len(legal)),key=debt.__getitem__)]
    sensitive=truth[ad]<max(g)-1e-8
    nontrivial=len(legal)>1 and span>1e-8
    near=gap is not None and 1e-8<gap<=.05
    part='H_locked' if len(legal)==1 else 'opportunity_sensitive' if sensitive else 'near_tie' if near else 'nontrivial_other' if nontrivial else 'zero_span'
    return dict(id=rid,group=group,tick=ct.tick,features=s,target=target,G=truth,
        geometry=fingerprint(s),legal=legal,span=span,gap=gap,partition=part,
        strata=dict(nontrivial=nontrivial,opportunity_sensitive=sensitive,near_tie=near,high_regret=span>=.1,
            conflict_union=nontrivial or sensitive or near),exact_ns=op.elapsed_ns,
        nodes=op.nodes,branches=op.branches)

def datasets():
    dev=[]
    for t in read(DEV):
        for k,r in enumerate(read(OLD/f'forward/42/{t["id"]}.json')['rule']):
            ob,ct,op=restore(r);dev.append(build_row('dev/'+t['id']+'/'+str(k),t['id'],ob,ct,op))
    teachers=[]
    for k,r in enumerate(read(ROOT/'artifacts/stage8c_guidance/opportunity_evidence.json')['enumeration']):
        ob,ct,op=fixture(deadlines=tuple(r['deadlines']),z=tuple(F(v) for v in r['weights']),attempts=tuple(r['initial_attempts']),L=r['opportunities'])
        ops=tuple(q for q in MODEL.opportunities(max(r['deadlines'])) if q.start_tick>=ct.tick)[:r['opportunities']]
        row=build_row('teacher/'+str(k),'',ob,ct,op,ops)
        row['group']='geom/'+row['geometry'];teachers.append(row)
    supplement=[]
    for nf in (2,4,6,8):
        for pattern in range(8):
            for timehistory in (0,1):
                origin=122880;dd=(30720,56400,61440,80640)
                deadlines=tuple(origin+dd[(j+pattern)%4] for j in range(nf))
                attempts=tuple((j+pattern//4)%2 for j in range(nf));classes=tuple('A' if j%2==0 else 'B' for j in range(nf))
                first=tuple(origin-61440 if timehistory and c=='A' else None for c in classes)
                ob,ct,op=fixture(deadlines=deadlines,z=tuple(1+(j%3) for j in range(nf)),
                    y=tuple(61440*timehistory if c=='A' else 0 for c in classes),classes=classes,origin=origin,attempts=attempts,first=first)
                row=build_row(f'supp/{nf}/{pattern}/{timehistory}','',ob,ct,op)
                row['group']='supp/'+row['geometry'];supplement.append(row)
    write('dataset.json',dict(development=dev,teacher=teachers,supplement=supplement,
        labels_generated_without_future_truth=True,policy_episodes_generated=0,
        teacher_geometry_count=len({r['geometry'] for r in teachers}),supplement_count=64))
    print('Causal dataset:',len(dev),'development,',len(teachers),'teacher,',len(supplement),'supplement',flush=True)

def rows_pred(fit,rows,target):
    data=samples(rows,target,with_labels=False);p=fit.predict(data)
    return reconstruct(rows,data,p,target)

def calibration(fit,rows,target):
    pred=rows_pred(fit,rows,target)
    if target=='O1':
        return dict(
            eX=max(float(abs(pred[r['id']][:,:,0]-np.asarray(r['target'])[:,:,0]).max()) for r in rows),
            eU=max(float(abs(pred[r['id']][:,:,1]-np.asarray(r['target'])[:,:,1]).max()) for r in rows))
    # O3 scores have arbitrary positive scale; a score-error envelope is only
    # an empirical diagnostic, never interpreted as a calibrated probability.
    return dict(eG=max(float(abs(guidance(r,pred[r['id']],target)-np.array(r['G'])).max()) for r in rows))

def summary(rows,pred,target):
    events=[];xe=[];ue=[];signs=[];g_signs=[]
    for r in rows:
        s=r['features'];true=np.array(r['G']);guess=guidance(r,pred[r['id']],target);legal=r['legal']
        a=legal[int(np.argmax(guess[legal]))];best=max(true[legal]);regret=float(best-true[a]);correct=regret<=1e-8
        span=r['span'];bound=None
        if target=='O1':
            err=abs(pred[r['id']]-np.asarray(r['target']));xe.extend(err[:,:,0].flatten().tolist())
            ue.extend(err[:,np.array(s['time_masks']),1].flatten().tolist())
        error=float(max(abs(guess[legal]-true[legal])))
        ranks=sorted(guess[legal],reverse=True);predgap=float(ranks[0]-ranks[1]) if len(ranks)>1 else None
        cal=r['calibration']
        envelope=cal['eX']*sum(s['Z'])+cal['eU']*sum(s['Y_T']) if target=='O1' else cal['eG']
        uncertain_time=any(not k and v[14]>0 for k,v in zip(s['time_masks'],s['flows']))
        fallback=len(legal)>1 and (predgap<=2*envelope or len(s['flows'])>r['max_training_flows'] or uncertain_time)
        # Decision safeguard does NOT query validation truth/error/gap.
        selected_hybrid=legal[int(np.argmax(true[legal]))] if fallback else a
        for aa,bb in combinations(legal,2):
            delta=true[aa]-true[bb];gg=guess[aa]-guess[bb]
            if abs(delta)>1e-8:signs.append(bool(abs(gg)>1e-8 and np.sign(gg)==np.sign(delta)))
        idle=s['action_ids'].index('idle')
        for aa in legal:
            delta=true[aa]-true[idle];gg=guess[aa]-guess[idle]
            if abs(delta)>1e-8:g_signs.append(bool(abs(gg)>1e-8 and np.sign(gg)==np.sign(delta)))
        events.append(dict(id=r['id'],group=r['group'],partition=r['partition'],strata=r['strata'],
            correct=correct,regret=regret,span=span,selected=s['action_ids'][a],
            exact_top=s['action_ids'][legal[int(np.argmax(true[legal]))]],
            fallback=fallback,hybrid_correct=float(best-true[selected_hybrid])<=1e-8,
            hybrid_regret=float(best-true[selected_hybrid]),predicted_gap=predgap,empirical_envelope=envelope,
            actual_error=error,offline_sufficient_bound=(r['gap'] is not None and r['gap']>0 and error<r['gap']/2),
            envelope_covered=error<=envelope+1e-8,exact_ns=r['exact_ns']))
    def score(rr):
        return dict(n=len(rr),top1=mean(v['correct'] for v in rr) if rr else None,
            selected_high_regret_error=mean(v['regret']>.1+1e-8 for v in rr) if rr else None,
            mean_regret=mean(v['regret'] for v in rr) if rr else None)
    span=sum(v['span'] for v in events)
    return dict(overall=score(events),strata={k:score([v for v in events if v['strata'][k]]) for k in rows[0]['strata']},
        partitions={k:score([v for v in events if v['partition']==k]) for k in sorted({v['partition'] for v in events})},
        pairwise_sign_accuracy=mean(signs) if signs else None,pairwise_n=len(signs),
        guidance_sign_preservation=mean(g_signs) if g_signs else None,guidance_sign_n=len(g_signs),
        regret_weighted_accuracy=sum(v['span']*v['correct'] for v in events)/span if span else None,
        normalized_regret_saved=1-sum(v['regret'] for v in events)/span if span else None,
        X_MAE=mean(xe) if xe else None,U_over_T_MAE=mean(ue) if ue else None,
        time_channel_error_coordinates=len(ue),
        fallback=dict(rate=mean(v['fallback'] for v in events),count=sum(v['fallback'] for v in events),
            hybrid_top1=mean(v['hybrid_correct'] for v in events),
            hybrid_high_regret_error=mean(v['hybrid_regret']>.1+1e-8 for v in events),
            empirical_envelope_coverage=mean(v['envelope_covered'] for v in events),
            offline_sufficient_states=sum(v['offline_sufficient_bound'] for v in events)),events=events)

def run():
    data=read(OUT/'dataset.json');dev,tea,supp=data['development'],data['teacher'],data['supplement'];all_results=[]
    for target in ('O1','O2','O3'):
        for kind in ('B0','B1','B2'):
            record=dict(target=target,model=kind,corpora={});fit_logs=[]
            for name,rows in (('development',dev),('teacher',tea)):
                folds=sorted({r['group'] for r in rows}) if name=='development' else list(range(5))
                predictions={};scored=[]
                for fold in folds:
                    is_test=lambda r:r['group']==fold if name=='development' else int(hashlib.sha256(r['group'].encode()).hexdigest()[:8],16)%5==fold
                    valid=[r for r in rows if is_test(r)];geoms={r['geometry'] for r in valid}
                    train_candidates=[r for r in rows if not is_test(r)]+supp
                    # Exclude signatures matching validation (including supplemental duplicates).
                    train_candidates=[r for r in train_candidates if r['geometry'] not in geoms]
                    groups=sorted({r['group'] for r in train_candidates},key=lambda g:hashlib.sha256(g.encode()).hexdigest())
                    calgroups=set(groups[:max(1,len(groups)//5)])
                    fitrows=[r for r in train_candidates if r['group'] not in calgroups]
                    calrows=[r for r in train_candidates if r['group'] in calgroups]
                    fit=Fitted(samples(fitrows,target),target,kind);cal=calibration(fit,calrows,target)
                    pred=rows_pred(fit,valid,target);predictions.update(pred)
                    scored.extend([dict(r,calibration=cal,max_training_flows=fit.max_flows) for r in valid])
                    fit_logs.append(dict(corpus=name,fold=fold,validation_rows=len(valid),fit_rows=len(fitrows),
                        calibration_rows=len(calrows),geometry_overlap=0,fit_groups=sorted({r['group'] for r in fitrows}),
                        validation_groups=sorted({r['group'] for r in valid}),calibration=cal,**fit.stats))
                record['corpora'][name]=summary(scored,predictions,target)
            record['fits']=fit_logs;all_results.append(record)
            write(f'models/{target}_{kind}.json',record)
            d=record['corpora']['development'];print(target,kind,'dev conflict',d['strata']['nontrivial']['top1'],'sensitive',d['strata']['opportunity_sensitive']['top1'],'pair',d['pairwise_sign_accuracy'],flush=True)
    o1=[r for r in all_results if r['target']=='O1']
    def order(r):
        m=r['corpora']['development'];return (m['strata']['nontrivial']['top1'] or 0,m['pairwise_sign_accuracy'] or 0,-m['X_MAE'])
    best=max(o1,key=order)
    write('comparison.json',dict(results=all_results,preferred_target='O1',selected_architecture=best['model'],
        selection_rule='preregistered development conflict, pairwise, then X MAE; no policy selection',
        fits=len([f for r in all_results for f in r['fits']]),no_policy_updates=True))

if __name__=='__main__':
    import sys
    datasets() if sys.argv[-1]=='dataset' else run()
