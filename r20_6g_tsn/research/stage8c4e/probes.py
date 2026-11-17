from collections import defaultdict
from statistics import mean
from fractions import Fraction as F
from itertools import combinations
import hashlib
from rl_training.stage8c4e_probe import (residual_features,action_features,causal_features,
    ridge_cv,knn_cv_multi,summary,fitted_knn_latency)
from .common import *

def targets(outcome,obs):
    cost=outcome['costs'];sumc=lambda ch,scope:sum(float(F(v)) for v in cost[scope][ch] if v is not None)
    def weighted(ch,scope):
        return sum(float(F(v))*(float(f.Z) if ch=='Z' else float((f.Y or 0)/f.contract.period))
            for v,f in zip(cost[scope][ch],obs.flows) if v is not None)
    return [sumc('Z','long'),sumc('Y','long'),sumc('Z','long')-sumc('Z','short'),
        sumc('Y','long')-sumc('Y','short'),outcome['long']['excess'],
        outcome['long']['sat'],outcome['long']['avail'],outcome['long']['OT'],
        weighted('Z','long'),weighted('Y','long'),weighted('Z','long')-weighted('Z','short'),
        weighted('Y','long')-weighted('Y','short')]

CHANNELS=('Z_long','Y_long','Z_after_cut','Y_after_cut','SLA_excess','SLA_sat','availability_excess','on_time',
    'Z_weighted_long','Y_weighted_long','Z_weighted_after_cut','Y_weighted_after_cut')

def residual():
    state_rows=[];pair_rows=[];root_rank=[]
    for p in sorted((OUT/'replays').glob('*.json')):
        for r in read(p):
            root=r['root'];obs,ctx,O=restore(root);sf=residual_features(obs,O,ctx)
            kinds=sorted(set(v['continuation'] for v in r['outcomes']))
            for kind in kinds:
                aa=[a for a,k in zip(O.action_ids,O.legal_mask) if k];averages={}
                for action in aa:
                    yy=[targets(v,obs) for v in r['outcomes'] if v['continuation']==kind and v['action']==action]
                    averages[action]=[mean(v[j] for v in yy) for j in range(len(CHANNELS))]
                    state_rows.append(dict(trace=root['trace'],tick=ctx.tick,kind=kind,action=action,
                        state_features=sf,action_features=action_features(obs,O,action),target=averages[action]))
                for a,b in combinations(aa,2):
                    af,bf=action_features(obs,O,a),action_features(obs,O,b)
                    pair_rows.append(dict(trace=root['trace'],tick=ctx.tick,kind=kind,actions=[a,b],
                        features=sf+[x-y for x,y in zip(af,bf)],
                        target=[x-y for x,y in zip(averages[a],averages[b])]))
    results=[];predictions=[]
    for kind in sorted(set(r['kind'] for r in state_rows)):
        singles=[r for r in state_rows if r['kind']==kind];pairs=[r for r in pair_rows if r['kind']==kind]
        for regime,rows,features in (('state_value',singles,[r['state_features'] for r in singles]),
            ('action_value',singles,[r['state_features']+r['action_features'] for r in singles]),
            ('pairwise',pairs,[r['features'] for r in pairs])):
            y=[r['target'] for r in rows];groups=[r['trace'] for r in rows]
            for method,fn in (('ridge_alpha1',ridge_cv),('knn5',knn_cv_multi)):
                if regime=='pairwise':
                    # Pair differences are antisymmetric by definition. Project
                    # the diagnostic predictor onto that identity, not a new
                    # target or hyperparameter choice. Reverse rows stay in
                    # the SAME trace fold; never train on a test root's reverse.
                    state_size=len(features[0])-len(action_features(*_pair_action_args(rows[0])))
                    reverse=[f[:state_size]+[-v for v in f[state_size:]] for f in features]
                    raw,folds=fn(features+reverse,y+[[-v for v in t] for t in y],groups+groups)
                    pp=[[(x-z)/2 for x,z in zip(a,b)] for a,b in zip(raw[:len(rows)],raw[len(rows):])]
                else:pp,folds=fn(features,y,groups)
                result=dict(continuation=kind,regime=regime,method=method,folds=folds,
                    channels={ch:summary([v[j] for v in y],[v[j] for v in pp]) for j,ch in enumerate(CHANNELS)})
                results.append(result)
                predictions.append(dict(continuation=kind,regime=regime,method=method,
                    rows=[dict(trace=r['trace'],tick=r['tick'],action=r.get('action'),actions=r.get('actions'),target=r['target'],prediction=q) for r,q in zip(rows,pp)]))
                if regime=='pairwise':
                    group=defaultdict(list)
                    for r,q in zip(rows,pp):group[(r['trace'],r['tick'])].append((r,q))
                    rankings={}
                    for j,ch in enumerate(CHANNELS):
                        agreement=[];regrets=[]
                        for rr in group.values():
                            score=defaultdict(float);truth=defaultdict(float)
                            for r,q in rr:
                                a,b=r['actions'];score[a]+=q[j];score[b]-=q[j];truth[a]+=r['target'][j];truth[b]-=r['target'][j]
                            # Low cost is good; OT and satisfied flow count are benefits.
                            orient=1 if ch in ('on_time','SLA_sat') else -1
                            action=max(score,key=lambda a:orient*score[a]);best=max(orient*v for v in truth.values())
                            agreement.append(abs(orient*truth[action]-best)<1e-8);regrets.append(best-orient*truth[action])
                        rankings[ch]=dict(top1_tie_aware_accuracy=mean(agreement),mean_pair_sum_regret=mean(regrets),roots=len(agreement))
                    result['root_rankings']=rankings
        print('Cross-trace diagnostic probes',kind,flush=True)
    write('residual_probe.json',dict(results=results,predictions=predictions,channels=CHANNELS,
        diagnostic_only=True,official_checkpoint_created=False,roots=35,
        limitation='Four offline CRN realizations; six-family grouped CV, not independent certification or Bayes ceiling. Pair-sum ranking is a diagnostic reconstruction, not a deployed controller.'))

def _pair_action_args(row):
    root=next(r for r in read(OUT/'roots.json') if r['trace']==row['trace'] and r['tick']==row['tick'])
    ob,ct,op=restore(root);return ob,op,row['actions'][0]

def O_targets(obs,O):
    y=[]
    for a in range(9):
        for j in range(5):
            y += [float(O.X[a][j]),float(O.U[a][j]/obs.flows[j].contract.period)] if a<len(O.action_ids) and j<len(obs.flows) else [0.,0.]
    return y

def O_measures(rows,pred):
    xerr=[];uerr=[];tops=[];hard_tops=[];signs=[];majority=[];nontrivial=0;multiple=0
    for r,q in zip(rows,pred):
        obs,ctx,O=restore(r);legal=[a for a,k in enumerate(O.legal_mask) if k]
        truth=[];scores=[]
        for a in legal:
            gs=0.;ts=0.
            for j,v in enumerate(obs.flows):
                ix=2*(5*a+j);px,pu=q[ix:ix+2]
                xerr.append(abs(px-float(O.X[a][j])));uerr.append(abs(pu-float(O.U[a][j]/v.contract.period)))
                gs+=float(v.Z)*px-float((v.Y or 0)/v.contract.period)*pu
                ts+=float(v.Z*O.X[a][j]-(v.Y or 0)*O.U[a][j]/v.contract.period**2)
            truth.append(ts);scores.append(gs)
        selected=max(range(len(scores)),key=scores.__getitem__);tops.append(abs(truth[selected]-max(truth))<1e-8)
        multiple+=len(legal)>1
        if max(truth)-min(truth)>1e-8:
            nontrivial+=1;hard_tops.append(tops[-1])
        for a,b in combinations(range(len(legal)),2):
            delta=truth[a]-truth[b]
            if abs(delta)>1e-8:
                guess=scores[a]-scores[b];signs.append((guess>0)==(delta>0) and abs(guess)>1e-8);majority.append(delta>0)
    return dict(X_MAE=mean(xerr),U_over_T_MAE=mean(uerr),top1_tie_aware=mean(tops),states=len(rows),
        nontrivial_guidance_states=nontrivial,nontrivial_pair_count=len(signs),
        multi_legal_states=multiple,nontrivial_top1_accuracy=mean(hard_tops) if hard_tops else None,
        nontrivial_sign_accuracy=mean(signs) if signs else None,
        pair_majority_baseline=max(mean(majority),1-mean(majority)) if majority else None)

def opportunity():
    dev=[];groups=[]
    for s in read(DEV):
        for r in read(PRE/f'forward/42/{s["id"]}.json')['rule']:dev.append(r);groups.append(s['id'])
    features=[causal_features(*_feature_restore(r)) for r in dev];y=[O_targets(restore(r)[0],restore(r)[2]) for r in dev]
    pred,folds=knn_cv_multi(features,y,groups);dm=O_measures(dev,pred)
    # Teacher geometry repeats across different debt vectors are kept in one CV group.
    from r20_6g_tsn.research.stage8c3c.test_structured import fixture
    teachers=[];geometry=[]
    source=read(ROOT/'artifacts/stage8c_guidance/opportunity_evidence.json')['enumeration']
    for row in source:
        ob,ct,op=fixture(deadlines=tuple(row['deadlines']),z=tuple(F(v) for v in row['weights']),
            attempts=tuple(row['initial_attempts']),L=row['opportunities'])
        teachers.append(encode(dict(observation=ob,context=ct,O=op)))
        geometry.append(hashlib.sha256(canonical([row['deadlines'],row['initial_attempts'],row['opportunities']])).hexdigest())
    tx=[causal_features(*_feature_restore(r)) for r in teachers];ty=[O_targets(restore(r)[0],restore(r)[2]) for r in teachers]
    tp,tf=knn_cv_multi(tx,ty,geometry);tm=O_measures(teachers,tp)
    lat=fitted_knn_latency(features,y,features*3)
    exact=[restore(r)[2].elapsed_ns for r in dev]
    write('opportunity_probe.json',dict(development=dict(metrics=dm,folds=folds,feature_dimension=len(features[0]),
            inference_ns=stats(lat),exact_O_ns=stats(exact),predictions=pred),
        teacher=dict(metrics=tm,geometry_groups=len(set(geometry)),folds=tf,predictions=tp),
        input_excludes_exact_X_U_delta_G=True,diagnostic_only=True,policy_updated=False,
        timing_scope='5NN fitted on development only for per-query timing; cross-trace scores use excluded-family folds. H already available, input construction not included. No online G4 replacement.'))
    print('O approximation diagnostic',dm,tm,flush=True)

def _feature_restore(r):
    ob,ct,op=restore(r);return ob,op,ct

if __name__=='__main__':residual();opportunity()
