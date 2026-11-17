"""Post-hoc audit of frozen policies; no training or environment execution."""
from fractions import Fraction as F
from pathlib import Path
import numpy as np
import torch

from ..g8_terminal_feedback_v1.common import (
    BASE, ROOT, PRE, EVAL, DELIVERY, SOURCE, SEEDS, KEYS, COST_KEYS, SIGNS,
    bundle, checkpoint_path, train_file, eval_file, probability_units, expected,
    normalizer, weights_from_logits, read, write, sha, parameter_hash,
)
from ..g8_public_contract_rule_v1.run import rational

OUT = BASE/'artifacts/g8_readonly_closure_v1'
PROTO = BASE/'docs/G8_READONLY_CLOSURE_V1_PROTOCOL.md'
PARENT = BASE/'artifacts/g8_terminal_feedback_interpretation_v1'


def joint(delta):
    return all(delta[k] <= 0 for k in ('time_excess','average_excess','worst_flow_miss','business_J')) and all(
        delta[k] >= 0 for k in ('on_time_ratio','satisfied_ratio'))


def exact_side(b, payload):
    rows=[]
    for r in payload['records']:
        units=[probability_units(b['policy'], x, b['mean'], b['std']) for x in r['features']]
        value=expected(r, units)
        rows.append(dict(index=r['index'],units=units,expected=value,
                         delta_pp={k:100*(value[k]-F(r['values'][3][k])) for k in KEYS}))
    mean={k:sum(r['delta_pp'][k] for r in rows)/len(rows) for k in KEYS}
    return dict(mean_delta_pp=mean,joint_nonworse=joint(mean),rows=rows)


def continuous_residual(b, checkpoint, payload):
    p=b['policy']; params=tuple(p.parameters())
    x=torch.tensor((np.asarray([r['features'] for r in payload['records']])-b['mean'])/b['std'],dtype=torch.float64)
    d=torch.tensor([[[float(100*s*(F(v[k])-F(r['values'][3][k]))) for k,s in zip(COST_KEYS,SIGNS)]
                      for v in r['values'][:3]] for r in payload['records']],dtype=torch.float64)
    lam=torch.tensor(checkpoint['multipliers'],dtype=torch.float64)
    logits=p(x); probs=torch.sigmoid(logits)
    delta=(weights_from_logits(logits)[:,:3,None]*d).sum(1).mean(0)
    loss=delta[0]+delta[1:]@lam
    grad=torch.autograd.grad(loss,params,retain_graph=True)
    # Independent derivative of the finite stopping-tree expectation wrt its logits.
    f=d[:,:,0]+d[:,:,1:]@lam
    p0,p1,p2=probs.unbind(-1); f0,f1,f2=f.unbind(-1)
    explicit=torch.stack((p0*(1-p0)*(f0-p1*f1-(1-p1)*p2*f2),
                          (1-p0)*p1*(1-p1)*(f1-p2*f2),
                          (1-p0)*(1-p1)*p2*(1-p2)*f2),dim=-1)/len(x)
    check=torch.autograd.grad(logits,params,grad_outputs=explicit)
    error=max(float((a-b).abs().max()) for a,b in zip(grad,check))
    assert error < 1e-10
    c=delta[1:].detach(); g=torch.cat([v.detach().flatten() for v in grad])
    result=dict(continuous_cost_delta_pp=dict(zip(COST_KEYS,delta.detach().tolist())),
                multipliers=lam.tolist(),lagrangian=float(loss.detach()),
                primal_constraint_residual_pp=float(torch.clamp(c,min=0).max()),
                negative_multiplier_residual=float(torch.clamp(-lam,min=0).max()),
                complementarity_vector=(lam*c).tolist(),
                complementarity_residual=float((lam*c).abs().max()),
                stationarity_gradient_l2=float(g.norm()),stationarity_gradient_linf=float(g.abs().max()),
                projected_dual_residual=float(((lam-torch.clamp(lam+.05*c,min=0))/.05).abs().max()),
                independent_derivative_max_error=error,
                min_stop_probability=float(probs.detach().min()),max_stop_probability=float(probs.detach().max()))
    result['constraints_feasible_at_1e8']=result['primal_constraint_residual_pp']<=1e-8
    result['stationary_at_1e6']=result['stationarity_gradient_l2']<=1e-6
    result['complementary_at_1e6']=result['complementarity_residual']<=1e-6
    assert all(v.grad is None for v in params)
    return result


def main():
    assert not OUT.exists()
    torch.set_num_threads(1)
    parent_manifest=PARENT/'delivery_manifest.json'
    parent=read(parent_manifest)['bindings']
    paths=[SOURCE/'outcomes.json',EVAL/'evaluation.json',DELIVERY/'decision.json',DELIVERY/'means.json',
           DELIVERY/'comparisons.json',PARENT/'facts.json',
           BASE/'artifacts/g8_actual_continuation_delivery_v1/optimistic_diagnostic.json',
           BASE/'research/g8_terminal_feedback_v1/common.py',BASE/'research/g8_terminal_feedback_v1/train.py',
           BASE/'docs/G8_TERMINAL_FEEDBACK_V1_PROTOCOL.md']
    paths += [p for fold in (0,1) for p in (train_file(fold),eval_file(fold))]
    paths += [checkpoint_path(arm,seed,fold) for arm in ('SV','RL') for seed in SEEDS for fold in (0,1)]
    bindings={}
    for path in paths:
        name=path.relative_to(ROOT).as_posix(); digest=sha(path)
        assert parent[name]==digest,(name,'frozen input mismatch')
        bindings[name]=digest
    for path in (parent_manifest,PROTO,*Path(__file__).parent.glob('*.py')):
        bindings[path.relative_to(ROOT).as_posix()]=sha(path)
    write(OUT/'entry.json',dict(bindings=bindings,posthoc=True,new_training_updates=0,new_environment_executions=0))

    all_records={r['index']:r for fold in (0,1) for r in read(eval_file(fold))['records']}
    assert sorted(all_records)==list(range(40))
    per_coordinate=[]
    for i,r in sorted(all_records.items()):
        delta=[100*(F(v['time_excess'])-F(r['values'][3]['time_excess'])) for v in r['values']]
        per_coordinate.append(dict(index=i,branch_time_delta_pp=delta,optimistic_gain_pp=-min(delta)))
    gain={r['index']:r['optimistic_gain_pp'] for r in per_coordinate}
    coverage=dict(per_coordinate=per_coordinate,positive_coordinates=[i for i,g in gain.items() if g>0],
        positive_alternative_branches=sum(v<0 for r in per_coordinate for v in r['branch_time_delta_pp'][:3]),
        unconstrained_hindsight_time_gain_pp=sum(gain.values())/40,
        without_index5_upper_gain_pp=sum(g for i,g in gain.items() if i!=5)/39,
        leave_one_coordinate_out=[dict(removed=i,upper_gain_pp=sum(g for j,g in gain.items() if j!=i)/39) for i in gain],
        training_upper_gain_pp={str(f):sum(gain[i] for i in read(train_file(f))['training_indices'])/20 for f in (0,1)})
    old_upper=F(read(paths[6])['lp']['time_gain_pp'])
    assert coverage['unconstrained_hindsight_time_gain_pp']==old_upper
    source=read(SOURCE/'outcomes.json')
    baselines={r['index']:r['full'] for r in source if r['reused']}
    source_changes=sorted((r['index'],r['offset']//4,100*(F(r['full']['time_excess'])-F(baselines[r['index']]['time_excess'])))
                         for r in source if r['kind']=='factorial' and r['tail']=='recent' and not r['reused']
                         and F(r['full']['time_excess'])!=F(baselines[r['index']]['time_excess']))
    cache_changes=sorted((r['index'],j,v) for r in per_coordinate for j,v in enumerate(r['branch_time_delta_pp'][:3]) if v)
    assert source_changes==cache_changes
    write(OUT/'coverage.json',rational(coverage))

    eval_rows=read(EVAL/'evaluation.json')
    lookup={(r['arm'],r['seed'],r['fold'],r['index']):r for r in eval_rows}
    models=[];checked=0
    for arm in ('SV','RL'):
        for seed in SEEDS:
            for fold in (0,1):
                path=checkpoint_path(arm,seed,fold); b=bundle(path)
                checkpoint=torch.load(path,map_location='cpu',weights_only=False)
                before=parameter_hash(b['policy']); data=read(train_file(fold))
                mean,std=normalizer(data)
                assert np.array_equal(mean,b['mean']) and np.array_equal(std,b['std'])
                result=dict(arm=arm,seed=seed,fold=fold,parameter_sha256=before,
                            training=exact_side(b,data),cross_evaluation=exact_side(b,read(eval_file(fold))),
                            residuals=continuous_residual(b,checkpoint,data))
                result['generalization_gap_pp']={k:result['cross_evaluation']['mean_delta_pp'][k]-result['training']['mean_delta_pp'][k] for k in KEYS}
                q=result['training']['mean_delta_pp']; c=result['residuals']['continuous_cost_delta_pp']
                result['max_quantization_cost_difference_pp']=max(abs(float(q[k])*s-c[k]) for k,s in zip(COST_KEYS,SIGNS))
                for r in result['cross_evaluation']['rows']:
                    old=lookup[(arm,seed,fold,r['index'])]
                    assert old['units']==r['units']
                    assert all(F(old['expected'][k])==r['expected'][k] for k in KEYS)
                    checked+=1
                assert before==parameter_hash(b['policy'])
                models.append(result)
                print(f'{arm} seed={seed} fold={fold}: checked final weights',flush=True)
    # Reconcile the previous exact generalization facts without relying on their conclusions.
    previous=read(PARENT/'facts.json')['generalization']
    for row in models:
        old=next(r for r in previous if all(r[k]==row[k] for k in ('arm','seed','fold')))
        for label in ('training','cross_evaluation'):
            assert all(F(old[label][k])==row[label]['mean_delta_pp'][k] for k in KEYS)
    write(OUT/'models.json',rational(models))

    def comparison(omit=None):
        selected=[r for r in eval_rows if r['arm'] in ('SV','RL') and r['index']!=omit]
        result={}
        for arm in ('SV','RL'):
            rr=[r for r in selected if r['arm']==arm]
            result[arm]={k:sum(100*(F(r['expected'][k])-F(all_records[r['index']]['values'][3][k])) for r in rr)/len(rr) for k in KEYS}
        result['RL_minus_SV']={k:result['RL'][k]-result['SV'][k] for k in KEYS}
        return result
    sensitivity=dict(all40=comparison(),without5=comparison(5),per_coordinate=[])
    for i in range(40):
        vv={arm:{k:sum(F(r['expected'][k]) for r in eval_rows if r['arm']==arm and r['index']==i)/3 for k in KEYS}
            for arm in ('SV','RL')}
        sensitivity['per_coordinate'].append(dict(index=i,RL_minus_SV_delta_pp={k:100*(vv['RL'][k]-vv['SV'][k]) for k in KEYS}))
    write(OUT/'sensitivity.json',rational(sensitivity))
    old_decision=read(DELIVERY/'decision.json')
    assert old_decision['stop_this_finite_branch'] and not old_decision['RL_independent_increment']
    summary=dict(
        learned_models=12,existing_evaluation_records_checked=checked,
        training_joint_nonworse=sum(r['training']['joint_nonworse'] for r in models),
        evaluation_joint_nonworse=sum(r['cross_evaluation']['joint_nonworse'] for r in models),
        continuously_feasible_models=sum(r['residuals']['constraints_feasible_at_1e8'] for r in models),
        stationary_models=sum(r['residuals']['stationary_at_1e6'] for r in models),
        complementary_models=sum(r['residuals']['complementary_at_1e6'] for r in models),
        max_quantization_cost_difference_pp=max(r['max_quantization_cost_difference_pp'] for r in models),
        max_independent_derivative_error=max(r['residuals']['independent_derivative_max_error'] for r in models),
        original_independent_increment_checks=old_decision['checks'],
        index5_dependency_confirmed=coverage['positive_coordinates']==[5] and coverage['without_index5_upper_gain_pp']==0,
        stop_condition_triggered=old_decision['stop_this_finite_branch'],
        RL_independent_increment=False,G8_original=False,new_training_updates=0,new_environment_executions=0)
    for name,digest in bindings.items():
        assert sha(ROOT/name)==digest,(name,'input changed')
    summary['input_and_weight_hashes_unchanged']=True
    write(OUT/'decision.json',summary)
    print(summary,flush=True)


if __name__=='__main__':
    main()
