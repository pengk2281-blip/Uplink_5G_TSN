"""Independent scalar certification and stop audit; never repeats the solver."""
from collections import Counter
from decimal import Context,Decimal,ROUND_FLOOR,ROUND_CEILING
from fractions import Fraction
from time import monotonic
import gzip
import json
import numpy as np
import torch
from rl_training.stage8c4n_learning import Learner
from ..mainline_boundary_attribution.run import calculate as original_objective
from ..mainline_behavior_contract_review_20261008.common import load_metadata
from ..mainline_behavior_repair_trial_v1.common import *
from .common import RUN as OUT,SCIENTIFIC as CONFIG


def scalar(logits,weights,m):
    allowed=[j for j in range(len(m['mask'])) if m['mask'][j]]
    winner=sorted(allowed,key=lambda j:(-float(logits[j]),m['deadlines'].get(m['actions'][j],10**30),m['actions'][j]))[0]
    scores={j:Fraction(m['guidance'][j]) for j in allowed};top=max(scores.values())
    r={j:top-scores[j] for j in allowed}
    den=sum(Fraction.from_float(float(weights[j])) for j in allowed)
    expected=sum((Fraction.from_float(float(weights[j]))*r[j] for j in allowed),Fraction())/den
    high=sum((Fraction.from_float(float(weights[j])) for j in allowed if r[j]>Fraction(1,20)),Fraction())/den
    return winner,r[winner],expected,high


def intervals(logits,m,precision):
    # Endpoint implementation independent of the primary Interval/Outward types.
    low=Context(prec=precision,rounding=ROUND_FLOOR);up=Context(prec=precision,rounding=ROUND_CEILING)
    legal=[j for j in range(len(m['mask'])) if m['mask'][j]]
    zz=[Fraction.from_float(float(logits[j])) for j in legal];mx=max(zz)
    gg=[Fraction(m['guidance'][j]) for j in legal];best=max(gg)
    dl=du=el=eu=hl=hu=Decimal(0)
    for z,g in zip(zz,gg):
        diff=z-mx
        if diff==0:wl=wu=Decimal(1)
        else:
            xl=low.divide(Decimal(diff.numerator),Decimal(diff.denominator));xu=up.divide(Decimal(diff.numerator),Decimal(diff.denominator))
            wl=max(Decimal(0),low.next_minus(low.exp(xl)));wu=up.next_plus(up.exp(xu))
        dl=low.add(dl,wl);du=up.add(du,wu);r=best-g
        rl=low.divide(Decimal(r.numerator),Decimal(r.denominator));ru=up.divide(Decimal(r.numerator),Decimal(r.denominator))
        el=low.add(el,low.multiply(wl,rl));eu=up.add(eu,up.multiply(wu,ru))
        if r>Fraction(1,20):hl=low.add(hl,wl);hu=up.add(hu,wu)
    return {'expected':(low.divide(el,du),up.divide(eu,dl)),'high':(low.divide(hl,du),up.divide(hu,dl))}


def directions(old,new,m):
    legal=[j for j,ok in enumerate(m['mask']) if ok];base=legal[0]
    identical=all(Fraction.from_float(float(old[j]))-Fraction.from_float(float(old[base]))==
                  Fraction.from_float(float(new[j]))-Fraction.from_float(float(new[base])) for j in legal)
    values=[Fraction(m['guidance'][j]) for j in legal];top=max(values);reg=[top-g for g in values];answers={}
    for key,coefficient in (('expected',reg),('high',[int(r>Fraction(1,20)) for r in reg])):
        if identical or len(set(coefficient))==1:answers[key]='IDENTITY'
    for precision in (80,160):
        if len(answers)==2:break
        b=intervals(old,m,precision);a=intervals(new,m,precision)
        for key in ('expected','high'):
            if key in answers:continue
            if a[key][1]<=b[key][0]:answers[key]='CERTIFIED_NONINCREASE'
            elif a[key][0]>b[key][1]:answers[key]='CERTIFIED_INCREASE'
            elif precision==160:answers[key]='UNRESOLVED_REJECT'
    return answers


def setup_review(cell,meta):
    with np.load(BOUND/'bundles'/f'{cell}.npz',allow_pickle=False) as source:
        before=source['logits_before']
    witness=expected=high=active=errors=0
    for i,m in enumerate(meta):
        legal=[j for j,ok in enumerate(m['mask']) if ok];values={j:Fraction(m['guidance'][j]) for j in legal};top=max(values.values())
        winner=sorted(legal,key=lambda j:(-before[i,j],m['deadlines'].get(m['actions'][j],10**30),m['actions'][j]))[0]
        r={j:top-values[j] for j in legal};errors+=r[winner]>0
        if len(set(r.values()))>1:
            active+=1;witness+=sum(r[j]>r[winner] for j in legal)
            if m['critical']:expected+=1;high+=int(len(set(int(r[j]>Fraction(1,20)) for j in legal))>1)
    original=read(OUT/'setup'/f'{cell}.json')
    for key,value in dict(witness=witness,expected=expected,high=high,active_structurally_distinct=active,entry_errors=int(errors),constraints=witness+expected+high+3).items():
        assert original[key]==value,(cell,key)
    return dict(cell=cell,setup_counts_verified=True)


def candidate_review(cell,meta,pairs,result,end):
    # Original independently written loss implementation, no primary loss reuse.
    variant,seed,cp=cell.split('_');learner=Learner.load(OLD/variant/seed/f'checkpoint{int(cp[2:])}.pt')
    with np.load(BOUND/'bundles'/f'{cell}.npz',allow_pickle=False) as source:
        arrays={k:source[k] for k in source.files}
    with np.load(OUT/'proposals'/f'{cell}.npz',allow_pickle=False) as source:
        prop={k:source[k] for k in source.files}
    b={k:torch.from_numpy(v.copy()) for k,v in arrays.items() if k in ('dx','dp','dm','dt','dw','x','p','mask','t','w','idx','ids','second','adv','targetv','action','oldlogp')}
    b['lam']=learner.config['guide_schedule']['start']+(learner.config['guide_schedule']['end']-learner.config['guide_schedule']['start'])*int(cp[2:])/(learner.config['episodes']-1)
    theta=torch.cat([p.detach().flatten() for p in learner.policy.parameters()]);newtheta=torch.tensor(prop['stored_parameters'])
    names={};pos=0
    for key,p in learner.policy.named_parameters():names[key]=newtheta[pos:pos+p.numel()].reshape(p.shape);pos+=p.numel()
    with torch.no_grad():
        z=learner.policy(b['dx'],b['dp'],b['dm']);new=torch.func.functional_call(learner.policy,names,(b['dx'],b['dp'],b['dm']))
        before=z.numpy();after=new.numpy();bw=z.softmax(-1).numpy();aw=new.softmax(-1).numpy()
        old_loss=float(original_objective(learner,b,variant,learner.config)['total'])
        new_loss=float(original_objective(learner,b,variant,learner.config,newtheta)['total'])
    assert np.array_equal(before,prop['logits_before']) and np.array_equal(after,prop['logits_after'])
    assert np.array_equal(bw,prop['weights_before']) and np.array_equal(aw,prop['weights_after'])
    finite=result['finite'];assert old_loss==finite['policy_objective_before'] and new_loss==finite['policy_objective_after']
    actual2=sum(((Fraction.from_float(float(a))-Fraction.from_float(float(b)))**2 for b,a in zip(theta.numpy(),newtheta.numpy())),Fraction())
    original2=sum((Fraction.from_float(float(d))**2 for d in arrays['delta_predicted']),Fraction())
    assert (original2/400<=actual2<=original2)==finite['norm_safe']
    if variant=='B4':
        vv=torch.tensor(prop['stored_value_parameters']);namedv={};off=0
        for key,p in learner.value.named_parameters():namedv[key]=vv[off:off+p.numel()].reshape(p.shape);off+=p.numel()
        idx=b['idx']
        with torch.no_grad():
            vb=learner.value(b['x'][idx],b['p'][idx]);va=torch.func.functional_call(learner.value,namedv,(b['x'][idx],b['p'][idx]))
            oldv=float(learner.config['value_coef']*(vb-b['targetv'][idx]).square().mean())
            newv=float(learner.config['value_coef']*(va-b['targetv'][idx]).square().mean())
        assert oldv==finite['value_objective_before'] and newv==finite['value_objective_after']
    else:assert finite['value_objective_before'] is finite['value_objective_after'] is None
    with gzip.open(OUT/'states'/f'{cell}.jsonl.gz','rt',encoding='utf-8') as stream:rows=[json.loads(line) for line in stream]
    assert len(rows)==7680
    totals=Counter();gb=ga=nb=na=Fraction();entry=[]
    lo=Context(prec=160,rounding=ROUND_FLOOR);hi=Context(prec=160,rounding=ROUND_CEILING);ebl=ebu=eal=eau=Decimal(0)
    for i,(m,row) in enumerate(zip(meta,rows)):
        if i%64==0:deadline(end)
        ab,rb,bb,bp=scalar(before[i],bw[i],m);aa,ra,ba,ap=scalar(after[i],aw[i],m)
        assert row['global_index']==i and row['input_hash']==m['input_hash'] and row['config']==m['config'] and row['record_index']==m['record_index']
        assert (row['before_action'],row['after_action'],row['before_regret'],row['after_regret'])==(ab,aa,str(rb),str(ra))
        assert row['binary_before']==dict(expected=str(bb),high=str(bp)) and row['binary_after']==dict(expected=str(ba),high=str(ap))
        dd=directions(before[i],after[i],m);assert all(row['sampling'][k]['status']==v for k,v in dd.items())
        totals['greedy_regression']+=ra>rb;totals['corrected']+=rb>0 and ra==0
        totals['mask_errors']+=not m['mask'][aa];totals['H_errors']+=not m['h_mask'][aa]
        totals['last_errors']+=bool(m['last']) and not m['h_mask'][aa];totals['retry_errors']+=bool(m['retry']) and not m['h_mask'][aa]
        if m['critical']:
            totals['expected_increase']+=dd['expected']=='CERTIFIED_INCREASE';totals['high_increase']+=dd['high']=='CERTIFIED_INCREASE'
            totals['unresolved']+=any(v=='UNRESOLVED_REJECT' for v in dd.values())
            totals['binary_expected_increase']+=ba>bb;totals['binary_high_increase']+=ap>bp
        declines=sum((float(after[i,t])-float(after[i,c]))-(float(before[i,t])-float(before[i,c])) < -1e-10 for t,c in pairs[i])
        assert declines==row['margin_declines'];totals['margin_declines']+=declines
        if rb>0:
            entry.append(i);gb+=rb;ga+=ra;nb+=bb;na+=ba
            eb=intervals(before[i],m,160)['expected'];ea=intervals(after[i],m,160)['expected']
            ebl=lo.add(ebl,eb[0]);ebu=hi.add(ebu,eb[1]);eal=lo.add(eal,ea[0]);eau=hi.add(eau,ea[1])
    for key in finite['counts']:assert totals[key]==finite['counts'][key]
    assert str(gb)==finite['entry_greedy_regret_before'] and str(ga)==finite['entry_greedy_regret_after']
    assert str(nb)==finite['entry_binary_expected_before'] and str(na)==finite['entry_binary_expected_after']
    assert [[str(ebl),str(ebu)],[str(eal),str(eau)]]==finite['entry_ideal_expected']['160']
    unsafe=any(totals[k] for k in ('greedy_regression','mask_errors','H_errors','last_errors','retry_errors','expected_increase','high_increase','binary_expected_increase','binary_high_increase'))
    obj=old_loss>=new_loss and (finite['value_objective_before'] is None or finite['value_objective_before']>=finite['value_objective_after'])
    progress=eau<ebl and na<nb
    status=('UNSAFE' if unsafe or not finite['norm_safe'] or not obj else 'UNRESOLVED' if totals['unresolved'] else
            'SAFE_NO_PROGRESS' if not progress else 'SAFE_CORRECTION' if totals['corrected'] and ga<gb else 'SAFE_PROGRESS')
    assert status==finite['status']==result['status']
    return dict(cell=cell,states_verified=7680,status=status,independent_finite_certificate=True)


def main():
    start=monotonic();cfg=read(CONFIG);end=start+cfg['review_seconds'];entry=read(OUT/'entry.json');check_bindings(entry['bindings'])
    for p,h in entry['external'].items():assert sha(Path(p))==h
    meta,pairs=load_metadata();execution=read(OUT/'execution.json');answers=[]
    for cell in cells(cfg):
        deadline(end)
        if (OUT/'setup'/f'{cell}.json').exists():answers.append(setup_review(cell,meta))
        if cell not in execution['completed']:continue
        result=read(OUT/'cells'/f'{cell}.json');assert result['original_live_hash_before']==result['original_live_hash_after']
        assert result['counts']['research_live_commits']==result['counts']['optimizer_step_calls']==result['counts']['Learner_update_calls']==0
        assert result['counts']['solver_calls']==1 and result['counts']['parameter_evaluations']<=cfg['max_parameter_evaluations'] and result['counts']['jacobian_evaluations']<=cfg['max_jacobian_evaluations']
        if result['solver']['success']:answers.append(candidate_review(cell,meta,pairs,result,end))
        else:assert result['finite'] is None and result['counts']['final_parameter_proposals']==0
    # A killed or errored worker cannot be counted as a completed negative cell.
    stopped=[read(p) for p in (OUT/'supervision').glob('*.json') if read(p)['exit_code']!=0 or read(p)['stop_reason']]
    if execution['stop_reason']:assert stopped or execution['stop_reason']=='TOTAL_EXECUTION_TIME_LIMIT'
    check_bindings(entry['bindings'])
    write('review.json',dict(passed=True,complete_numeric_cells=len(execution['completed']),expected_numeric_cells=18,
                             setup_and_candidate_checks=answers,stop_records_reviewed=len(stopped),seconds=monotonic()-start,
                             solver_repeated=False,new_solver_calls=0,original_live_updates=0,
                             numeric_scope='independent Fraction argmax/G/binary risk and scalar outward Decimal; shared Decimal exp kernel disclosed',
                             partial_results_are_not_full_trial_pass=not execution['complete']))
    print(dict(review_passed=True,completed=len(execution['completed']),stopped=len(stopped),seconds=monotonic()-start),flush=True)


if __name__=='__main__':main()
