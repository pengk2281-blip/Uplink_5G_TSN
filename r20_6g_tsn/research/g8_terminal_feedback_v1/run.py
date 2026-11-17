from copy import deepcopy
from pathlib import Path
from time import monotonic
import numpy as np
import torch

from .common import *
from .runtime import trial
from ..g8_actual_continuation_v1.run import base,load,dump,same,TAPES
from ..g8_three_arm_mvp_v1.run import verify,seal


def bindings():
    frozen=dict(read(PARENT/'delivery_manifest.json')['bindings'])
    verify(frozen)
    for p in [PARENT/'delivery_manifest.json',PROTO,*sorted(Path(__file__).parent.glob('*.py'))]:
        frozen[p.relative_to(ROOT).as_posix()]=sha(p)
    return frozen


def cached(reference):
    path=ROOT/reference['path']
    assert sha(path)==reference['sha256']
    return load(path) if path.name.endswith('.gz') else read(path)


def all_records():
    rows=read(SOURCE/'outcomes.json')
    roots=read(SOURCE/'roots.json')
    result=[]
    for i in range(40):
        rr=[next(r for r in roots if r['index']==i and r['offset']==offset) for offset in (0,4,8)]
        xx=[features(r['root']) for r in rr]
        choices=[next(r for r in rows if r['index']==i and r['kind']=='factorial' and r['offset']==offset
                      and r['tail']=='recent' and not r['reused']) for offset in (0,4,8)]
        assert all(a==r['first_action'] for (_,a),r in zip(xx,choices))
        baseline=next(r for r in rows if r['index']==i and r['reused'])
        choices.append(baseline)
        result.append(dict(index=i,features=[x.tolist() for x,_ in xx],
                           values=[{k:r['full'][k] for k in KEYS} for r in choices],
                           references=[dict(path=r['path'],sha256=r['sha256']) for r in choices],
                           decisions=[r['decision'] for r in rr]))
    return result,roots


def synthetic_gradient_check():
    theta=torch.tensor([-.8,.2,-1.3],dtype=torch.float64,requires_grad=True)
    cost=torch.tensor([.7,-.3,.4,0.],dtype=torch.float64)
    w=weights_from_logits(theta)
    exact=torch.autograd.grad((w*cost).sum(),theta,retain_graph=True)[0]
    sample_expectation=sum((w[j].detach()*cost[j]*torch.autograd.grad(w[j].log(),theta,retain_graph=True)[0]
                           for j in range(4)),torch.zeros_like(theta))
    assert torch.allclose(exact,sample_expectation,atol=1e-13,rtol=1e-13)
    return float((exact-sample_expectation).abs().max())


def preflight():
    assert not PRE.exists() and not OUT.exists() and read(PARENT/'decision.json')['training_admitted']
    frozen=bindings()
    write(PRE/'entry.json',dict(bindings=frozen,classification='old development only; prospective algorithm control'))
    start=monotonic();torch.set_num_threads(1)
    records,roots=all_records()
    dimension=len(records[0]['features'][0])
    assert all(np.asarray(r['features']).shape==(3,dimension) for r in records)
    for fold in (0,1):
        train_ids=list(range(20)) if fold==0 else list(range(20,40))
        test_ids=list(range(20,40)) if fold==0 else list(range(20))
        write(train_file(fold),dict(training_indices=train_ids,records=[r for r in records if r['index'] in train_ids]))
        write(eval_file(fold),dict(evaluation_indices=test_ids,records=[r for r in records if r['index'] in test_ids]))
    synthetic_error=synthetic_gradient_check()
    row=roots[0]['root']
    x,_=features(row)
    polluted=deepcopy(row);polluted['coordinate_index']=999;polluted['private_TB_outcomes']={'forbidden':True}
    polluted['terminal_return']=-1e9
    assert np.array_equal(x,features(polluted)[0])
    future=deepcopy(row);future['history'].append(dict(future['history'][-1],generation=row['tick']+1))
    try:features(future)
    except AssertionError:pass
    else:raise AssertionError('future generation accepted by feature interface')
    p=Policy(dimension,42)
    state=torch.tensor(records[0]['features'],dtype=torch.float64)
    before=p(state)[0].detach().clone()
    state[1:]+=100
    assert torch.equal(before,p(state)[0].detach()),'future state changed early score'
    tapes=read(TAPES)
    for i,fold in ((0,1),(39,0)):
        payload=read(train_file(fold));mean,std=normalizer(payload)
        b=dict(policy=p,mean=mean,std=std,seed=42,fold=fold,arm='F')
        tr=trial(tapes[i],b,i)
        units=[probability_units(p,xx,mean,std) for xx in records[i]['features']]
        option=chosen(42,i,units)
        assert tr['selected_option']==option
        same(tr,cached(records[i]['references'][option]))
        dump(PRE/'replays'/f'F_tape{i}.json.gz',tr)
    for path in (train_file(0),train_file(1),eval_file(0),eval_file(1)):
        frozen[path.relative_to(ROOT).as_posix()]=sha(path)
    write(PRE/'decision.json',dict(passed=True,feature_dimension=dimension,synthetic_gradient_error=synthetic_error,
                                  full_replays=2,future_input_rejected=True,coordinate_and_target_excluded=True,
                                  initial_parameter_identity=True,seconds=monotonic()-start,G8_original=False))
    seal(PRE,frozen)
    print(read(PRE/'decision.json'),flush=True)


def evaluate():
    assert not EVAL.exists() and read(OUT/'training_decision.json')['passed']
    frozen=dict(read(OUT/'delivery_manifest.json')['bindings']);verify(frozen)
    frozen[(OUT/'delivery_manifest.json').relative_to(ROOT).as_posix()]=sha(OUT/'delivery_manifest.json')
    write(EVAL/'entry.json',dict(bindings=frozen,final_models_sealed_before_labels=True,primary_checkpoint=200,
                               exogenous_coordinates=40,old_development=True,G8_original=False))
    tapes=read(TAPES)
    rows=[];executions=0;start=monotonic()
    for fold in (0,1):
        payload=read(eval_file(fold))
        for seed in SEEDS:
            for arm in ARMS:
                path=checkpoint_path(arm,seed,fold)
                b=bundle(path)
                assert b['arm']==arm and b['seed']==seed and b['fold']==fold
                train_ids=set(read(train_file(fold))['training_indices'])
                for record in payload['records']:
                    i=record['index'];assert i not in train_ids
                    units=[probability_units(b['policy'],x,b['mean'],b['std']) for x in record['features']]
                    option=chosen(seed,i,units)
                    tr=trial(tapes[i],b,i)
                    executions+=1
                    assert tr['selected_option']==option
                    for call in tr['policy_calls']:
                        assert call['units']==units[call['slot']] and call['features']==record['features'][call['slot']]
                    same(tr,cached(record['references'][option]))
                    trace_path=EVAL/'runs'/f'{arm}_seed{seed}_fold{fold}_tape{i}.json.gz'
                    dump(trace_path,tr)
                    greedy=next((j for j,u in enumerate(units) if u>=SCALE//2),3)
                    rows.append(dict(arm=arm,seed=seed,fold=fold,index=i,units=units,
                                     exact_branch_weights=[str(w) for w in fractions(units)],expected=rational(expected(record,units)),
                                     greedy_option=greedy,greedy_values=record['values'][greedy],selected_option=option,
                                     sampled_values=record['values'][option],trace_path=trace_path.relative_to(ROOT).as_posix(),
                                     trace_sha256=sha(trace_path),weight_path=path.relative_to(ROOT).as_posix(),weight_sha256=sha(path),
                                     inference_ns=[call['inference_ns'] for call in tr['policy_calls']]))
                print(dict(arm=arm,seed=seed,fold=fold,evaluated=executions,seconds=round(monotonic()-start,3)),flush=True)
    assert len(rows)==executions==360
    write(EVAL/'evaluation.json',rows)
    write(EVAL/'decision.json',dict(execution_passed=True,complete_full_executions=360,
         counterfactual_cache_matches=360,terminal_training=False,new_confirmation=False,seconds=monotonic()-start,G8_original=False))
    seal(EVAL,frozen)


if __name__=='__main__':
    import sys
    {'preflight':preflight,'evaluate':evaluate}[sys.argv[1]]()
