"""Independent exact arithmetic reconciliation, with no simulation or learning."""
from fractions import Fraction as F
from pathlib import Path
import csv
import numpy as np
import torch

from ..g8_terminal_feedback_v1.common import (
    BASE,ROOT,EVAL,DELIVERY,KEYS,SEEDS,SCALE,bundle,checkpoint_path,
    train_file,eval_file,read,write,sha,parameter_hash,
)

OUT=BASE/'artifacts/g8_readonly_closure_v1'


def nonworse(delta):
    return all(delta[k]<=0 for k in ('time_excess','average_excess','worst_flow_miss','business_J')) and all(
        delta[k]>=0 for k in ('on_time_ratio','satisfied_ratio'))


def main():
    torch.set_num_threads(1)
    entry=read(OUT/'entry.json'); bindings=dict(entry['bindings'])
    for name,digest in bindings.items():
        assert sha(ROOT/name)==digest
    parent=read(BASE/'artifacts/g8_terminal_feedback_interpretation_v1/delivery_manifest.json')['bindings']
    for path in (checkpoint_path('F',seed,fold) for seed in SEEDS for fold in (0,1)):
        name=path.relative_to(ROOT).as_posix(); bindings[name]=sha(path)
        assert bindings[name]==parent[name]
    bindings[Path(__file__).relative_to(ROOT).as_posix()]=sha(__file__)
    records={r['index']:r for fold in (0,1) for r in read(eval_file(fold))['records']}
    rows=read(EVAL/'evaluation.json'); assert len(rows)==360
    values={}; parameter_checks=0
    for arm in ('F','SV','RL'):
        for seed in SEEDS:
            for fold in (0,1):
                b=bundle(checkpoint_path(arm,seed,fold)); before=parameter_hash(b['policy'])
                for old in (r for r in rows if r['arm']==arm and r['seed']==seed and r['fold']==fold):
                    r=records[old['index']]
                    x=torch.tensor((np.array(r['features'])-b['mean'])/b['std'],dtype=torch.float64)
                    with torch.no_grad():
                        units=[round(float(p)*SCALE) for p in torch.sigmoid(b['policy'](x))]
                    assert units==old['units']
                    a,bp,c=[F(u,SCALE) for u in units]
                    weights=[a,(1-a)*bp,(1-a)*(1-bp)*c,(1-a)*(1-bp)*(1-c)]
                    assert sum(weights)==1
                    exact={k:sum(w*F(v[k]) for w,v in zip(weights,r['values'])) for k in KEYS}
                    assert all(exact[k]==F(old['expected'][k]) for k in KEYS)
                    values[arm,seed,r['index']]=exact
                assert before==parameter_hash(b['policy']); parameter_checks+=1
    baseline={i:{k:F(r['values'][3][k]) for k in KEYS} for i,r in records.items()}
    checks={}
    for anchor in ('recent','F','SV'):
        def delta(ids,seeds=SEEDS):
            pairs=[(seed,i) for seed in seeds for i in ids]
            return {k:sum(100*(values['RL',s,i][k]-(baseline[i][k] if anchor=='recent' else values[anchor,s,i][k]))
                          for s,i in pairs)/len(pairs) for k in KEYS}
        whole=delta(range(40))
        checks[anchor]=dict(overall=nonworse(whole) and whole['time_excess']<=-F(1,100),
            first_half=nonworse(delta(range(20))),second_half=nonworse(delta(range(20,40))),
            seeds_nonreversing=all(nonworse(delta(range(40),(seed,))) for seed in SEEDS))
    assert checks==read(DELIVERY/'decision.json')['checks']
    coverage=read(OUT/'coverage.json')
    upper={i:100*(F(r['values'][3]['time_excess'])-min(F(v['time_excess']) for v in r['values'])) for i,r in records.items()}
    assert [i for i,g in sorted(upper.items()) if g>0]==coverage['positive_coordinates']==[5]
    assert sum(upper.values())/40==F(coverage['unconstrained_hindsight_time_gain_pp'])
    assert sum(v for i,v in upper.items() if i!=5)==F(coverage['without_index5_upper_gain_pp'])==0
    models=read(OUT/'models.json')
    for row in models:
        for label,fold_path in (('training',train_file(row['fold'])),('cross_evaluation',eval_file(row['fold']))):
            ids=read(fold_path)['training_indices' if label=='training' else 'evaluation_indices']
            by_id={r['index']:r for r in row[label]['rows']}
            assert set(by_id)==set(ids)
            for k in KEYS:
                mean=sum(100*(F(by_id[i]['expected'][k])-baseline[i][k]) for i in ids)/len(ids)
                assert mean==F(row[label]['mean_delta_pp'][k])
                if label=='cross_evaluation':
                    assert all(F(by_id[i]['expected'][k])==values[row['arm'],row['seed'],i][k] for i in ids)
            assert nonworse({k:F(v) for k,v in row[label]['mean_delta_pp'].items()})==row[label]['joint_nonworse']
        for k in KEYS:
            assert F(row['cross_evaluation']['mean_delta_pp'][k])-F(row['training']['mean_delta_pp'][k])==F(row['generalization_gap_pp'][k])
        residual=row['residuals']; lam=np.asarray(residual['multipliers'])
        side=np.asarray([residual['continuous_cost_delta_pp'][k]*s for k,s in
                         (('average_excess',1),('worst_flow_miss',1),('on_time_ratio',1),('satisfied_ratio',1))])
        # Stored continuous costs already orient the two rate metrics as minimization costs.
        assert np.isclose(max(0.,side.max()),residual['primal_constraint_residual_pp'],atol=1e-14)
        assert np.isclose(np.abs(lam*side).max(),residual['complementarity_residual'],atol=1e-14)
    sensitivity=read(OUT/'sensitivity.json')
    for label,ids in (('all40',list(range(40))),('without5',[i for i in range(40) if i!=5])):
        for arm in ('RL','SV'):
            for k in KEYS:
                actual=sum(100*(values[arm,s,i][k]-baseline[i][k]) for s in SEEDS for i in ids)/(3*len(ids))
                assert actual==F(sensitivity[label][arm][k])
        assert all(F(sensitivity[label]['RL'][k])-F(sensitivity[label]['SV'][k])==F(sensitivity[label]['RL_minus_SV'][k]) for k in KEYS)
    with (OUT/'generalization.csv').open('x',encoding='utf-8-sig',newline='') as stream:
        columns=['arm','seed','fold']+[f'{label}_{k}_pp' for label in ('training','cross_evaluation','gap') for k in KEYS]
        writer=csv.DictWriter(stream,fieldnames=columns); writer.writeheader()
        for r in models:
            result={k:r[k] for k in ('arm','seed','fold')}
            for label in ('training','cross_evaluation','gap'):
                d=r['generalization_gap_pp'] if label=='gap' else r[label]['mean_delta_pp']
                result.update({f'{label}_{k}_pp':float(F(v)) for k,v in d.items()})
            writer.writerow(result)
    for name,digest in bindings.items():
        assert sha(ROOT/name)==digest
    write(OUT/'review.json',dict(passed=True,exact_evaluation_records=360,unchanged_policy_models=parameter_checks,
        learned_model_generalization_checks=12,original_gate_reproduced=checks,
        selected_inputs_and_weights_unchanged=True,new_training_updates=0,new_environment_executions=0,
        additional_bindings=bindings))
    print('Passed: 360 exact evaluations, 18 unchanged policies, 12 model diagnostics, original stopping decision.',flush=True)


if __name__=='__main__':
    main()
