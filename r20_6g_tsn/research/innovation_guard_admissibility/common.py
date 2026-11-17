import json
from pathlib import Path
from datetime import datetime,timezone
from r20_6g_tsn.research.innovation_guard.common import REPO,ROOT,read,sha,quality,matrix,flatgrad,memory_hash

OUT=ROOT/'artifacts/innovation_guard_admissibility'
S1=ROOT/'artifacts/innovation_guard_solver_repair'
E5=ROOT/'artifacts/innovation_guard_feasibility'
CONFIG=ROOT/'configs/innovation_guard_admissibility.json'
PROTOCOL=ROOT/'docs/INNOVATION_GUARD_ADMISSIBILITY_PROTOCOL.md'


def write(name,obj):
    p=OUT/name;p.parent.mkdir(parents=True,exist_ok=True)
    if p.exists():raise FileExistsError(p)
    p.write_text(json.dumps(obj,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def freeze():
    e=read(S1/'evidence_manifest.json');b={**e['files'],**e['source_and_input_bindings']};ext=dict(e['external_runtime_bindings'])
    assert not [p for p,h in b.items() if sha(REPO/p)!=h]
    paths=list(Path(__file__).parent.glob('*.py'))+[CONFIG,PROTOCOL,S1/'evidence_manifest.json',ROOT/'docs/EXPERIMENT_E5_S1_ENGINEERING_REVIEW.md']
    b.update({p.relative_to(REPO).as_posix():sha(p) for p in paths})
    write('entry.json',dict(config=read(CONFIG),bindings=b,external_runtime_bindings=ext,utc=datetime.now(timezone.utc).isoformat(),
        frozen_before_early_and_finite_results=True,policy_optimizer_updates=0,persistent_parameter_updates=0,environment_steps=0,held_out_reads=0,G8=False))


def integrity():
    e=read(OUT/'entry.json')
    return [p for p,h in e['bindings'].items() if sha(REPO/p)!=h]+[p for p,h in e['external_runtime_bindings'].items() if sha(Path(p))!=h]


def early_direction(learner,checkpoint,data,c):
    from rl_training.stage8c4n_learning import torch,pack,ce
    import numpy as np
    if checkpoint==0:
        assert learner.optimizer_steps==0 and not learner.opt.state
        params=tuple(learner.policy.parameters());g=torch.zeros(sum(p.numel() for p in params),dtype=torch.float64)
        for start in range(0,len(data['demos']),c['batch_size']):
            rows=data['demos'][start:start+c['batch_size']];x,p,m=pack(rows)
            loss=ce(learner.policy(x,p,m),torch.tensor([r['target'] for r in rows]),torch.tensor([r['weight'] for r in rows],dtype=torch.float64))*len(rows)/len(data['demos'])
            g+=flatgrad(loss,params,torch)
        raw=-g.numpy();kind='negative_full_static_teacher_CE_proxy'
    else:
        from r20_6g_tsn.research.innovation_optimizer.common import adam_vector
        assert learner.optimizer_steps==120
        raw=np.concatenate([adam_vector(learner.opt.state[p]['exp_avg'],learner.opt.state[p]['exp_avg_sq'],
            int(learner.opt.state[p]['step']),learner.opt.param_groups[0],torch).numpy().flatten() for p in learner.policy.parameters()])
        kind='saved_middle_Adam_operator'
    norm=float(np.linalg.norm(raw));assert norm>0
    return raw/norm,norm,kind


def margin_changes(before,after,linear,pairs,c):
    import numpy as np
    delta=after-before;tol=c['finite_tolerance'];neg=delta<-tol
    return dict(pair_count=len(pairs),decreased_pairs=int(neg.sum()),positive_pairs=int((delta>tol).sum()),nearzero_pairs=int((abs(delta)<=tol).sum()),
        max_decrease=float(np.maximum(-delta,0).max()),minimum_delta=float(delta.min()),maximum_delta=float(delta.max()),
        maximum_first_order_remainder=float(np.max(np.abs(delta-linear))),
        decreases_by_config={sid:sum(bool(neg[i]) for i,p in enumerate(pairs) for o in p['occurrences'] if o['config']==sid) for sid in ('prospective-v2/dev-normal','prospective-v2/dev-joint','prospective-v2/dev-stress')},
        finite_pass=not bool(neg.any()))
