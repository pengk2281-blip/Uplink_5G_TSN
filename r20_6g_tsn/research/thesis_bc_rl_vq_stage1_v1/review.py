"""Read-only evidence audit; no environment, policy forward, or optimizer creation."""
import time
BEGIN=time.perf_counter()
import hashlib
import json
from collections import Counter
from pathlib import Path
import numpy as np
import torch
from ..thesis_message_service_v1_io_v1.storage import atomic_json, Journal

ROOT=Path(__file__).resolve().parents[3]
ART=ROOT/'r20_6g_tsn/artifacts/thesis_bc_rl_vq_stage1_v1'


def read(path):return json.loads(path.read_text(encoding='utf-8'))
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def main():
    if (ART/'accounting_close.json').exists():raise RuntimeError('audit already charged; no automatic repeat')
    stop=read(ART/'stop_record.json');frozen=read(ART/'freeze.json')
    rows=[json.loads(x) for x in (ART/'results.jsonl').read_text(encoding='utf-8').splitlines()]
    updates=[json.loads(x) for x in (ART/'updates.jsonl').read_text(encoding='utf-8').splitlines()]
    manifest=stop['complete_checkpoint']
    assert digest(ART/manifest['path'])==manifest['sha256']
    state=torch.load(ART/manifest['path'],map_location='cpu',weights_only=True)
    assert state['state_origin']=='verified_training_session' and not state['confirmation_unsealed']
    assert state['pending_batch']==[]
    ds=state['dataset'];assert digest(ART/ds['path'])==ds['sha256']
    demos=torch.load(ART/ds['path'],map_location='cpu',weights_only=True)
    assert [x['row']['environment'] for x in demos]==list(range(4000,4008))
    assert all(s['label']==s['selected'] and 0<=s['label']<len(s['actions'])
               for ep in demos for s in ep['trajectory'])
    learner_checks=[]
    for fit in stop['fit']:
        seed=fit['seed'];l=state['learners'][f'BC0/{seed}'];h=hashlib.sha256()
        for n,p in l['model'].items():h.update(n.encode());h.update(p.numpy().tobytes())
        assert h.hexdigest()==fit['model_sha256']==l['common_sha256']
        assert (l['warm_steps'],l['continue_steps'],l['episodes'])==(256,0,0)
        assert all(v==0 for v in l['multipliers'].values())
        moments=l['optimizer']['state'];parameters=l['optimizer']['param_groups'][0]['params']
        assert len(moments)==len(parameters)==len(l['model'])
        assert all(set(v)=={'step','exp_avg','exp_avg_sq'} and int(v['step'])==256 and
                   torch.isfinite(v['exp_avg']).all() and torch.isfinite(v['exp_avg_sq']).all() and
                   (v['exp_avg_sq']>=0).all() for v in moments.values())
        u=[x for x in updates if x['seed']==seed]
        assert [x['step'] for x in u]==list(range(1,257))
        check=u[0]['first_update_check']
        assert check['max_Adam_error']<=1e-12 and check['parameter_changed'] and check['all_steps_one']
        assert min(check['head_gradient_norms'])>0
        learner_checks.append({'seed':seed,'full_Adam_parameters':len(moments),'all_Adam_steps':256,
            'model_hash_verified':True,'first_update':check,
            'first_loss':u[0]['loss'],'last_loss':u[-1]['loss']})
    assert len(updates)==stop['new_actual_updates']==768
    assert Counter(x['purpose'] for x in rows)=={'technical':4,'demo':8}
    assert stop['new_starts']==stop['new_completed']==12 and stop['new_failed']==0
    assert not stop['confirmation_unsealed'] and not stop['CP16_authorized']
    changes=[p for p,h in frozen['guard'].items() if digest(ROOT/p)!=h]
    assert changes==[]
    journal=Journal(ART/'ledger');assert journal.latest['kind']=='stop'
    assert journal.latest['payload']['active_execution'] is None
    assert journal.latest['payload']['budget']==stop['budget']
    technical=[x for x in rows if x['purpose']=='technical']
    demos_rows=[x for x in rows if x['purpose']=='demo']
    result={'audit_passed':True,'audit_source_sha256':digest(Path(__file__)),
        'no_environment_forward_or_optimizer_created':True,'old_source_changes':changes,
        'saved_learners':learner_checks,'teacher_dataset_environments':len(demos),
        'teacher_dataset_decisions':sum(len(ep['trajectory']) for ep in demos),
        'teacher_multiaction_decisions':sum(len(s['actions'])>1 for ep in demos for s in ep['trajectory']),
        'purpose_counts':dict(Counter(x['purpose'] for x in rows)),
        'technical_execution_seconds':sum(x['seconds'] for x in technical),
        'demo_execution_seconds':sum(x['seconds'] for x in demos_rows),
        'teacher_training_demo_P_s_mean':float(np.mean([x['P_s'] for x in demos_rows])),
        'teacher_training_demo_per_flow_mean':{f:float(np.mean([x['per_flow'][f] for x in demos_rows if x['per_flow'][f] is not None])) for f in frozen['reference']['per_flow']},
        'original_16_episode_gate':'not_evaluated','RL_VQ_increment':'unknown_not_run',
        'student_flow_protection':'unknown_not_evaluated','generalization':'unknown_no_student_development',
        'single_environment_business_gain_dependency':'unknown_no_student_comparison',
        'complete_standalone_cost_route':'not_evaluable_without_qualified_student',
        'confirmation_unsealed':False}
    result['review_compute_seconds']=time.perf_counter()-BEGIN
    atomic_json(ART/'execution_review.json',result)
    # Keep the original process stop immutable; close post-run verification cost separately.
    budget=dict(stop['budget']);budget['compute_seconds']+=time.perf_counter()-BEGIN
    close={'status':stop['status'],'reason':stop['reason'],'budget':budget,
        'execution_stop_sha256':digest(ART/'stop_record.json'),
        'verification_seconds':budget['compute_seconds']-stop['budget']['compute_seconds'],
        'new_compute_seconds':budget['compute_seconds']-frozen['prior_budget']['compute_seconds'],
        'new_starts':12,'new_completed':12,'new_failed':0,'new_actual_updates':768,
        'confirmation_unsealed':False,'old_source_changes':changes,
        'bounds_met':budget['starts']<=1100 and budget['starts']-frozen['prior_budget']['starts']<=360 and
                     budget['compute_seconds']<=7200 and budget['compute_seconds']-frozen['prior_budget']['compute_seconds']<=1800}
    assert close['bounds_met']
    journal.append('read_only_accounting_close',close);atomic_json(ART/'accounting_close.json',close)
    print(json.dumps({'review':result,'accounting_close':close},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
