"""48 fixed sampled evaluations, zero optimization; timer includes imports."""
import time
BEGIN=time.perf_counter()
import copy
import hashlib
import json
import os
from pathlib import Path
import traceback
import numpy as np
import torch
from ..thesis_bc_rl_vq_stage1_v1 import run as P
from ..thesis_message_service_v1_io_v1.storage import atomic_json, Journal, ProgressView

ROOT=Path(__file__).resolve().parents[3]
OLD=ROOT/'r20_6g_tsn/artifacts/thesis_bc_rl_vq_stage1_v1'
RULE=ROOT/'r20_6g_tsn/artifacts/thesis_ue_decomposition_v1'
ART=ROOT/'r20_6g_tsn/artifacts/thesis_bc0_eval_only_v1'
SEEDS=(19,43,67)
KEYS=[(s,e,q) for s in SEEDS for e in range(2000,2008) for q in (0,1)]


def read(path):return json.loads(path.read_text(encoding='utf-8'))
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def blocked(*args,**kwargs):raise RuntimeError('evaluation-only: learning/teacher/confirmation forbidden')
class Stop(RuntimeError):pass


class Budget:
    def __init__(self):
        self.initial=read(OLD/'accounting_close.json')['budget'];self.data=copy.deepcopy(self.initial)
        self.data['run_count']+=1;self.current=None;self.stage='freeze';self.last=BEGIN
        self.journal=Journal(ART/'ledger');self.progress=ProgressView(ART)
        if self.journal.latest is not None:raise RuntimeError('existing ledger; no reset/retry')
        self.save('open')
    def elapsed(self):return self.initial['compute_seconds']+time.perf_counter()-BEGIN
    def save(self,kind='snapshot'):
        self.data['compute_seconds']=self.elapsed()
        if self.data['completed']+self.data['failed']+int(self.current is not None)!=self.data['starts']:
            raise RuntimeError('ledger invariant')
        item={'budget':copy.deepcopy(self.data),'active_execution':self.current,'stage':self.stage,
              'confirmation_unsealed':False,'pid':os.getpid()}
        self.journal.append(kind,item);self.progress.write(item);self.last=time.perf_counter()
    def check(self):
        if time.perf_counter()-BEGIN>=298 or self.elapsed()>=7198:raise Stop('time cap, 2s stop reserve')
        if time.perf_counter()-self.last>=15:self.save()
    def node(self,*args,**kwargs):raise RuntimeError('evaluation-only: model/projection computation forbidden')
    def start(self,name):
        self.check()
        if self.current is not None:raise RuntimeError('unclosed execution')
        if self.data['starts']-self.initial['starts']>=48 or self.data['starts']>=1100:raise Stop('start cap')
        self.data['starts']+=1;self.current={'name':name,'start':self.data['starts']};self.save('start')
    def finish(self,error=None):
        if self.current is None:return
        self.data['failed' if error else 'completed']+=1;self.current=None;self.save('failed' if error else 'completed')


def freeze(b):
    old=read(OLD/'freeze.json');guard=copy.deepcopy(old['guard'])
    for directory in (OLD,):
        for p in directory.rglob('*'):
            if p.is_file() and '__pycache__' not in p.parts:guard[p.relative_to(ROOT).as_posix()]=sha(p)
    for p in (RULE/'results.jsonl',RULE/'stop_record.json',Path(__file__),Path(__file__).with_name('__init__.py'),
              ROOT/'r20_6g_tsn/docs/THESIS_BC0_EVAL_ONLY_V1_PROTOCOL_20261018.md'):
        guard[p.relative_to(ROOT).as_posix()]=sha(p)
    changed=[p for p,h in old['guard'].items() if sha(ROOT/p)!=h]
    if changed:raise RuntimeError('inherited source mismatch: '+repr(changed))
    if b.initial['starts']!=466 or abs(b.initial['compute_seconds']-3770.6249465999717)>1e-8:
        raise RuntimeError('exact inherited budget differs')
    if P.REF!=old['reference']['per_flow'] or P.REF_P!=old['reference']['P_s']:
        raise RuntimeError('reference changed')
    manifest=read(OLD/'stop_record.json')['complete_checkpoint']
    if sha(OLD/manifest['path'])!=manifest['sha256']:raise RuntimeError('checkpoint manifest mismatch')
    doc={'date':'2026-10-18','pid':os.getpid(),'guard':guard,'prior_budget':b.initial,
        'planned_keys':KEYS,'caps':{'new_starts':48,'new_seconds':300,'total_starts':1100,'total_seconds':7200},
        'weight_bundle':manifest,'reference':old['reference'],'quality_overall_min':P.REF_P-.005,
        'quality_flow_min':{f:v-.01 for f,v in P.REF.items()},'new_updates':0,
        'fixed_deployment':'original history features, categorical tau=1, evaluation-policy keys unchanged',
        'old_fit_gate_unchanged':True,'original_CP16_gate':'not_evaluated','confirmation_unsealed':False}
    atomic_json(ART/'freeze.json',doc);return doc


def aggregate(rows):
    return {'P_s':float(np.mean([r['P_s'] for r in rows])),
        'per_flow':{f:float(np.mean([r['per_flow'][f] for r in rows if r['per_flow'][f] is not None]))
                    if any(r['per_flow'][f] is not None for r in rows) else None for f in P.REF},
        **{k:float(np.mean([r[k] for r in rows])) for k in ('seconds','timely_byte_ratio','attempts','RB_symbols','wasted_bytes','report_bytes','tail_end_tick')}}


def quality(a):
    margins={f:None if a['per_flow'][f] is None else a['per_flow'][f]-(v-.01) for f,v in P.REF.items()}
    passed=[f for f,m in margins.items() if m is not None and m>=0]
    return {'overall_margin_pp':100*(a['P_s']-(P.REF_P-.005)),
        'flow_margin_pp':{f:None if m is None else 100*m for f,m in margins.items()},
        'flow_pass_count':len(passed),'qualified':a['P_s']>=P.REF_P-.005 and len(passed)==10}


def analyze(rows):
    keys=[(r['seed'],r['environment'],r['stream']) for r in rows]
    if len(keys)!=48 or len(set(keys))!=48 or set(keys)!=set(KEYS):raise RuntimeError('incomplete/duplicate evaluation grid')
    source=[json.loads(x) for x in (RULE/'results.jsonl').read_text(encoding='utf-8').splitlines()]
    controls={r['environment']:r['metrics'] for r in source if r['stage']=='timing' and r['method']=='decomposed'}
    if set(controls)!=set(range(2000,2008)):raise RuntimeError('frozen rule grid differs')
    rule_ps=float(np.mean([r['P_s'] for r in controls.values()]))
    rule_flow={f:float(np.mean([r['per_flow'][f] for r in controls.values() if r['per_flow'][f] is not None])) for f in P.REF}
    if abs(rule_ps-P.REF_P)>1e-14 or rule_flow!=P.REF:raise RuntimeError('cached rule differs from original reference')
    result={'development_only':True,'rule_reference':{'P_s':rule_ps,'per_flow':rule_flow},'seeds':[],
            'confirmation_unsealed':False,'train_development_gap':'unknown_no_frozen_training_task_probe',
            'RL_increment':'unknown_no_RL_run','VQ_increment':'unknown_no_VQ_run',
            'formal_speedup':'not_certified_no_new_concurrent_rule_timing'}
    for seed in SEEDS:
        sr=[r for r in rows if r['seed']==seed];a=aggregate(sr);q=quality(a);loo=[]
        for omitted in range(2000,2008):
            sub=[r for r in sr if r['environment']!=omitted];aa=aggregate(sub)
            baseline=float(np.mean([r['P_s'] for e,r in controls.items() if e!=omitted]))
            loo.append({'omitted_environment':omitted,'P_s':aa['P_s'],'difference_rule_pp':100*(aa['P_s']-baseline),**quality(aa)})
        result['seeds'].append({'seed':seed,**a,**q,'difference_rule_pp':100*(a['P_s']-rule_ps),
            'per_flow_difference_rule_pp':{f:None if a['per_flow'][f] is None else 100*(a['per_flow'][f]-rule_flow[f]) for f in P.REF},
            'by_stream':[{'stream':s,**aggregate([r for r in sr if r['stream']==s])} for s in (0,1)],
            'leave_one_environment_out':loo})
    a=aggregate(rows);result['pooled']={**a,**quality(a),'difference_rule_pp':100*(a['P_s']-rule_ps)}
    pooled_loo=[]
    for omitted in range(2000,2008):
        aa=aggregate([r for r in rows if r['environment']!=omitted]);baseline=float(np.mean([r['P_s'] for e,r in controls.items() if e!=omitted]))
        pooled_loo.append({'omitted_environment':omitted,'P_s':aa['P_s'],'difference_rule_pp':100*(aa['P_s']-baseline),**quality(aa)})
    result['pooled_leave_one_environment_out']=pooled_loo
    result['qualified_seeds']=sum(s['qualified'] for s in result['seeds'])
    result['remaining_four_arm_authorization']=False
    result['initial_business_signal']=('all_three_pass' if result['qualified_seeds']==3 else 'not_all_three_pass')
    result['paired_environment_differences_pp']=[{'environment':e,'difference_rule_pp':100*(float(np.mean([r['P_s'] for r in rows if r['environment']==e]))-controls[e]['P_s'])} for e in range(2000,2008)]
    atomic_json(ART/'analysis.json',result);return result


def run():
    ART.mkdir(exist_ok=False)
    b=Budget();records=[];models={};frozen=None;status='preflight_failed';error=None;analysis=None
    try:
        frozen=freeze(b)
        torch.set_num_threads(1);torch.set_grad_enabled(False)
        for name in ('Adam','AdamW','SGD'):setattr(torch.optim,name,blocked)
        torch.Tensor.backward=blocked
        for name in ('new_learner','warm','step_optimizer','continue_update','add_labels','clone','teacher','run'):
            setattr(P,name,blocked)
        original_inputs=P.E.input_messages
        def only_development(namespace,env_id):
            if namespace!='development' or env_id not in range(2000,2008):raise RuntimeError('unregistered/confirmation input')
            return original_inputs(namespace,env_id)
        P.E.input_messages=only_development;P.ART=ART;P.E.BUDGET=b
        state=torch.load(OLD/frozen['weight_bundle']['path'],map_location='cpu',weights_only=True)
        fit={r['seed']:r for r in read(OLD/'fit_gate.json')['seeds']}
        hashes={}
        for seed in SEEDS:
            item=state['learners'][f'BC0/{seed}']
            if (item['warm_steps'],item['continue_steps'],item['episodes'])!=(256,0,0):raise RuntimeError('wrong weight cursor')
            model=P.F.Policy(seed);model.load_state_dict(item['model']);model.eval()
            h=P.tensor_sha(model)
            if h!=fit[seed]['model_sha256'] or h!=item['common_sha256']:raise RuntimeError('weight model hash mismatch')
            hashes[seed]=h;models[seed]=model
        atomic_json(ART/'loaded_weights.json',{'model_sha256':hashes,'optimizer_created':False,'weights_changed':False})
        b.stage='BC0_fixed_sample_development';b.save()
        print(json.dumps({'pid':os.getpid(),'planned':48,'inherited_starts':b.initial['starts'],'inherited_seconds':b.initial['compute_seconds']}),flush=True)
        for seed,env_id,stream in KEYS:
            output=P.execute(b,records,'BC0_dev','development',env_id,'BC0',seed,models[seed],stream)
            if output['trajectory']:raise RuntimeError('evaluation unexpectedly collecting training trajectory')
            if stream==1 and env_id==2007:
                print(json.dumps({'seed_finished':seed,'completed':len(records),'seconds':time.perf_counter()-BEGIN}),flush=True)
        b.check();analysis=analyze(records)
        if any(P.tensor_sha(models[s])!=hashes[s] for s in SEEDS):raise RuntimeError('weight changed during evaluation')
        if any(b.data[k]!=b.initial[k] for k in ('training_updates','optimizer_constructions','model_transitions','projection_branches')):
            raise RuntimeError('unexpected training/optimizer/model-projection cost')
        status='completed_evaluation_only_confirmation_sealed'
    except BaseException as ex:
        status='stopped_budget' if isinstance(ex,Stop) else 'stopped_error';error=repr(ex)
        atomic_json(ART/'error.json',{'error':error,'traceback':traceback.format_exc()})
    finally:
        if b.current is not None:b.finish(error or 'stopped during active execution')
        changes=[] if frozen is None else [p for p,h in frozen['guard'].items() if sha(ROOT/p)!=h]
        if changes:status='stopped_source_change';error='frozen source changed'
        b.stage='stopped';b.save('stop')
        stop={'status':status,'error':error,'budget':copy.deepcopy(b.data),
            'new_starts':b.data['starts']-b.initial['starts'],'new_completed':b.data['completed']-b.initial['completed'],
            'new_failed':b.data['failed']-b.initial['failed'],
            'new_compute_seconds':b.data['compute_seconds']-b.initial['compute_seconds'],
            'new_training_updates':b.data['training_updates']-b.initial['training_updates'],
            'new_optimizer_constructions':b.data['optimizer_constructions']-b.initial['optimizer_constructions'],
            'confirmation_unsealed':False,'old_fit_gate_unchanged':True,'old_source_changes':changes,
            'completed_keys':[(r['seed'],r['environment'],r['stream']) for r in records],
            'remaining_keys':[k for k in KEYS if k not in {(r['seed'],r['environment'],r['stream']) for r in records}],
            'bounds_met':b.data['starts']-b.initial['starts']<=48 and b.data['starts']<=1100 and
                         b.data['compute_seconds']-b.initial['compute_seconds']<=300 and b.data['compute_seconds']<=7200}
        atomic_json(ART/'stop_record.json',stop)
        print(json.dumps({'stop':stop,'per_seed_quality':None if analysis is None else
            [{k:s[k] for k in ('seed','P_s','flow_pass_count','qualified','difference_rule_pp')} for s in analysis['seeds']]},ensure_ascii=False),flush=True)


if __name__=='__main__':run()
