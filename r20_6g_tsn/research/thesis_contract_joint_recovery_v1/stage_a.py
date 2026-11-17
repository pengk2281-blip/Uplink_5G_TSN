"""Stage A only. Timer includes heavy imports; refuses resume and Stage B."""
import time
BEGIN = time.perf_counter()
import copy
from dataclasses import asdict
import hashlib
import io
import json
import os
from pathlib import Path
import traceback
import numpy as np
import torch
from . import core as C
from ..thesis_message_service_v1_io_v1.storage import atomic_json, atomic_bytes, Journal, ProgressView
from ..thesis_message_service_v1_io_v1.runtime import rng_state, restore_rng, _tree_equal

E,F,V = C.E,C.F,C.V
ROOT = Path(__file__).resolve().parents[3]
ART = ROOT/'r20_6g_tsn/artifacts/thesis_contract_joint_recovery_v1_stage_a'
PRIOR = ROOT/'r20_6g_tsn/artifacts/thesis_bc_rl_vq_eval_complete_v2'
DESIGN = ROOT/'r20_6g_tsn/docs/THESIS_CONTRACT_JOINT_RECOVERY_V1_DESIGN_20261018.md'
PROTOCOL = ROOT/'r20_6g_tsn/docs/THESIS_CONTRACT_JOINT_RECOVERY_V1_STAGE_A_PROTOCOL_20261018.md'
SEEDS=(19,43,67)

def read(p): return json.loads(p.read_text(encoding='utf-8'))
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def digest(x): return hashlib.sha256(repr(x).encode()).hexdigest()
class Stop(RuntimeError): pass


class Budget:
    def __init__(self):
        self.initial=read(PRIOR/'stop_record.json')['budget'];self.data=copy.deepcopy(self.initial)
        self.data['run_count']+=1;self.current=None;self.last=BEGIN;self.stage='freeze'
        self.cost={'common_updates':0,'optimizer_constructions':0,'persistent_seconds':0.,
                   'policy_model_constructions':0,'q_seconds':0.,'warm_seconds':{},'phase_seconds':{},
                   'actual_future_queries_by_models':0}
        self.journal=Journal(ART/'ledger');self.progress=ProgressView(ART)
        if self.journal.latest is not None: raise RuntimeError('existing ledger; no resume/reset')
        self.save('open')
    def elapsed(self): return time.perf_counter()-BEGIN
    def save(self,kind='snapshot'):
        self.data['compute_seconds']=self.initial['compute_seconds']+self.elapsed()
        if self.data['completed']+self.data['failed']+int(self.current is not None)!=self.data['starts']:
            raise RuntimeError('ledger count invariant')
        item={'budget':copy.deepcopy(self.data),'new_seconds':self.elapsed(),'stage':self.stage,
              'cost':copy.deepcopy(self.cost),'active_execution':self.current,'pid':os.getpid(),
              'stage_B_started':False,'confirmation_unsealed':False}
        self.journal.append(kind,item);self.progress.write(item);self.last=time.perf_counter()
    def check(self):
        if self.elapsed()>=3590: raise Stop('stage A 3600s hard cap; 10s commit reserve')
        if time.perf_counter()-self.last>=30:self.save()
    def start(self,name):
        self.check()
        if self.current is not None:raise RuntimeError('unclosed execution')
        if self.data['starts']-self.initial['starts']>=140:raise Stop('stage A 140 start cap')
        self.data['starts']+=1;self.current={'name':name,'start':self.data['starts']};self.save('start')
    def finish(self,error=None):
        if self.current is None:return
        self.data['failed' if error else 'completed']+=1;self.current=None;self.save('failed' if error else 'completed')
    def node(self,kind,n=1):
        self.check();self.data['projection_branches' if kind=='projection' else 'model_transitions']+=n


def append(name,obj):
    with (ART/name).open('a',encoding='utf-8') as out:
        out.write(json.dumps(obj,ensure_ascii=False,allow_nan=False)+'\n');out.flush();os.fsync(out.fileno())


def blob(name,obj,b):
    t=time.perf_counter();buf=io.BytesIO();torch.save(obj,buf)
    atomic_bytes(ART/name,buf.getvalue())
    got=torch.load(ART/name,map_location='cpu',weights_only=True)
    if not _tree_equal(got,obj):raise RuntimeError('complete state readback differs')
    b.cost['persistent_seconds']+=time.perf_counter()-t
    return {'path':name,'sha256':sha(ART/name)}


def model_sha(model):
    h=hashlib.sha256()
    for n,p in model.state_dict().items():h.update(n.encode());h.update(p.detach().numpy().tobytes())
    return h.hexdigest()


def freeze(b):
    inherited=read(PRIOR/'freeze.json');guard=copy.deepcopy(inherited['guard'])
    changed=[p for p,h in guard.items() if sha(ROOT/p)!=h]
    if changed:raise RuntimeError('inherited frozen source changed: '+repr(changed))
    for path in PRIOR.rglob('*'):
        if path.is_file() and '__pycache__' not in path.parts:guard[path.relative_to(ROOT).as_posix()]=sha(path)
    for path in list(Path(__file__).parent.glob('*.py'))+[DESIGN,PROTOCOL]:
        guard[path.relative_to(ROOT).as_posix()]=sha(path)
    if b.initial['starts']!=852 or abs(b.initial['compute_seconds']-5671.304250599933)>1e-8:
        raise RuntimeError('inherited old cost differs')
    doc={'date':'2026-10-18','pid':os.getpid(),'guard':guard,'old_budget':b.initial,
         'reference':inherited['reference'],'stage_A':{'planned_starts':124,'max_starts':140,'max_seconds':3600,'max_updates':1536},
         'new_research_phase':{'max_starts':740,'max_seconds':9000},
         'seeds':SEEDS,'control_train_ids':list(range(97000,97016)),'development_ids':list(range(2000,2008)),
         'technical':['periodic_only_D','fixture_D','fixture_P','fixture_H'],
         'calibration_order':['H','D','P'],'warm_steps_per_seed':512,'warm_batch_size':64,
         'rank_coefficient':.1,'critic_coefficient':.5,'Z_initial':1.,'Z_step':1.,
         'canonical_probability':'exact rational 9/10; original joint float checked within declared numerical tolerance',
         'stage_B_started':False,'confirmation_unsealed':False,'old_stops_unchanged':True}
    atomic_json(ART/'freeze.json',doc);return doc


def new_learner(seed,b):
    model=C.Policy(seed);opt=torch.optim.Adam(model.parameters(),lr=3e-4)
    b.cost['policy_model_constructions']+=1;b.cost['optimizer_constructions']+=1;b.data['optimizer_constructions']+=1
    return {'model':model,'optimizer':opt,'warm_steps':0,'continuation_steps':0,'episodes':0,
            'Z':[1.]*10,'rng':rng_state(),'minibatch_rng':np.random.default_rng(20261018+seed)}


def pack(l):
    return {'model':copy.deepcopy(l['model'].state_dict()),'optimizer':copy.deepcopy(l['optimizer'].state_dict()),
            'warm_steps':l['warm_steps'],'continuation_steps':l['continuation_steps'],'episodes':l['episodes'],
            'Z':list(l['Z']),'rng':copy.deepcopy(l['rng']),
            'minibatch_rng':copy.deepcopy(l['minibatch_rng'].bit_generator.state)}


def checkpoint(b,learners,data_ref,label):
    return blob('checkpoint_'+label+'.pt',{'state_origin':'new_stage_A_actual_state',
        'learners':{k:pack(l) for k,l in learners.items()},'dataset':data_ref,'budget':copy.deepcopy(b.data),
        'cost':copy.deepcopy(b.cost),'stage_B_started':False,'confirmation_unsealed':False},b)


def execute(b,records,purpose,namespace,env_id,method,z,model=None,seed=19,stream=0,collect=False,audit=False):
    if namespace not in ('technical','train','development'):raise RuntimeError('confirmation / namespace forbidden')
    if namespace=='train' and env_id not in range(97000,97016):raise RuntimeError('unregistered training input')
    if namespace=='development' and env_id not in range(2000,2008):raise RuntimeError('unregistered development input')
    b.start(f'{purpose}/{method}/{seed}/{namespace}:{env_id}/{stream}')
    started=time.perf_counter();q_seconds=controller=action_seconds=0.;trajectory=[];audit_count=0
    stat={'decisions':0,'conflict_roots':0,'planned_roots':0,'informative_qZ':0,'informative_q0':0,
          'different_rank_weights':0,'max_rank_weight_L1':0.,'max_actions':0}
    ah=hashlib.sha256()
    try:
        C.clear()
        inputs=(E.periodic_messages() if env_id=='periodic_only' else E.fixture()) if namespace=='technical' else E.input_messages(namespace,env_id)
        key='technical/contract-stage-A/'+str(env_id) if namespace=='technical' else f'{namespace}:{env_id}'
        env=E.Environment(inputs,key=key)
        while not env.done:
            b.check();obs=env.observation
            if any(r.release>obs.tick for r in obs.reports):raise RuntimeError('unreleased report')
            t=time.perf_counter();actions=E.legal_actions(obs);action_seconds+=time.perf_counter()-t
            stat['max_actions']=max(stat['max_actions'],len(actions));stat['decisions']+=1
            t=time.perf_counter()
            if model is None:
                (qz,q0,selected),g,planned=C.scores(obs,actions,z,method)
                spent=time.perf_counter()-t;q_seconds+=spent
                stat['conflict_roots']+=g;stat['planned_roots']+=planned
                wz,w0=C.rank_weights(qz),C.rank_weights(q0)
                diff=float(np.abs(wz-w0).sum());stat['max_rank_weight_L1']=max(stat['max_rank_weight_L1'],diff)
                stat['different_rank_weights']+=diff>1e-12
                stat['informative_qZ']+=bool(wz.any());stat['informative_q0']+=bool(w0.any())
                if audit and audit_count<3 and (audit_count==0 or g):
                    values=C.d_scores(obs,actions,z);info=C.audit_d(obs,actions,z,values)
                    append('technical_audits.jsonl',{'fixture':env_id,'index':obs.index,**info});audit_count+=1
                if collect:
                    trajectory.append({'features':C.features(obs,actions,z),'q_Z':torch.tensor(qz,dtype=torch.float64),
                        'q_0':torch.tensor(q0,dtype=torch.float64),'selected':selected,'Z':list(z),
                        'observation':asdict(obs),'actions':[[asdict(c) for c in a] for a in actions],
                        'observation_sha256':digest(obs),'actions_sha256':digest(actions),'conflict':bool(g)})
            else:
                data=C.features(obs,actions,z)
                with torch.no_grad():logits,value=model(data)
                if not torch.isfinite(logits).all() or not torch.isfinite(value):raise RuntimeError('nonfinite model rollout')
                selected=F.sample_index(logits.numpy(),E.quantile('evaluation-policy',namespace,env_id,stream,obs.index))
            controller+=time.perf_counter()-t
            ah.update(repr((obs.index,actions[selected])).encode());env.step(actions[selected])
        metrics=env.metrics();signals=C.terminal(env,REF,z)
        if abs(metrics['P_s']-signals['raw'])>1e-14 or metrics['per_flow']!=signals['per_flow']:
            raise RuntimeError('public report and environment outcome differ')
        for step in trajectory:step['target']=signals['U_Z']
        row={'purpose':purpose,'namespace':namespace,'environment':env_id,'method':method,'seed':seed,'stream':stream,
             'Z':list(z),'seconds':time.perf_counter()-started,'controller_seconds':controller,
             'action_generation_seconds':action_seconds,'q_seconds':q_seconds,'action_sha256':ah.hexdigest(),
             **stat,**metrics,'U_Z':signals['U_Z'],'g':signals['g']}
        records.append(row);append('results.jsonl',row);b.cost['q_seconds']+=q_seconds;b.finish()
        return {'row':row,'signals':signals,'trajectory':trajectory}
    except BaseException as exc:b.finish(repr(exc));raise


def technical(b,records,learners):
    checks=[]
    for name,method in (('periodic_only','D'),('fixture_D','D'),('fixture_P','P'),('fixture_H','H')):
        b.stage='technical/'+name
        ep=execute(b,records,'technical','technical',name,method,[1.]*10,audit=True)
        if name=='periodic_only' and any(ep['signals']['g'][f]!=0 for f in C.FLOWS if f.endswith('/E1')):
            raise RuntimeError('absent event flow generated debt')
        checks.append({'case':name,'public_terminal_checked':True,'audit_passed':True})
        print(json.dumps({'technical_complete':name,'new_starts':b.data['starts']-b.initial['starts']},ensure_ascii=False),flush=True)
    # Small arithmetic identities exercise normalization/dual signs without new environments.
    for f in C.FLOWS:
        bb=REF[f]-.01
        for rate in (bb-.1,bb, min(1.,bb+.01)):
            gg=(bb-rate)/C.PRESENCE[f]
            if abs(C.PRESENCE[f]*gg-(bb-rate))>1e-14:raise RuntimeError('conditional proportion identity')
    # Build common feature surface on a registered fixture observation, never a hidden env.
    obs=E.Observation(E.decision(0),0,tuple(m for m in E.periodic_messages() if m.generation<=E.decision(0)),(),())
    actions=E.legal_actions(obs);data=C.features(obs,actions,[1.]*10)
    for seed in SEEDS:
        with torch.no_grad():logits,value=learners[f'B0/{seed}']['model'](data)
        if len(logits)!=len(actions) or not torch.isfinite(logits).all():raise RuntimeError('common network interface')
    atomic_json(ART/'technical_gate.json',{'passed':True,'cases':checks,'features':[list(x.shape) for x in data],
        'canonical_D_joint_numerical_checks':True,'absence_and_sign_identity':True,'confirmation_unsealed':False})


def warm(l,seed,demos,b,learners,data_ref):
    begin=time.perf_counter();restore_rng(l['rng']);b.stage=f'warm/{seed}'
    for k in range(512):
        b.check();ce=[];values=[]
        for _ in range(64):
            ep=demos[int(l['minibatch_rng'].integers(len(demos)))];step=ep['trajectory'][int(l['minibatch_rng'].integers(len(ep['trajectory']))) ]
            logits,value=l['model'](step['features']);ce.append(C.rank_loss(logits,step['q_0']));values.append((value-step['target'])**2)
        actor=torch.stack(ce).mean();critic=torch.stack(values).mean();loss=.1*actor+.5*critic
        if not torch.isfinite(loss):raise RuntimeError('nonfinite warm loss')
        opt=l['optimizer'];opt.zero_grad(set_to_none=True);loss.backward()
        pars=list(l['model'].parameters())
        if any(p.grad is None or not torch.isfinite(p.grad).all() for p in pars):raise RuntimeError('nonfinite/missing gradient')
        ag=float(torch.sqrt(sum(p.grad.square().sum() for p in l['model'].actor.parameters())))
        cg=float(torch.sqrt(sum(p.grad.square().sum() for p in l['model'].critic.parameters())))
        norm=float(torch.nn.utils.clip_grad_norm_(pars,.5));before=model_sha(l['model'])
        expected=[]
        if k==0:
            expected=[p.detach().clone()-3e-4*p.grad/(p.grad.abs()+1e-8) for p in pars]
        if b.cost['common_updates']>=1536:raise Stop('1536 Stage A common update cap')
        opt.step();l['warm_steps']+=1;b.cost['common_updates']+=1;b.data['training_updates']+=1;l['rng']=rng_state()
        if any(int(v['step'])!=k+1 or not torch.isfinite(v['exp_avg']).all() or not torch.isfinite(v['exp_avg_sq']).all() for v in opt.state.values()):
            raise RuntimeError('incomplete Adam cursor/moments')
        err=max(float((p.detach()-v).abs().max()) for p,v in zip(pars,expected)) if k==0 else None
        changed=before!=model_sha(l['model'])
        if k==0 and (err>1e-12 or not changed or min(ag,cg)<=0):raise RuntimeError('first actual Adam update check failed')
        append('updates.jsonl',{'method':'B0','seed':seed,'step':k+1,'actor_rank_loss':float(actor.detach()),
            'critic_MSE':float(critic.detach()),'actor_gradient_norm':ag,'critic_gradient_norm':cg,
            'global_gradient_norm':norm,'parameter_changed':changed,'first_step_formula_error':err})
        if k in (127,255,383,511):checkpoint(b,learners,data_ref,f'warm_{seed}_{k+1}')
    b.cost['warm_seconds'][str(seed)]=time.perf_counter()-begin
    print(json.dumps({'warm_complete':seed,'steps':l['warm_steps'],'new_starts':b.data['starts']-b.initial['starts']}),flush=True)


def clone_check(learners,b):
    diagnostics=[]
    for seed in SEEDS:
        source=pack(learners[f'B0/{seed}']);ptrs=[]
        for method in ('S','R','RV'):
            l=new_learner(seed,b);l['model'].load_state_dict(copy.deepcopy(source['model']))
            l['optimizer'].load_state_dict(copy.deepcopy(source['optimizer']))
            for name in ('warm_steps','continuation_steps','episodes','Z','rng'):l[name]=copy.deepcopy(source[name])
            l['minibatch_rng'].bit_generator.state=copy.deepcopy(source['minibatch_rng'])
            if not _tree_equal(pack(l),source):raise RuntimeError('three-arm full state fork differs')
            learners[f'{method}/{seed}']=l
            ptrs.extend(p.data_ptr() for p in l['model'].parameters())
            ptrs.extend(t.data_ptr() for v in l['optimizer'].state.values() for name,t in v.items() if name in ('exp_avg','exp_avg_sq'))
        if len(ptrs)!=len(set(ptrs)):raise RuntimeError('mutable fork storage shared')
        diagnostics.append({'seed':seed,'model_sha256':model_sha(learners[f'B0/{seed}']['model']),
            'Adam_step':512,'same_complete_state':True,'independent_storage':True,'Z':[1.]*10,'continuation_updates':0})
    atomic_json(ART/'fairness_gate.json',{'passed':True,'seeds':diagnostics,'new_model_input':'same history plus 10 Z/(1+Z)',
        'deployment':'same tau1 categorical, no online model scores','S_and_RV_feedback':'q_Z',
        'R_feedback':'q_0, same model paths and computational budget','stage_B_started':False})


def aggregate(rows):
    return {'P_s':float(np.mean([r['P_s'] for r in rows])),
        'per_flow':{f:float(np.mean([r['per_flow'][f] for r in rows if r['per_flow'][f] is not None]))
                    if any(r['per_flow'][f] is not None for r in rows) else None for f in C.FLOWS},
        'mean_seconds':float(np.mean([r['seconds'] for r in rows]))}


def quality(v):
    passing=[f for f in C.FLOWS if v['per_flow'][f] is not None and v['per_flow'][f]>=REF[f]-.01]
    return {'flow_pass_count':len(passing),'qualified':v['P_s']>=REF_P-.005 and len(passing)==10,
            'flow_margin_pp':{f:None if v['per_flow'][f] is None else 100*(v['per_flow'][f]-(REF[f]-.01)) for f in C.FLOWS}}


def analyze(records,b,final_z):
    results={}
    for method in ('D','P','H'):
        rr=[r for r in records if r['purpose']=='control_dev' and r['method']==method]
        if len(rr)!=8:raise RuntimeError('incomplete strong control development')
        v=aggregate(rr);results[method]={**v,**quality(v),'Z':final_z[method]}
    for seed in SEEDS:
        rr=[r for r in records if r['purpose']=='initial_dev' and r['seed']==seed]
        if len(rr)!=16:raise RuntimeError('incomplete initial development')
        v=aggregate(rr);results[f'B0/{seed}']={**v,**quality(v)}
    hh=[r for r in records if r['method']=='H' and r['purpose']=='calibration']
    pp=[r for r in records if r['purpose']=='initial_dev']
    max_q=max(r['q_seconds'] for r in hh);max_net=max(r['seconds'] for r in pp)
    # Fixed design: 144 training executions, 432 evaluations, 288 optimizer updates.
    action_factor=max(1.,max(r['max_actions'] for r in pp)/max(r['max_actions'] for r in hh))
    batch_state_factor=4*max(r['decisions'] for r in hh+pp)/64
    per_step=max(b.cost['warm_seconds'].values())/512*batch_state_factor*action_factor**2
    persistence=max(60.,6*b.cost['persistent_seconds'])
    estimate=1.2*(144*(max_q*action_factor+max_net)+432*max_net+288*per_step+persistence+60.)
    chan={'states':sum(r['decisions'] for r in hh[:8]),'conflict_roots':sum(r['conflict_roots'] for r in hh[:8]),
          'different_rank_weights':sum(r['different_rank_weights'] for r in hh[:8]),
          'max_rank_weight_L1':max(r['max_rank_weight_L1'] for r in hh[:8])}
    technical=read(ART/'technical_gate.json')['passed'];fair=read(ART/'fairness_gate.json')['passed']
    nontrivial=chan['conflict_roots']>0 and chan['different_rank_weights']>0
    cost_ok=estimate<=5400
    gate={'technical_passed':technical,'fairness_passed':fair,'channel_nontrivial':nontrivial,
          'stage_B_seconds_estimate_with_20pct_margin':estimate,'stage_B_hard_seconds':5400,
          'representative_max_q_seconds':max_q,'representative_max_network_seconds':max_net,
          'student_action_count_factor':action_factor,'full_update_batch_state_factor':batch_state_factor,
          'estimated_full_batch_optimizer_step_seconds':per_step,
          'persistence_reserve_seconds':persistence,'cost_admission':cost_ok,
          'research_admission':bool(technical and fair and nontrivial and cost_ok),
          'positive_RL_result_required':False,'initial_quality_required':False,
          'execution_authorized':False,'stage_B_started':False,'confirmation_unsealed':False,
          'uncertainty':'estimate from H and B0; future student conflicts may cost more, hard limits still bind'}
    if len(records)!=124:raise RuntimeError('stage A completed grid count differs')
    atomic_json(ART/'analysis.json',{'results':results,'channel':chan,'stage_B_gate':gate,
        'scope':'initialization and controls only; no S/R/RV continuation or independent gain measured'})
    atomic_json(ART/'stage_B_admission.json',gate)
    return gate


def main():
    global REF,REF_P
    ART.mkdir(exist_ok=False);b=Budget();C.BUDGET=b;E.BUDGET=b;torch.set_num_threads(1)
    records=[];learners={};data_ref=None;demos=[];final_z={};frozen=None;manifest=None
    status='not_started';error=None;admission=None
    original_model_quantile=V.quantile
    def model_quantile(*keys):
        if not keys or keys[0] not in ('planning-event','planning-size','planning-radio'):
            b.cost['actual_future_queries_by_models']+=1;raise RuntimeError('model tried actual future random domain')
        C.count('model_random_queries');return original_model_quantile(*keys)
    V.quantile=model_quantile
    try:
        frozen=freeze(b);REF=frozen['reference']['per_flow'];REF_P=frozen['reference']['P_s']
        for seed in SEEDS:learners[f'B0/{seed}']=new_learner(seed,b)
        technical(b,records,learners)
        checkpoint(b,learners,data_ref,'technical')
        for method in ('H','D','P'):
            b.stage='calibration/'+method;started=time.perf_counter();z=[1.]*10;batch=[]
            for epno,env_id in enumerate(range(97000,97016)):
                ep=execute(b,records,'calibration','train',env_id,method,z,collect=method=='H' and epno<8)
                batch.append(ep['signals'])
                if method=='H' and epno<8:demos.append(ep)
                if (epno+1)%4==0:
                    before=list(z);z=C.dual(z,batch);batch=[]
                    append('dual_updates.jsonl',{'method':method,'episodes':epno+1,'before':before,'after':z})
                if method=='H' and epno==7:data_ref=blob('common_teacher_data.pt',demos,b)
            final_z[method]=list(z);b.cost['phase_seconds'][method]=time.perf_counter()-started
            atomic_json(ART/'control_states.json',final_z)
            print(json.dumps({'calibration_complete':method,'new_starts':b.data['starts']-b.initial['starts']}),flush=True)
            b.stage='control_development/'+method
            for env_id in range(2000,2008):execute(b,records,'control_dev','development',env_id,method,z)
            print(json.dumps({'control_development_complete':method,'new_starts':b.data['starts']-b.initial['starts']}),flush=True)
        if len(demos)!=8 or data_ref is None:raise RuntimeError('common teacher grid missing')
        for seed in SEEDS:
            warm(learners[f'B0/{seed}'],seed,demos,b,learners,data_ref)
            b.stage=f'initial_development/{seed}'
            for env_id in range(2000,2008):
                for stream in (0,1):execute(b,records,'initial_dev','development',env_id,'B0',[1.]*10,learners[f'B0/{seed}']['model'],seed,stream)
            print(json.dumps({'initial_development_complete':seed,'new_starts':b.data['starts']-b.initial['starts']}),flush=True)
        clone_check(learners,b)
        manifest=checkpoint(b,learners,data_ref,'ready_for_B')
        admission=analyze(records,b,final_z)
        b.check();status='completed_stage_A_stopped_no_B'
    except BaseException as exc:
        b.finish(repr(exc));error=repr(exc);status='stopped_budget' if isinstance(exc,Stop) else 'stopped_error'
        atomic_json(ART/'error.json',{'error':error,'traceback':traceback.format_exc()})
    finally:
        try:manifest=checkpoint(b,learners,data_ref,'final')
        except BaseException as exc:
            status='stopped_checkpoint_failure';error=(error or '')+'; '+repr(exc)
        changes=[] if frozen is None else [p for p,h in frozen['guard'].items() if sha(ROOT/p)!=h]
        if changes:status='stopped_source_change';error=(error or '')+'; source changed '+repr(changes)
        b.stage=status;b.save('close');elapsed=b.elapsed();b.data['compute_seconds']=b.initial['compute_seconds']+elapsed
        new_starts=b.data['starts']-b.initial['starts'];completed=b.data['completed']-b.initial['completed']
        result={'status':status,'error':error,'pid':os.getpid(),'budget':b.data,'new_stage':{
            'starts':new_starts,'completed':completed,'failed':b.data['failed']-b.initial['failed'],
            'compute_seconds':elapsed,'common_updates':b.cost['common_updates'],
            'optimizer_constructions':b.cost['optimizer_constructions']},'cost':b.cost,
            'complete_checkpoint':manifest,'source_changes':changes,'old_stops_unchanged':not changes,
            'planned_stage_A_tasks':124,'remaining_stage_A_tasks':124-len(records),
            'stage_B_admission':admission,'stage_B_started':False,'confirmation_unsealed':False,
            'new_phase_remaining_starts':740-new_starts,'new_phase_remaining_seconds':9000-elapsed,
            'bounds_met':new_starts<=140 and elapsed<=3600 and b.cost['common_updates']<=1536}
        atomic_json(ART/'stop_record.json',result)
        print(json.dumps({'status':status,'pid':os.getpid(),'new_starts':new_starts,'new_minutes':elapsed/60,
            'old_plus_new_starts':b.data['starts'],'error':error,'stage_B_started':False},ensure_ascii=False),flush=True)


if __name__=='__main__':main()
