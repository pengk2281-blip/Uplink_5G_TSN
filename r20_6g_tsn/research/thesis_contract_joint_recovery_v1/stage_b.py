"""Authorized fixed Stage B; no retries, confirmation, tuning or new physical model."""
import time
BEGIN = time.perf_counter()
import copy
import hashlib
import io
import json
import os
from pathlib import Path
import statistics
import traceback
import numpy as np
import torch
from . import stage_a as A
from . import core as C
from ..thesis_message_service_v1_io_v1.storage import Journal, ProgressView, atomic_json, atomic_bytes
from ..thesis_message_service_v1_io_v1.runtime import rng_state, restore_rng, _tree_equal

E,F,V=C.E,C.F,C.V
ROOT=A.ROOT
PRIOR=A.ART
ART=ROOT/'r20_6g_tsn/artifacts/thesis_contract_joint_recovery_v1_stage_b'
PROTOCOL=ROOT/'r20_6g_tsn/docs/THESIS_CONTRACT_JOINT_RECOVERY_V1_STAGE_B_PROTOCOL_20261018.md'
REPORT=ROOT/'r20_6g_tsn/docs/THESIS_CONTRACT_JOINT_RECOVERY_V1_STAGE_B_FINDINGS_20261018.md'
WORK=ROOT/'r20_6g_tsn/docs/THESIS_TITLE_AND_CONTRIBUTION_WORKPLAN_20261007.md'
SEEDS=(19,43,67)
ARMS=('S','R','RV')
TRAIN=tuple(range(97000,97016))
DEV=tuple(range(2000,2008))
RETEST=TRAIN[::2]
read=A.read
sha=A.sha
class Stop(RuntimeError): pass


class Budget:
    def __init__(self):
        self.prior=read(PRIOR/'stop_record.json')
        self.initial=copy.deepcopy(self.prior['budget']);self.data=copy.deepcopy(self.initial)
        self.data['run_count']+=1;self.stage='freeze';self.current=None;self.last=BEGIN
        self.cost={'optimizer_constructions':0,'policy_model_constructions':0,'continuation_updates':0,
                   'S_updates':0,'RL_updates':0,'persistent_seconds':0.,'q_seconds':0.,
                   'actual_future_queries_by_models':0,'label_seconds':0.,'update_seconds':0.}
        self.journal=Journal(ART/'ledger');self.progress=ProgressView(ART)
        if self.journal.latest is not None:raise RuntimeError('existing ledger; no reset/resume')
        self.save('open')
    def elapsed(self):return time.perf_counter()-BEGIN
    def phase_seconds(self):return self.prior['new_stage']['compute_seconds']+self.elapsed()
    def phase_starts(self):return self.prior['new_stage']['starts']+self.data['starts']-self.initial['starts']
    def save(self,kind='snapshot'):
        self.data['compute_seconds']=self.initial['compute_seconds']+self.elapsed()
        if self.data['completed']+self.data['failed']+int(self.current is not None)!=self.data['starts']:
            raise RuntimeError('ledger invariant')
        self.journal.append(kind,{'budget':copy.deepcopy(self.data),'cost':copy.deepcopy(self.cost),
            'stage':self.stage,'active_execution':self.current,'stage_B_seconds':self.elapsed(),
            'A_plus_B_seconds':self.phase_seconds(),'pid':os.getpid(),'confirmation_unsealed':False})
        self.progress.write(self.journal.latest['payload']);self.last=time.perf_counter()
    def check(self):
        if self.elapsed()>=5390 or self.phase_seconds()>=8990:raise Stop('90min B / 150min A+B hard limit; 10s stop reserve')
        if time.perf_counter()-self.last>=30:self.save()
    def start(self,name):
        self.check()
        if self.current is not None:raise RuntimeError('unclosed execution')
        if self.data['starts']-self.initial['starts']>=600 or self.phase_starts()>=740:
            raise Stop('600 B / 740 A+B launch cap')
        estimate=max(12.,self.cost.get('max_train_execution_seconds',0.)) if name.startswith('continue/') else max(1.,self.cost.get('max_eval_execution_seconds',0.))
        if min(5390-self.elapsed(),8990-self.phase_seconds())<estimate:
            raise Stop('insufficient estimated complete execution time')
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
    begin=time.perf_counter();buf=io.BytesIO();torch.save(obj,buf)
    atomic_bytes(ART/name,buf.getvalue());got=torch.load(ART/name,map_location='cpu',weights_only=True)
    if not _tree_equal(got,obj):raise RuntimeError('full state durable readback mismatch')
    b.cost['persistent_seconds']+=time.perf_counter()-begin
    return {'path':name,'sha256':sha(ART/name)}


def checkpoint(b,learners,pending,cursor,label):
    return blob('checkpoint_'+label+'.pt',{'origin':'actual_stage_B_from_sealed_B0',
        'learners':{k:A.pack(l) for k,l in learners.items()},'pending':pending,'cursor':cursor,
        'budget':copy.deepcopy(b.data),'cost':copy.deepcopy(b.cost),'confirmation_unsealed':False},b)


def freeze(b):
    old=read(PRIOR/'freeze.json');stop=b.prior
    if stop['status']!='completed_stage_A_stopped_no_B' or not stop['stage_B_admission']['research_admission']:
        raise RuntimeError('Stage A did not admit B')
    if stop['stage_B_started'] or stop['confirmation_unsealed'] or stop['new_stage']['starts']!=124:
        raise RuntimeError('unexpected Stage A boundary')
    guard=copy.deepcopy(old['guard'])
    changes=[p for p,h in guard.items() if sha(ROOT/p)!=h]
    if changes:raise RuntimeError('frozen Stage A/old source changed '+repr(changes))
    for name in ('freeze.json','stop_record.json','checkpoint_final.pt','fairness_gate.json','technical_gate.json',
                 'stage_B_admission.json','analysis.json','results.jsonl','updates.jsonl','control_states.json'):
        p=PRIOR/name;guard[p.relative_to(ROOT).as_posix()]=sha(p)
    for p in (Path(__file__),PROTOCOL):guard[p.relative_to(ROOT).as_posix()]=sha(p)
    if sha(PRIOR/stop['complete_checkpoint']['path'])!=stop['complete_checkpoint']['sha256']:
        raise RuntimeError('sealed complete state hash mismatch')
    # Only metadata/results of the inherited family are checked; no confirmation inputs are opened.
    arows=[json.loads(x) for x in (PRIOR/'results.jsonl').read_text(encoding='utf-8').splitlines()]
    if any(r['namespace']=='confirmation' for r in arows):raise RuntimeError('confirmation was already opened')
    f={'date':'2026-10-18','guard':guard,'prior_budget':b.initial,'stage_A_cost':stop['new_stage'],
       'caps':{'B_starts':600,'B_seconds':5400,'A_plus_B_starts':740,'A_plus_B_seconds':9000,'new_updates':288},
       'planned_executions':576,'train_ids':TRAIN,'dev_ids':DEV,'retest_ids':RETEST,'seeds':SEEDS,'arms':ARMS,
       'reference':old['reference'],'checkpoints':[8,16],'batch_episodes':4,'updates_per_batch':8,
       'training_policy_key':'training-policy/seed/environment/index',
       'evaluation_policy_key':'evaluation-policy/namespace/environment/stream/index',
       'confirmation_unsealed':False,'execution_authorized':True,'pid':os.getpid()}
    atomic_json(ART/'freeze.json',f);return f


def validate(l):
    pars=list(l['model'].parameters());opt=l['optimizer']
    if any(a is not b for a,b in zip(pars,[p for g in opt.param_groups for p in g['params']])):
        raise RuntimeError('optimizer/model binding')
    if len(opt.state)!=len(pars):raise RuntimeError('missing Adam moments')
    for p in pars:
        s=opt.state[p]
        if int(s['step'])!=512+l['continuation_steps']:raise RuntimeError('Adam cursor mismatch')
        if not torch.isfinite(p).all() or any(not torch.isfinite(s[k]).all() for k in ('exp_avg','exp_avg_sq')):
            raise RuntimeError('nonfinite model/moments')
        if (s['exp_avg_sq']<0).any():raise RuntimeError('negative Adam variance')


def load_forks(b):
    payload=torch.load(PRIOR/'checkpoint_final.pt',map_location='cpu',weights_only=True)
    learners={};checks=[]
    for seed in SEEDS:
        source=payload['learners'][f'B0/{seed}'];ptr=[]
        if source['warm_steps']!=512 or source['continuation_steps'] or source['episodes'] or source['Z']!=[1.]*10:
            raise RuntimeError('B0 not at registered fork')
        for arm in ARMS:
            # Construct a bound container then replace all saved state; constructor RNG is not a new start.
            l=A.new_learner(seed,b);l['model'].load_state_dict(copy.deepcopy(source['model']))
            l['optimizer'].load_state_dict(copy.deepcopy(source['optimizer']))
            for key in ('warm_steps','continuation_steps','episodes','Z','rng'):l[key]=copy.deepcopy(source[key])
            l['minibatch_rng'].bit_generator.state=copy.deepcopy(source['minibatch_rng'])
            if not _tree_equal(A.pack(l),source):raise RuntimeError('full state fork differs')
            validate(l);learners[f'{arm}/{seed}']=l
            ptr.extend(p.data_ptr() for p in l['model'].parameters())
            ptr.extend(v[k].data_ptr() for v in l['optimizer'].state.values() for k in ('exp_avg','exp_avg_sq'))
        if len(ptr)!=len(set(ptr)):raise RuntimeError('fork mutable storage shared')
        checks.append({'seed':seed,'Adam_step':512,'same_complete_state':True,'independent_storage':True,
                       'model_sha256':A.model_sha(learners[f'S/{seed}']['model'])})
    atomic_json(ART/'fairness_gate.json',{'passed':True,'seeds':checks,'confirmation_unsealed':False})
    return learners


def execute(b,records,l,arm,seed,env_id,purpose,cp,stream=0,collect=False):
    namespace='development' if purpose in ('dev8','dev16') else 'train'
    if env_id not in (DEV if namespace=='development' else TRAIN):raise RuntimeError('unregistered input')
    b.start(f'{purpose}/{arm}/{seed}/{namespace}:{env_id}/{stream}')
    started=time.perf_counter();trajectory=[];qtime=0.;controller=0.;actiontime=0.;ah=hashlib.sha256()
    keyh=hashlib.sha256();z=list(l['Z']);model=l['model'];model_before=A.model_sha(model)
    stats={'decisions':0,'max_actions':0,'conflict_roots':0,'different_rank_weights':0,'max_rank_weight_L1':0.}
    try:
        C.clear();env=E.Environment(E.input_messages(namespace,env_id),key=f'{namespace}:{env_id}')
        while not env.done:
            b.check();obs=env.observation
            if any(r.release>obs.tick for r in obs.reports):raise RuntimeError('unreleased report')
            t=time.perf_counter();actions=E.legal_actions(obs);actiontime+=time.perf_counter()-t
            t=time.perf_counter();data=C.features(obs,actions,z)
            with torch.no_grad():logits,value=model(data)
            if not torch.isfinite(logits).all() or not torch.isfinite(value):raise RuntimeError('nonfinite rollout')
            keys=('training-policy',seed,env_id,obs.index) if collect else ('evaluation-policy',namespace,env_id,stream,obs.index)
            u=E.quantile(*keys);selected=F.sample_index(logits.numpy(),u)
            keyh.update(repr((keys,u)).encode())
            if collect:
                t0=time.perf_counter();(qz,q0,_),g,planned=C.scores(obs,actions,z,'H');qtime+=time.perf_counter()-t0
                diff=float(np.abs(C.rank_weights(qz)-C.rank_weights(q0)).sum())
                stats['conflict_roots']+=g;stats['different_rank_weights']+=diff>1e-12
                stats['max_rank_weight_L1']=max(stats['max_rank_weight_L1'],diff)
                trajectory.append({'features':data,'q_Z':torch.tensor(qz,dtype=torch.float64),
                    'q_0':torch.tensor(q0,dtype=torch.float64),'selected':selected,
                    'old_logp':float(torch.log_softmax(logits,0)[selected]),'old_value':float(value),
                    'observation_sha256':A.digest(obs),'actions_sha256':A.digest(actions),'index':obs.index})
            controller+=time.perf_counter()-t;stats['decisions']+=1;stats['max_actions']=max(stats['max_actions'],len(actions))
            ah.update(repr((obs.index,actions[selected])).encode());env.step(actions[selected])
        metrics=env.metrics();signals=C.terminal(env,REF,z)
        if metrics['per_flow']!=signals['per_flow'] or abs(metrics['P_s']-signals['raw'])>1e-14:
            raise RuntimeError('public terminal mismatch')
        if z!=l['Z'] or model_before!=A.model_sha(model):raise RuntimeError('collection/evaluation changed weights or Z')
        row={'purpose':purpose,'method':arm,'seed':seed,'environment':env_id,'namespace':namespace,'stream':stream,
             'checkpoint':cp,'Z':z,'model_sha256':model_before,'seconds':time.perf_counter()-started,
             'q_seconds':qtime,'controller_seconds':controller,'action_generation_seconds':actiontime,
             'action_sha256':ah.hexdigest(),'policy_key_sha256':keyh.hexdigest(),**stats,**metrics,
             'U_Z':signals['U_Z'],'g':signals['g']}
        ep={'row':row,'signals':signals,'trajectory':trajectory}
        if collect:
            ep['trajectory_file']=blob(f'train_{arm}_{seed}_{env_id}.pt',ep,b)
        records.append(row);append('results.jsonl',row);b.cost['q_seconds']+=qtime;b.cost['label_seconds']+=qtime
        timing_key='max_train_execution_seconds' if collect else 'max_eval_execution_seconds'
        b.cost[timing_key]=max(b.cost.get(timing_key,0.),time.perf_counter()-started)
        b.finish();return ep
    except BaseException as exc:b.finish(repr(exc));raise


def step_optimizer(l,loss,b,arm,verify):
    b.check();model,opt=l['model'],l['optimizer'];pars=list(model.parameters())
    if not torch.isfinite(loss):raise RuntimeError('nonfinite loss')
    opt.zero_grad(set_to_none=True);loss.backward()
    if any(p.grad is None or not torch.isfinite(p.grad).all() for p in pars):raise RuntimeError('nonfinite/missing gradient')
    ag=float(torch.sqrt(sum(p.grad.square().sum() for p in model.actor.parameters())))
    cg=float(torch.sqrt(sum(p.grad.square().sum() for p in model.critic.parameters())))
    norm=float(torch.nn.utils.clip_grad_norm_(pars,.5));expected=[]
    if verify:
        for group in opt.param_groups:
            b1,b2=group['betas']
            for p in group['params']:
                st=opt.state[p];t=int(st['step'])+1;g=p.grad
                m=b1*st['exp_avg']+(1-b1)*g;v=b2*st['exp_avg_sq']+(1-b2)*g.square()
                expected.append(p.detach().clone()-group['lr']*(m/(1-b1**t))/((v/(1-b2**t)).sqrt()+group['eps']))
    before=A.model_sha(model)
    if b.cost['continuation_updates']>=288:raise Stop('288 Stage B update cap')
    opt.step();l['continuation_steps']+=1;b.cost['continuation_updates']+=1;b.data['training_updates']+=1
    b.cost['S_updates' if arm=='S' else 'RL_updates']+=1;l['rng']=rng_state();validate(l)
    info={'actor_gradient_norm':ag,'critic_gradient_norm':cg,'gradient_norm_before_clip':norm,
          'parameter_changed':before!=A.model_sha(model)}
    if verify:
        err=max(float((p.detach()-v).abs().max()) for p,v in zip(pars,expected))
        info.update(loaded_Adam_formula_max_error=err,Adam_step_after_first_update=512+l['continuation_steps'])
        if err>1e-12 or min(ag,cg)<=0 or not info['parameter_changed']:raise RuntimeError('actual restored Adam update failed')
    return info


def update(l,batch,arm,seed,b):
    begin=time.perf_counter();restore_rng(l['rng']);z=list(l['Z'])
    if len(batch)!=4 or any(ep['row']['Z']!=z for ep in batch):raise RuntimeError('batch Z changed')
    targets=[ep['signals']['U_Z'] for ep in batch]
    advantages=[torch.tensor([targets[i]-s['old_value'] for s in ep['trajectory']],dtype=torch.float64) for i,ep in enumerate(batch)]
    batch_index=l['episodes']//4+1
    for epoch in range(8):
        actors=[];critics=[];ranks=[];ratios_all=[]
        for i,ep in enumerate(batch):
            pairs=[l['model'](step['features']) for step in ep['trajectory']]
            new=torch.stack([torch.log_softmax(logits,0)[s['selected']] for (logits,v),s in zip(pairs,ep['trajectory'])])
            ratios=(new-torch.tensor([s['old_logp'] for s in ep['trajectory']],dtype=torch.float64)).exp()
            ratios_all.append(ratios.detach())
            if epoch==0 and float((ratios-1).abs().max())>1e-12:raise RuntimeError('batch weights not fixed')
            actor=ratios.sum()*0 if arm=='S' else -torch.minimum(ratios*advantages[i],ratios.clamp(.8,1.2)*advantages[i]).mean()
            rank=torch.stack([C.rank_loss(logits,s['q_0' if arm=='R' else 'q_Z']) for (logits,v),s in zip(pairs,ep['trajectory'])]).mean()
            values=torch.stack([v for logits,v in pairs]);actors.append(actor);ranks.append(rank);critics.append(((values-targets[i])**2).mean())
        actor=torch.stack(actors).mean();critic=torch.stack(critics).mean();rank=torch.stack(ranks).mean()
        info=step_optimizer(l,actor+.1*rank+.5*critic,b,arm,l['continuation_steps']==0)
        append('updates.jsonl',{'method':arm,'seed':seed,'batch':batch_index,'epoch':epoch+1,
            'new_step':l['continuation_steps'],'Adam_step':512+l['continuation_steps'],
            'PPO_actor_loss':float(actor.detach()),'rank_loss':float(rank.detach()),'critic_MSE':float(critic.detach()),
            'ratio_clip_fraction':float((torch.cat(ratios_all)-1).abs().gt(.2).double().mean()),**info})
    l['Z']=C.dual(z,[ep['signals'] for ep in batch]);l['episodes']+=4
    if not all(np.isfinite(l['Z'])):raise RuntimeError('nonfinite debt')
    append('batch_diagnostics.jsonl',{'method':arm,'seed':seed,'batch':batch_index,'episodes':l['episodes'],
        'Z_before':z,'Z_after':l['Z'],'raw_mean':float(np.mean([ep['signals']['raw'] for ep in batch])),
        'utility_mean':float(np.mean(targets)),'seconds':time.perf_counter()-begin,
        'q_different_roots':sum(ep['row']['different_rank_weights'] for ep in batch)})
    b.cost['update_seconds']+=time.perf_counter()-begin


def aggregate(rr):
    if not rr:return None
    out=A.aggregate(rr);out.update(A.quality(out))
    for k in ('timely_byte_ratio','attempts','RB_symbols','wasted_bytes','report_bytes','report_wait_ticks','gateway_drops'):
        out[k]=float(np.mean([r[k] for r in rr]))
    return out


def contrast(records,left,right):
    # First average the two fixed policy streams within environment, never treat them as independent data.
    by_seed={};env_diffs={}
    for seed in SEEDS:
        diffs={}
        for env in DEV:
            xx=[r['P_s'] for r in records if r['purpose']=='dev16' and r['seed']==seed and r['method']==left and r['environment']==env]
            yy=[r['P_s'] for r in records if r['purpose']=='dev16' and r['seed']==seed and r['method']==right and r['environment']==env]
            if len(xx)!=2 or len(yy)!=2:return {'complete':False}
            diffs[env]=100*(statistics.mean(xx)-statistics.mean(yy))
        env_diffs[seed]=diffs;by_seed[str(seed)]=statistics.mean(diffs.values())
    loo={str(e):statistics.mean(env_diffs[s][j] for s in SEEDS for j in DEV if j!=e) for e in DEV}
    seed_loo={str(s):{str(e):statistics.mean(v for j,v in env_diffs[s].items() if j!=e) for e in DEV} for s in SEEDS}
    mean=statistics.mean(by_seed.values())
    return {'complete':True,'mean_pp':mean,'per_seed_pp':by_seed,'leave_one_environment_pp':loo,
            'per_seed_leave_one_pp':seed_loo,'signal_pass':mean>=.5 and min(by_seed.values())>=0 and min(loo.values())>0}


def analyze(records,b,require_complete=False):
    expected={(p,m,s,e,q) for p,ids in [('dev8',DEV),('dev16',DEV),('train_retest',RETEST)] for m in ARMS for s in SEEDS for e in ids for q in (0,1)}
    actual=[(r['purpose'],r['method'],r['seed'],r['environment'],r['stream']) for r in records if r['purpose']!='continue']
    train=[(r['method'],r['seed'],r['environment']) for r in records if r['purpose']=='continue']
    grid_ok=len(actual)==432 and set(actual)==expected and len(train)==144 and set(train)=={(m,s,e) for m in ARMS for s in SEEDS for e in TRAIN}
    if require_complete and (not grid_ok or b.cost['continuation_updates']!=288):raise RuntimeError('completed grid/update mismatch')
    out={'complete':grid_ok,'by_method':{},'contrasts':{},'generalization':{},'leave_one_quality':{},'confirmation_unsealed':False}
    for p in ('dev8','dev16','train_retest'):
        out['by_method'][p]={}
        for arm in ARMS:
            for seed in SEEDS:
                rr=[r for r in records if r['purpose']==p and r['method']==arm and r['seed']==seed]
                out['by_method'][p][f'{arm}/{seed}']={'completed':len(rr),'result':aggregate(rr) if len(rr)==16 else None}
                if p=='dev16' and len(rr)==16:
                    out['leave_one_quality'][f'{arm}/{seed}']={str(e):aggregate([r for r in rr if r['environment']!=e]) for e in DEV}
    for arm in ARMS:
        for seed in SEEDS:
            k=f'{arm}/{seed}';tr=out['by_method']['train_retest'][k]['result'];de=out['by_method']['dev16'][k]['result']
            out['generalization'][k]=None if tr is None or de is None else {'train_subset_minus_dev_pp':100*(tr['P_s']-de['P_s']),
                'per_flow_gap_pp':{f:None if tr['per_flow'][f] is None or de['per_flow'][f] is None else 100*(tr['per_flow'][f]-de['per_flow'][f]) for f in C.FLOWS}}
    for x,y in [('RV','S'),('RV','R'),('R','S')]:out['contrasts'][x+'-'+y]=contrast(records,x,y)
    # Fixed Stage A choice C*: all controls reported, no per-environment winner selection.
    cached=read(ROOT/'r20_6g_tsn/artifacts/thesis_message_service_v1_eval_complete_v1/state.json')['records']
    controls={}
    for method,control in [('C0','completion_marginal'),('P0','short_planner')]:
        rr=[r for r in cached if r['purpose']=='reference_development' and r['control']==control]
        controls[method]={**A.aggregate(rr),**A.quality(A.aggregate(rr))}
    controls.update(read(PRIOR/'analysis.json')['results'])
    order=['C0','P','H','D','P0'];eligible=[k for k in order if controls[k]['qualified']]
    best=max(eligible,key=lambda k:(controls[k]['P_s'],-order.index(k))) if eligible else None
    out['controls']=controls;out['C_star']=best
    protected={}
    for seed in SEEDS:
        v=out['by_method']['dev16'][f'RV/{seed}']['result']
        protected[str(seed)]=bool(v and best and v['qualified'] and v['P_s']>=controls[best]['P_s']-.005 and
            all(v['per_flow'][f] is not None and v['per_flow'][f]>=controls[best]['per_flow'][f]-.01 for f in C.FLOWS))
    out['RV_protection_by_seed']=protected
    out['development_gate_passed']=bool(grid_ok and all(protected.values()) and out['contrasts']['RV-S'].get('signal_pass',False) and out['contrasts']['RV-R'].get('signal_pass',False))
    out['formal_confirmation_authorized']=False
    atomic_json(ART/'analysis.json',out);return out


def report(stop,analysis):
    n=stop['new_stage'];ab=stop['A_plus_B'];total=stop['budget']
    lines=['# 合同感知联合恢复v1：阶段B结果与停止','',
        f"程序状态`{stop['status']}`；确认封存，题目和旧停止保持。此报告只读取封存结果，不启动任何环境或训练。",'',
        f"本轮{n['starts']}启动/{n['completed']}完整/{n['failed']}失败，{n['compute_seconds']/60:.6f}分钟，真实更新{n['updates']}。阶段A+B共{ab['starts']}启动、{ab['compute_seconds']/60:.6f}分钟；全部历史累计{total['starts']}启动、{total['compute_seconds']/60:.6f}分钟。预算通过={stop['bounds_met']}。",'',
        f"剩余未完成任务{stop['remaining_planned_tasks']}；错误`{stop['error']}`。源变更{stop['source_changes']}。",'',
        '## 固定检查点业务','', '|检查点|方法/种子|完整评价数|总体按期率%|通过流数/10|联合资格|', '|---|---|---:|---:|---:|---|']
    if analysis:
        for purpose in ('dev8','dev16','train_retest'):
            for key,item in analysis['by_method'][purpose].items():
                v=item['result']
                lines.append(f"|{purpose}|{key}|{item['completed']}|{100*v['P_s']:.6f}|{v['flow_pass_count']}|{v['qualified']}|" if v else f"|{purpose}|{key}|{item['completed']}|未知|未知|未知|")
        lines+=['','## RL/VQ主比较','',f"固定强控制C*={analysis['C_star']}。",'', '|比较|均值pp|种子19/43/67 pp|删单环境范围pp|机制信号通过|','|---|---:|---|---|---|']
        for key,v in analysis['contrasts'].items():
            if not v['complete']:lines.append(f'|{key}|未知|未知|未知|未知|');continue
            vv=list(v['leave_one_environment_pp'].values())
            seed_text=' / '.join(format(v['per_seed_pp'][str(s)],'.6f') for s in SEEDS)
            lines.append(f"|{key}|{v['mean_pp']:.6f}|{seed_text}|{min(vv):.6f} — {max(vv):.6f}|{v['signal_pass']}|")
        lines+=['','## 最终固定训练子集—开发差距','', '|方法/种子|训练子集减开发 pp|','|---|---:|']
        for key,v in analysis['generalization'].items():lines.append(f"|{key}|{v['train_subset_minus_dev_pp']:.6f}|" if v else f'|{key}|未知|')
        lines+=['',f"完整开发门通过={analysis['development_gate_passed']}。无论门通过与否均停止，确认未获本轮授权。未通过时不续训、不扩预算或挑变体；仅保留分层证据。开发集已反复使用，不作为独立确认；固定训练子集差距不等于总体泛化界。",'',
                '完整逐流结果、字节/资源/报告代价、逐种子删单结果见analysis.json；状态与未结批见最终检查点，实际更新见updates.jsonl。初始化与控制沿用阶段A封存证据，不免费重跑。']
    lines+=['', '凭证：[停止与完整成本](../artifacts/thesis_contract_joint_recovery_v1_stage_b/stop_record.json)、[分析](../artifacts/thesis_contract_joint_recovery_v1_stage_b/analysis.json)、[逐执行](../artifacts/thesis_contract_joint_recovery_v1_stage_b/results.jsonl)、[冻结](../artifacts/thesis_contract_joint_recovery_v1_stage_b/freeze.json)。']
    atomic_bytes(REPORT,('\n'.join(lines)+'\n').encode('utf-8'))
    marker='## 47. 合同联合恢复阶段B固定公平验证与停止'
    text=WORK.read_text(encoding='utf-8')
    if marker not in text:
        text+='\n\n'+marker+'\n\n'+f"按授权执行后状态{stop['status']}，新增{n['starts']}启动/{n['completed']}完整/{n['failed']}失败、{n['compute_seconds']/60:.6f}分钟、{n['updates']}真实更新；A+B{ab['starts']}启动/{ab['compute_seconds']/60:.6f}分钟。见[阶段B完整报告]({REPORT.name})。确认封存，不自动续训、扩预算或局部修补；题目和全部旧停止保持。\n"
        atomic_bytes(WORK,text.encode('utf-8'))


def main():
    global REF
    ART.mkdir(exist_ok=False);b=Budget();C.BUDGET=b;E.BUDGET=b;torch.set_num_threads(1)
    records=[];learners={};pending=[];cursor={};frozen=None;manifest=None;analysis=None;error=None;status='not_started'
    original=V.quantile
    def model_quantile(*keys):
        if not keys or keys[0] not in ('planning-event','planning-size','planning-radio'):
            b.cost['actual_future_queries_by_models']+=1;raise RuntimeError('model queried actual random domain')
        C.count('model_random_queries');return original(*keys)
    V.quantile=model_quantile
    try:
        frozen=freeze(b);REF=frozen['reference']['per_flow'];A.REF=REF;A.REF_P=frozen['reference']['P_s']
        learners=load_forks(b);checkpoint(b,learners,pending,cursor,'forks')
        print(json.dumps({'stage_B_started':True,'pid':os.getpid(),'complete_B0_forks_verified':True,
            'planned_executions':576,'max_starts':600,'max_minutes':90,'confirmation_unsealed':False}),flush=True)
        first_checks=[]
        for end in (4,8,12,16):
            for seed in SEEDS:
                for arm in ARMS:
                    name=f'{arm}/{seed}';l=learners[name];b.stage=f'train/{name}/to{end}';pending=[]
                    cursor={'method':arm,'seed':seed,'block_end':end,'phase':'collect'}
                    before=A.model_sha(l['model'])
                    for epno in range(end-4,end):
                        pending.append(execute(b,records,l,arm,seed,TRAIN[epno],'continue',epno+1,collect=True))
                    if before!=A.model_sha(l['model']):raise RuntimeError('batch model changed while collecting')
                    cursor['phase']='update';update(l,pending,arm,seed,b)
                    if end==4:
                        first_checks.append({'method':arm,'seed':seed,'episodes':l['episodes'],'updates':l['continuation_steps'],
                            'actions':[ep['row']['action_sha256'] for ep in pending],
                            'keys':[ep['row']['policy_key_sha256'] for ep in pending]})
                    cursor['phase']='batch_committed';manifest=checkpoint(b,learners,[],cursor,f'{arm}_{seed}_ep{end}');pending=[]
                    print(json.dumps({'batch_complete':name,'episodes':end,'new_starts':b.data['starts']-b.initial['starts'],'new_minutes':b.elapsed()/60}),flush=True)
            if end==4:
                for seed in SEEDS:
                    rr=[x for x in first_checks if x['seed']==seed]
                    if len(rr)!=3 or any(x['actions']!=rr[0]['actions'] or x['keys']!=rr[0]['keys'] for x in rr):
                        raise RuntimeError('matched first batch actions or policy keys differ')
                atomic_json(ART/'mechanism_gate.json',{'passed':True,'checks':first_checks,'Adam_continuation_checked':True,'confirmation_unsealed':False})
            if end in (8,16):
                purpose=f'dev{end}'
                for seed in SEEDS:
                    for arm in ARMS:
                        l=learners[f'{arm}/{seed}'];before=A.pack(l);b.stage=f'{purpose}/{arm}/{seed}'
                        for e in DEV:
                            for stream in (0,1):execute(b,records,l,arm,seed,e,purpose,end,stream)
                        if not _tree_equal(before,A.pack(l)):raise RuntimeError('development changed complete learner state')
                        print(json.dumps({'evaluation_complete':purpose,'method':arm,'seed':seed,'new_starts':b.data['starts']-b.initial['starts']}),flush=True)
                checkpoint(b,learners,[],{'checkpoint':end,'phase':'development_complete'},f'CP{end}')
                analyze(records,b)
        for seed in SEEDS:
            for arm in ARMS:
                l=learners[f'{arm}/{seed}'];before=A.pack(l);b.stage=f'final_train_retest/{arm}/{seed}'
                for e in RETEST:
                    for stream in (0,1):execute(b,records,l,arm,seed,e,'train_retest',16,stream)
                if not _tree_equal(before,A.pack(l)):raise RuntimeError('training-side evaluation changed complete state')
                print(json.dumps({'evaluation_complete':'train_retest','method':arm,'seed':seed,'new_starts':b.data['starts']-b.initial['starts']}),flush=True)
        b.stage='final_analysis';analysis=analyze(records,b,True);b.check()
        status='completed_stage_B_confirmation_sealed'
    except BaseException as exc:
        b.finish(repr(exc));error=repr(exc);status='stopped_budget' if isinstance(exc,Stop) else 'stopped_error'
        atomic_json(ART/'error.json',{'error':error,'traceback':traceback.format_exc()})
    finally:
        try:manifest=checkpoint(b,learners,pending,cursor,'final')
        except BaseException as exc:status='stopped_checkpoint_failure';error=(error or '')+'; '+repr(exc)
        changes=[] if frozen is None else [p for p,h in frozen['guard'].items() if sha(ROOT/p)!=h]
        if changes:status='stopped_source_change';error=(error or '')+'; '+repr(changes)
        b.stage=status;b.save('close');elapsed=b.elapsed();b.data['compute_seconds']=b.initial['compute_seconds']+elapsed
        starts=b.data['starts']-b.initial['starts']
        stop={'status':status,'error':error,'pid':os.getpid(),'budget':b.data,'cost':b.cost,
            'new_stage':{'starts':starts,'completed':b.data['completed']-b.initial['completed'],
                'failed':b.data['failed']-b.initial['failed'],'compute_seconds':elapsed,'updates':b.cost['continuation_updates']},
            'A_plus_B':{'starts':b.phase_starts(),'compute_seconds':b.phase_seconds()},
            'remaining_planned_tasks':576-len(records),'source_changes':changes,'old_stops_unchanged':not changes,
            'confirmation_unsealed':False,'complete_checkpoint':manifest,
            'bounds_met':starts<=600 and elapsed<=5400 and b.phase_starts()<=740 and b.phase_seconds()<=9000 and b.cost['continuation_updates']<=288}
        atomic_json(ART/'stop_record.json',stop)
        print(json.dumps({'status':status,'pid':os.getpid(),'new_starts':starts,'minutes':elapsed/60,'error':error}),flush=True)
        # JSON-only delivery, after authoritative experimental accounting is closed.
        try:
            if analysis is None and frozen is not None:analysis=analyze(records,b)
            report(stop,analysis)
        except BaseException as exc:atomic_json(ART/'delivery_error.json',{'error':repr(exc),'traceback':traceback.format_exc()})


if __name__=='__main__':main()
