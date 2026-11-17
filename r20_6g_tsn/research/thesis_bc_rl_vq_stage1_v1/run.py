"""One-shot stage 1. Timer precedes heavy imports. No resume or retry entry point."""
import time
PROCESS_START = time.perf_counter()
import copy
from dataclasses import asdict
import hashlib
import io
import json
import math
import os
from pathlib import Path
import traceback
import numpy as np
import torch
from ..thesis_message_service_v1 import engine as E, interfaces as F, projection as V
from ..thesis_ue_decomposition_v1.control import choose
from ..thesis_message_service_v1_io_v1.storage import Journal, ProgressView, atomic_json, atomic_bytes
from ..thesis_message_service_v1_io_v1.runtime import rng_state, restore_rng, _tree_equal

ROOT = Path(__file__).resolve().parents[3]
ART = ROOT/'r20_6g_tsn/artifacts/thesis_bc_rl_vq_stage1_v1'
PRIOR = ROOT/'r20_6g_tsn/artifacts/thesis_ue_decomposition_v1'
SEEDS, ARMS = (19,43,67), ('B','BV','R','RV')
REF = dict(zip(E.flow_ids(),(.98828125,.96875,.984375,.9921875,.8229166666666666,
                            .98828125,.98828125,.984375,.96875,.8541666666666666)))
REF_P = .9791024773408137


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def tensor_sha(model):
    h = hashlib.sha256()
    for n,p in model.state_dict().items(): h.update(n.encode());h.update(p.detach().numpy().tobytes())
    return h.hexdigest()
def plain_hash(value): return hashlib.sha256(repr(value).encode()).hexdigest()
def append(name,value):
    with (ART/name).open('a',encoding='utf-8') as out:
        out.write(json.dumps(value,ensure_ascii=False,allow_nan=False)+'\n')
        out.flush();os.fsync(out.fileno())


class Stop(RuntimeError): pass


class Budget:
    def __init__(self):
        self.initial = json.loads((PRIOR/'stop_record.json').read_text(encoding='utf-8'))['budget']
        self.data = copy.deepcopy(self.initial)
        self.data['run_count'] += 1
        self.base = self.initial['compute_seconds']
        self.current = None;self.stage = 'freeze';self.last_save = PROCESS_START
        self.journal = Journal(ART/'ledger')
        if self.journal.latest is not None: raise RuntimeError('existing ledger: no automatic rerun')
        self.progress = ProgressView(ART)
        self.cost = {'teacher_queries':0,'teacher_recomputed':0,'teacher_seconds':0.,
            'vq_snapshots':0,'vq_seconds':0.,'warm_updates':0,'supervised_updates':0,
            'rl_updates':0,'update_seconds':0.,'persistence_seconds':0.,
            'checkpoint_restore_constructions':0}
        self.save('open')
    def elapsed(self): return self.base+time.perf_counter()-PROCESS_START
    def save(self,kind='snapshot'):
        self.data['compute_seconds'] = self.elapsed()
        if self.data['completed']+self.data['failed']+int(self.current is not None)!=self.data['starts']:
            raise RuntimeError('ledger invariant')
        item = {'budget':self.data,'active_execution':self.current,'stage':self.stage,
                'cost':self.cost,'pid':os.getpid(),'confirmation_unsealed':False}
        self.journal.append(kind,copy.deepcopy(item));self.progress.write(item)
        self.last_save = time.perf_counter()
    def check(self):
        if time.perf_counter()-PROCESS_START>=1798 or self.elapsed()>=7198:
            raise Stop('hard time cap; two-second stop reserve')
        if time.perf_counter()-self.last_save>=15:self.save()
    def node(self,kind,n=1):
        self.check()
        self.data['projection_branches' if kind=='projection' else 'model_transitions'] += n
    def start(self,name):
        self.check()
        if self.current is not None:raise RuntimeError('active environment')
        if self.data['starts']-self.initial['starts']>=360 or self.data['starts']>=1100:
            raise Stop('start cap')
        self.data['starts']+=1;self.current={'name':name,'start':self.data['starts']}
        self.save('start')
    def finish(self,error=None):
        if self.current is None:return
        self.data['failed' if error else 'completed']+=1
        self.current=None;self.save('failed' if error else 'completed')


def freeze(b):
    inherited=json.loads((PRIOR/'freeze.json').read_text(encoding='utf-8'))['guard']
    guard=dict(inherited)
    for p in (PRIOR/'freeze.json',PRIOR/'stop_record.json',PRIOR/'results.jsonl',
              ROOT/'r20_6g_tsn/docs/THESIS_BC_RL_VQ_COMPARISON_DESIGN_20261018.md',
              ROOT/'r20_6g_tsn/docs/THESIS_BC_RL_VQ_STAGE1_V1_PROTOCOL_20261018.md',
              Path(__file__),Path(__file__).with_name('__init__.py')):
        guard[p.relative_to(ROOT).as_posix()]=sha(p)
    changes=[p for p,h in inherited.items() if sha(ROOT/p)!=h]
    if changes:raise RuntimeError('inherited scientific sources changed: '+repr(changes))
    doc={'prior_budget':b.initial,'guard':guard,'seeds':SEEDS,'arms':ARMS,
         'new_limits':{'starts':360,'seconds':1800,'updates':864},'planned_starts':356,
         'demo_ids':list(range(4000,4008)),
         'train_ids':{str(s):list(range(4100+100*i,4108+100*i)) for i,s in enumerate(SEEDS)},
         'development_ids':list(range(2000,2008)),'confirmation_unsealed':False,
         'warm_steps':256,'warm_batch':64,'fit_gate':[.95,.90],
         'deployment':'history categorical tau=1; no teacher/VQ/fallback',
         'continuation':{'episodes':8,'batch_episodes':4,'epochs':4,'eta':.1},
         'reference':{'P_s':REF_P,'per_flow':REF},'pid':os.getpid()}
    atomic_json(ART/'freeze.json',doc)
    return doc


def new_learner(seed,b):
    model=F.Policy(seed);opt=torch.optim.Adam(model.parameters(),lr=3e-4)
    b.data['optimizer_constructions']+=1
    return {'model':model,'optimizer':opt,'warm_steps':0,'continue_steps':0,'episodes':0,
            'multipliers':dict.fromkeys(REF,0.),'minibatch_rng':np.random.default_rng(20261018+seed),
            'common_sha256':None,'rng':rng_state()}


def pack_learner(l):
    return {**{k:copy.deepcopy(l[k]) for k in ('warm_steps','continue_steps','episodes','multipliers',
                'common_sha256','rng')},'model':copy.deepcopy(l['model'].state_dict()),
            'optimizer':copy.deepcopy(l['optimizer'].state_dict()),
            'minibatch_rng':copy.deepcopy(l['minibatch_rng'].bit_generator.state)}


def validate(l):
    pars=list(l['model'].parameters());opt=l['optimizer'];steps=l['warm_steps']+l['continue_steps']
    if any(a is not z for a,z in zip(pars,[p for g in opt.param_groups for p in g['params']])):
        raise RuntimeError('optimizer parameter mapping')
    if steps and len(opt.state)!=len(pars):raise RuntimeError('missing Adam moments')
    for p in pars:
        if not torch.isfinite(p).all():raise RuntimeError('nonfinite model')
        if steps:
            m=opt.state[p]
            if set(m)!={'step','exp_avg','exp_avg_sq'} or int(m['step'])!=steps:
                raise RuntimeError('Adam step/moments incomplete')
            if any(not torch.isfinite(m[k]).all() or m[k].shape!=p.shape for k in ('exp_avg','exp_avg_sq')):
                raise RuntimeError('Adam moment invalid')


def save_blob(name,obj):
    path=ART/(name+'.pt');buffer=io.BytesIO();torch.save(obj,buffer)
    atomic_bytes(path,buffer.getvalue())
    loaded=torch.load(path,map_location='cpu',weights_only=True)
    if not _tree_equal(obj,loaded):raise RuntimeError('full tensor/object readback mismatch')
    return {'path':path.name,'sha256':sha(path)}


def checkpoint(b,learners,dataset,pending,records,label,restore_check=False):
    begin=time.perf_counter()
    for l in learners.values():validate(l)
    bundle={'state_origin':'verified_training_session','learners':{k:pack_learner(l) for k,l in learners.items()},
        'rng':rng_state(),'dataset':dataset,'pending_batch':pending,'records':records,
        'budget':copy.deepcopy(b.data),'cost':copy.deepcopy(b.cost),'stage':b.stage,
        'freeze_sha256':sha(ART/'freeze.json'),'confirmation_unsealed':False}
    manifest=save_blob('checkpoint_'+label,bundle)
    if dataset and sha(ART/dataset['path'])!=dataset['sha256']:raise RuntimeError('dataset hash mismatch')
    if restore_check:
        saved_rng=rng_state()
        for key,state in bundle['learners'].items():
            model=F.Policy(0);opt=torch.optim.Adam(model.parameters(),lr=3e-4)
            b.cost['checkpoint_restore_constructions']+=1;b.data['optimizer_constructions']+=1
            model.load_state_dict(state['model']);opt.load_state_dict(state['optimizer'])
            if not _tree_equal(model.state_dict(),state['model']) or not _tree_equal(opt.state_dict(),state['optimizer']):
                raise RuntimeError('full Adam/model restoration mismatch')
        restore_rng(bundle['rng'])
        if not _tree_equal(saved_rng,rng_state()):raise RuntimeError('RNG restore mismatch')
    atomic_json(ART/'latest_checkpoint.json',manifest)
    b.cost['persistence_seconds']+=time.perf_counter()-begin;b.save('checkpoint')
    return manifest


def clear():
    for fn in (E.knowledge,E.legal_actions,V.state_projection,V.action_projection):fn.cache_clear()


def public_check(obs):
    if any(m.generation>obs.tick for m in obs.messages):raise RuntimeError('future arrival leak')
    if any(r.release>obs.tick for r in obs.reports):raise RuntimeError('future terminal report leak')
    for tb in obs.tbs:
        for end,result in zip(tb.ends,tb.outcomes):
            if result is not None and end+E.C['decode']+E.C['feedback']>obs.tick:
                raise RuntimeError('ACK released early')


def teacher(obs,actions,b,audit=False):
    start=time.perf_counter();action,info=choose(obs,actions,audit=audit)
    b.cost['teacher_queries']+=1;b.cost['teacher_recomputed']+=info['recomputed']
    b.cost['teacher_seconds']+=time.perf_counter()-start
    if action not in actions or (audit and not info['equivalence_passed']):
        raise RuntimeError('illegal or inequivalent public teacher')
    return actions.index(action)


def execute(b,records,purpose,namespace,env_id,method,seed=19,model=None,stream=0,collect=False,audit=False):
    if namespace=='confirmation':raise RuntimeError('confirmation sealed')
    if namespace=='train' and env_id not in set(range(4000,4008))|set(range(4100,4108))|set(range(4200,4208))|set(range(4300,4308)):
        raise RuntimeError('unregistered training ID')
    if namespace=='development' and env_id not in range(2000,2008):raise RuntimeError('unregistered dev ID')
    b.start(f'{purpose}/{method}/{seed}/{namespace}:{env_id}/{stream}')
    begin=time.perf_counter();action_sec=control_sec=env_sec=0.;traj=[];action_digest=hashlib.sha256()
    try:
        clear();t=time.perf_counter()
        inputs=E.fixture() if namespace=='technical' else E.input_messages(namespace,env_id)
        key=E.SPEC['technical']['fixture_key'] if namespace=='technical' else f'{namespace}:{env_id}'
        env=E.Environment(inputs,key=key);env_sec+=time.perf_counter()-t
        while not env.done:
            b.check();obs=env.observation;public_check(obs)
            t=time.perf_counter();actions=E.legal_actions(obs);action_sec+=time.perf_counter()-t
            t=time.perf_counter()
            data=F.features(obs,actions,'history') if collect or method!='teacher' else None
            if method=='teacher':
                selected=teacher(obs,actions,b,audit);lp=value=0.
            else:
                with torch.no_grad():
                    logits,v=model(data);logp=torch.log_softmax(logits,0)
                if not torch.isfinite(logp).all() or not torch.isfinite(v):raise RuntimeError('nonfinite rollout')
                u=(E.quantile('training-policy',seed,env_id,obs.index) if namespace=='train' else
                   E.quantile('evaluation-policy',namespace,env_id,stream,obs.index))
                selected=F.sample_index(logits.numpy(),u);lp=float(logp[selected]);value=float(v)
            control_sec+=time.perf_counter()-t
            if collect:
                traj.append({'features':data,'selected':selected,'label':selected if method=='teacher' else None,
                    'old_logp':lp,'old_value':value,'observation':asdict(obs),'actions':[asdict_action(a) for a in actions],
                    'observation_sha256':plain_hash(obs),'actions_sha256':plain_hash(actions)})
            action_digest.update(repr((obs.index,actions[selected])).encode())
            t=time.perf_counter();env.step(actions[selected]);env_sec+=time.perf_counter()-t
        metrics=env.metrics();signals=F.terminal_signals(env,REF,{})
        if abs(metrics['P_s']-signals['raw'])>1e-14 or metrics['per_flow']!=signals['per_flow']:
            raise RuntimeError('terminal public report reconstruction failed')
        for step in traj:step['target']=signals['raw']
        row={'purpose':purpose,'method':method,'seed':seed,'namespace':namespace,'environment':env_id,
             'stream':stream,'seconds':time.perf_counter()-begin,'controller_seconds':control_sec,
             'action_generation_seconds':action_sec,'environment_seconds':env_sec,
             'action_sha256':action_digest.hexdigest(),**metrics}
        records.append(row);append('results.jsonl',row);b.finish()
        return {'row':row,'trajectory':traj,'signals':signals}
    except BaseException as error:
        b.finish(repr(error));raise


def asdict_action(action):return [asdict(c) for c in action]
def unpack_obs(step):
    v=step['observation']
    return E.Observation(v['tick'],v['index'],tuple(E.Message(**m) for m in v['messages']),
        tuple(E.TB(t['tbid'],t['ue'],tuple(E.Part(**p) for p in t['parts']),tuple(t['ends']),tuple(t['outcomes'])) for t in v['tbs']),
        tuple(E.Report(**r) for r in v['reports']))


def add_labels(batch,arm,b):
    for episode in batch:
        for s in episode['trajectory']:
            b.check();obs=unpack_obs(s);actions=E.legal_actions(obs)
            if plain_hash(obs)!=s['observation_sha256'] or plain_hash(actions)!=s['actions_sha256']:
                raise RuntimeError('public snapshot/action reconstruction mismatch')
            if arm in ('B','BV'):s['label']=teacher(obs,actions,b)
            if arm in ('BV','RV'):
                t=time.perf_counter();base=V.state_projection(obs)['vector'][0]
                s['q']=torch.tensor([len(obs.messages)*(V.action_projection(obs,a)[0][0]-base) for a in actions],dtype=torch.float64)
                b.cost['vq_snapshots']+=1;b.cost['vq_seconds']+=time.perf_counter()-t


def ranking(logits,q):
    delta=q[:,None]-q[None,:];mask=delta>1e-10
    if not mask.any():return logits.sum()*0
    return (delta[mask]*torch.nn.functional.softplus(-(logits[:,None]-logits[None,:])[mask])).sum()/delta[mask].sum()


def step_optimizer(l,loss,b,kind,first=False):
    b.check();model,opt=l['model'],l['optimizer'];old=tensor_sha(model)
    if not torch.isfinite(loss):raise RuntimeError('nonfinite loss')
    opt.zero_grad(set_to_none=True);loss.backward()
    if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):raise RuntimeError('nonfinite gradient')
    norm=float(torch.nn.utils.clip_grad_norm_(model.parameters(),.5))
    before=[p.detach().clone() for p in model.parameters()] if first else None
    grads=[p.grad.detach().clone() for p in model.parameters()] if first else None
    head_grads=[float(head[-1].weight.grad.norm()) for head in (model.actor,model.critic)]
    if b.data['training_updates']-b.initial['training_updates']>=864:raise Stop('864 new actual updates cap')
    opt.step();b.data['training_updates']+=1;b.cost[kind+'_updates']+=1
    l['warm_steps' if kind=='warm' else 'continue_steps']+=1;l['rng']=rng_state();validate(l)
    check=None
    if first:
        error=max(float((p.detach()-(z-3e-4*g/(g.abs()+opt.defaults['eps']))).abs().max()) for p,z,g in zip(model.parameters(),before,grads))
        check={'max_Adam_error':error,'head_gradient_norms':head_grads,'parameter_changed':old!=tensor_sha(model),
               'all_steps_one':all(int(s['step'])==1 for s in opt.state.values())}
        if error>1e-12 or min(head_grads)<=0 or not check['parameter_changed'] or not check['all_steps_one']:
            raise RuntimeError('first real Adam update check failed')
    return {'loss':float(loss.detach()),'gradient_norm':norm,'first_update_check':check}


def warm(l,demos,seed,b,learners,dataset,records):
    begin=time.perf_counter();b.stage=f'warm/{seed}'
    for k in range(256):
        b.check();samples=[]
        for _ in range(64):
            ep=demos[int(l['minibatch_rng'].integers(len(demos)))];samples.append(ep['trajectory'][int(l['minibatch_rng'].integers(len(ep['trajectory'])))])
        losses=[]
        for s in samples:
            logits,value=l['model'](s['features'])
            losses.append(-torch.log_softmax(logits,0)[s['label']]+.5*(value-s['target'])**2)
        info=step_optimizer(l,torch.stack(losses).mean(),b,'warm',first=k==0)
        append('updates.jsonl',{'phase':'warm','seed':seed,'step':k+1,**info})
        if k in (0,63,127,191,255):
            checkpoint(b,learners,dataset,[],records,f'warm_{seed}_{k+1}',restore_check=k in (0,255))
            print(json.dumps({'stage':b.stage,'step':k+1,'seconds':time.perf_counter()-PROCESS_START}),flush=True)
    b.cost['update_seconds']+=time.perf_counter()-begin
    probs=[];agreed=0
    with torch.no_grad():
        for ep in demos:
            for s in ep['trajectory']:
                b.check()
                if len(s['actions'])<=1:continue
                logits,_=l['model'](s['features']);probs.append(float(torch.softmax(logits,0)[s['label']]))
                agreed+=int(int(logits.argmax())==s['label'])
    result={'seed':seed,'multi_action_states':len(probs),'agreement':agreed/len(probs),
            'teacher_probability':float(np.mean(probs)),'warm_steps':l['warm_steps'],'model_sha256':tensor_sha(l['model'])}
    result['passed']=result['agreement']>=.95 and result['teacher_probability']>=.9
    l['common_sha256']=result['model_sha256'];append('fit.jsonl',result)
    print(json.dumps({'fit':result}),flush=True)
    return result


def continue_update(l,batch,arm,seed,b):
    begin=time.perf_counter();targets=[];advantages=[]
    for ep in batch:
        sig=ep['signals'];z=sig['raw']+sum(l['multipliers'][f]*sig['constraints'][f] for f in REF)
        targets.append(z);advantages.append(torch.tensor([z-s['old_value'] for s in ep['trajectory']],dtype=torch.float64))
    for epoch in range(4):
        episodic=[]
        for j,ep in enumerate(batch):
            pairs=[l['model'](s['features']) for s in ep['trajectory']]
            if arm in ('B','BV'):
                actor=torch.stack([-torch.log_softmax(logits,0)[s['label']] for (logits,v),s in zip(pairs,ep['trajectory'])]).mean()
                target=ep['signals']['raw']
            else:
                new=torch.stack([torch.log_softmax(logits,0)[s['selected']] for (logits,v),s in zip(pairs,ep['trajectory'])])
                ratio=torch.exp(new-torch.tensor([s['old_logp'] for s in ep['trajectory']],dtype=torch.float64))
                actor=-torch.minimum(ratio*advantages[j],ratio.clamp(.8,1.2)*advantages[j]).mean();target=targets[j]
            value=torch.stack([v for logits,v in pairs]);loss=actor+.5*((value-target)**2).mean()
            if arm in ('BV','RV'):
                loss=loss+.1*torch.stack([ranking(logits,s['q']) for (logits,v),s in zip(pairs,ep['trajectory'])]).mean()
            episodic.append(loss)
        info=step_optimizer(l,torch.stack(episodic).mean(),b,'supervised' if arm in ('B','BV') else 'rl')
        append('updates.jsonl',{'phase':'continue','arm':arm,'seed':seed,'step':l['continue_steps'],**info})
    if arm in ('R','RV'):
        means={f:float(np.mean([ep['signals']['per_flow'][f] for ep in batch if ep['signals']['per_flow'][f] is not None]))
                 if any(ep['signals']['per_flow'][f] is not None for ep in batch) else None for f in REF}
        l['multipliers']=F.multiplier_update(l['multipliers'],means,REF)
    l['episodes']+=4;b.cost['update_seconds']+=time.perf_counter()-begin


def clone(l,b):
    result=new_learner(0,b);packed=pack_learner(l)
    result['model'].load_state_dict(packed['model']);result['optimizer'].load_state_dict(packed['optimizer'])
    for k in ('warm_steps','continue_steps','episodes','multipliers','common_sha256','rng'):result[k]=copy.deepcopy(packed[k])
    result['minibatch_rng'].bit_generator.state=copy.deepcopy(packed['minibatch_rng'])
    if not _tree_equal(pack_learner(result),packed):raise RuntimeError('common initialization clone mismatch')
    validate(result);return result


def remaining_check(b,seconds):
    if time.perf_counter()-PROCESS_START+seconds>=1798 or b.elapsed()+seconds>=7198:
        raise Stop('estimated remaining frozen plan does not fit hard time cap')


def run():
    if ART.exists() and any(ART.iterdir()):raise RuntimeError('isolated directory exists: no retry/reset')
    ART.mkdir(parents=True,exist_ok=True)
    b=Budget();E.BUDGET=b;torch.set_num_threads(1)
    records=[];learners={};dataset=None;pending=[];fits=[];status='not_started';reason=None;manifest=None
    frozen=None
    try:
        frozen=freeze(b);b.stage='technical'
        for seed in SEEDS:learners[f'BC0/{seed}']=new_learner(seed,b)
        checkpoint(b,learners,dataset,pending,records,'initial',restore_check=True)
        t1=execute(b,records,'technical','technical',0,'teacher',audit=True)
        t2=execute(b,records,'technical','technical',0,'teacher')
        s1=execute(b,records,'technical','technical',0,'student',model=learners['BC0/19']['model'])
        s2=execute(b,records,'technical','technical',0,'student',model=learners['BC0/19']['model'])
        if t1['row']['action_sha256']!=t2['row']['action_sha256'] or s1['row']['action_sha256']!=s2['row']['action_sha256']:
            raise RuntimeError('teacher/sample random-key reproducibility')
        atomic_json(ART/'technical.json',{'legal_public_teacher':True,'original_action_equivalence':True,
            'public_terminal_reconstruction':True,'random_keys_reproducible':True,'complete_initial_save':True})
        b.stage='common_teacher';demos=[]
        for env_id in range(4000,4008):
            demos.append(execute(b,records,'demo','train',env_id,'teacher',collect=True))
            print(json.dumps({'demo':env_id,'new_starts':b.data['starts']-b.initial['starts'],'seconds':time.perf_counter()-PROCESS_START}),flush=True)
        dataset=save_blob('common_teacher_data',demos)
        checkpoint(b,learners,dataset,pending,records,'demos')
        for seed in SEEDS:fits.append(warm(learners[f'BC0/{seed}'],demos,seed,b,learners,dataset,records))
        atomic_json(ART/'fit_gate.json',{'seeds':fits,'all_passed':all(r['passed'] for r in fits)})
        if not all(r['passed'] for r in fits):
            status='stopped_BC_fit_gate';reason='fixed 256-step public BC failed preregistered 95% / 0.90 gate; no four-arm learning/evaluation'
            raise Stop(reason)
        remaining_check(b,1350)
        b.stage='clone'
        for seed in SEEDS:
            for arm in ARMS:learners[f'{arm}/{seed}']=clone(learners[f'BC0/{seed}'],b)
        checkpoint(b,learners,dataset,pending,records,'forked',restore_check=True)
        b.stage='BC0_development'
        for seed in SEEDS:
            for env_id in range(2000,2008):
                for stream in range(2):execute(b,records,'BC0_dev','development',env_id,'BC0',seed,learners[f'BC0/{seed}']['model'],stream)
        for i,seed in enumerate(SEEDS):
            for batch_i in range(2):
                for arm in ARMS:
                    b.stage=f'continue/{seed}/{arm}/{batch_i+1}';l=learners[f'{arm}/{seed}'];pending=[]
                    for j in range(4):
                        env_id=4100+100*i+4*batch_i+j
                        pending.append(execute(b,records,'continue','train',env_id,arm,seed,l['model'],collect=True))
                        checkpoint(b,learners,dataset,pending,records,f'pending_{arm}_{seed}_{batch_i}_{j}')
                    add_labels(pending,arm,b);continue_update(l,pending,arm,seed,b);pending=[]
                    checkpoint(b,learners,dataset,pending,records,f'CP{l["episodes"]}_{arm}_{seed}')
                    print(json.dumps({'stage':b.stage,'episodes':l['episodes'],'new_starts':b.data['starts']-b.initial['starts'],'seconds':time.perf_counter()-PROCESS_START}),flush=True)
        b.stage='CP8_development'
        for seed in SEEDS:
            for arm in ARMS:
                for env_id in range(2000,2008):
                    for stream in range(2):execute(b,records,'CP8_dev','development',env_id,arm,seed,learners[f'{arm}/{seed}']['model'],stream)
        b.stage='same_machine_rule'
        for env_id in range(2000,2008):execute(b,records,'rule_dev','development',env_id,'teacher')
        status='completed_stage1_confirmation_sealed';reason='authorized 8-episode stage complete; no automatic CP16/confirmation'
    except BaseException as error:
        if status=='not_started':status='stopped_budget' if isinstance(error,Stop) else 'stopped_error'
        reason=reason or repr(error)
        if not isinstance(error,Stop):atomic_json(ART/'error.json',{'error':repr(error),'traceback':traceback.format_exc()})
    finally:
        b.stage='stopped'
        if b.current is not None:b.finish(reason or 'unclosed execution at stop')
        try:manifest=checkpoint(b,learners,dataset,pending,records,'final',restore_check=True)
        except BaseException as error:
            status='stopped_checkpoint_failure';reason=(reason or '')+'; final full-state failure: '+repr(error)
        changes=[] if frozen is None else [p for p,h in frozen['guard'].items() if sha(ROOT/p)!=h]
        if changes:status='stopped_source_change';reason='frozen scientific source changed'
        b.save('stop');budget=copy.deepcopy(b.data)
        stop={'status':status,'reason':reason,'budget':budget,'cost':b.cost,
            'new_starts':budget['starts']-b.initial['starts'],'new_completed':budget['completed']-b.initial['completed'],
            'new_failed':budget['failed']-b.initial['failed'],'new_compute_seconds':budget['compute_seconds']-b.base,
            'new_actual_updates':budget['training_updates']-b.initial['training_updates'],
            'confirmation_unsealed':False,'CP16_authorized':False,'old_source_changes':changes,
            'complete_checkpoint':manifest,'fit':fits,'pid':os.getpid(),
            'bounds_met':budget['starts']-b.initial['starts']<=360 and budget['starts']<=1100 and
                         budget['compute_seconds']-b.base<=1800 and budget['compute_seconds']<=7200,
            'remaining_plan':{'BC0_dev':48-sum(r['purpose']=='BC0_dev' for r in records),
                'continue':96-sum(r['purpose']=='continue' for r in records),
                'CP8_dev':192-sum(r['purpose']=='CP8_dev' for r in records),
                'rule_dev':8-sum(r['purpose']=='rule_dev' for r in records)}}
        atomic_json(ART/'stop_record.json',stop);print(json.dumps(stop,ensure_ascii=False),flush=True)


if __name__=='__main__':run()
