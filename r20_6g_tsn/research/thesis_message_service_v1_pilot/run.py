"""Frozen episodic PPO and budgeted staged evaluation. No automatic extension."""
import time
PROCESS_START = time.perf_counter()
from pathlib import Path
from contextlib import contextmanager
import hashlib
import io
import json
import math
import os
import sys
import traceback

import numpy as np
import torch

from ..thesis_message_service_v1 import engine as E
from ..thesis_message_service_v1.engine import SPEC,Environment,legal_actions,input_messages,quantile,flow_ids
from ..thesis_message_service_v1.projection import state_projection,action_projection
from ..thesis_message_service_v1.controls import CONTROLS
from ..thesis_message_service_v1.interfaces import (Policy,features,sample_index,terminal_signals,multiplier_update)

ROOT = E.ROOT
ART = ROOT/'artifacts/thesis_message_service_v1_pilot'
BASE = ROOT/'artifacts/thesis_message_service_v1'
CFG = SPEC['future_learning_NOT_AUTHORIZED']
PPO = CFG['PPO']
ARMS,SEEDS,FLOWS = SPEC['policy']['arms'],SPEC['policy']['seeds'],flow_ids()


def atomic_json(path,data):
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    tmp.replace(path)


def model_sha(model):
    h = hashlib.sha256()
    for n,p in model.state_dict().items():
        h.update(n.encode());h.update(p.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def checkpoint(model,arm,seed,episode):
    path = ART/'weights'/f'{arm}_{seed}_{episode:02d}.pt'
    blob = io.BytesIO();torch.save(model.state_dict(),blob)
    tmp = path.with_suffix('.tmp');tmp.write_bytes(blob.getvalue());tmp.replace(path)
    loaded = torch.load(io.BytesIO(path.read_bytes()),weights_only=True,map_location='cpu')
    if any(not torch.equal(v,loaded[k]) for k,v in model.state_dict().items()):
        raise RuntimeError('checkpoint roundtrip mismatch')
    return {'path':str(path.relative_to(ROOT.parent)).replace('\\','/'),'sha256':model_sha(model)}


def load_model(arm,seed,episode):
    model = Policy(seed)
    path = ART/'weights'/f'{arm}_{seed}_{episode:02d}.pt'
    model.load_state_dict(torch.load(io.BytesIO(path.read_bytes()),weights_only=True,map_location='cpu'))
    return model


class BudgetStop(RuntimeError):
    pass


class Budget:
    def __init__(self,prior):
        self.data = dict(prior)
        self.base_seconds = prior['compute_seconds']
        self.starts_at_entry = prior['starts']
        self.current = None
        self.last_save = time.perf_counter()
        self.stage = 'reference_development'
        self.confirmation_unsealed = False

    def elapsed(self):
        return self.base_seconds+time.perf_counter()-PROCESS_START

    def check(self):
        # Reserve two seconds for a stop record rather than overrun the hard cap.
        if self.elapsed() >= CFG['total_compute_seconds_cap']-2:
            raise BudgetStop('120min cumulative cap; stop-record reserve')
        if time.perf_counter()-self.last_save >= 15:
            self.save()

    def save(self):
        self.data['compute_seconds'] = self.elapsed()
        atomic_json(ART/'budget.json',self.data)
        atomic_json(ART/'progress.json',{'pid':os.getpid(),'stage':self.stage,'active_execution':self.current,
                    'confirmation_unsealed':self.confirmation_unsealed,'budget':self.data})
        self.last_save = time.perf_counter()

    def node(self,kind,n=1):
        self.check()
        field = 'projection_branches' if kind=='projection' else 'model_transitions'
        self.data[field] += n
        # The technical-only aggregate node limits are not learning limits.
        # Per-action/per-projection limits remain enforced by the frozen kernel.

    def start(self,name):
        self.check()
        if self.data['starts'] >= CFG['total_start_cap_including_technical_and_failures']:
            raise BudgetStop('1100 cumulative starts cap')
        self.data['starts'] += 1
        self.current = {'start':self.data['starts'],'name':name,'begin_seconds':self.elapsed()}
        self.save()

    def finish(self,error=None):
        key = 'failed' if error else 'completed'
        self.data[key] += 1
        record = {**self.current,'status':key,'error':error,'end_seconds':self.elapsed()}
        with (ART/'starts.jsonl').open('a',encoding='utf-8') as out:
            out.write(json.dumps(record,ensure_ascii=False)+'\n')
        self.current = None
        self.save()


def clear_caches():
    for fn in (E.knowledge,legal_actions,state_projection,action_projection):
        fn.cache_clear()


class State:
    def __init__(self,budget):
        self.budget = budget
        self.records = []
        self.updates = []
        self.reference = None
        self.reference_name = None
        self.gate = None
        self.chosen = {}
        self.start_seconds = budget.elapsed()

    def save(self):
        atomic_json(ART/'state.json',{'reference_name':self.reference_name,'reference':self.reference,
                    'chosen_checkpoints':self.chosen,'gate':self.gate,'records':self.records,'updates':self.updates})


def execute(state,purpose,namespace,env_id,arm=None,seed=None,episode=None,stream=0,model=None,control=None,collect=False):
    b = state.budget
    b.start(f'{purpose}/{arm or control}/{seed}/{episode}/{namespace}:{env_id}/q{stream}')
    start = time.perf_counter()
    try:
        clear_caches()
        messages = input_messages(namespace,env_id)
        env = Environment(messages,key=f'{namespace}:{env_id}')
        trajectory = []
        decisions = max_actions = 0
        while not env.done:
            b.check()
            obs = env.observation
            actions = legal_actions(obs)
            max_actions = max(max_actions,len(actions))
            if control:
                action = CONTROLS[control](obs,actions)
            else:
                data = features(obs,actions,arm)
                with torch.no_grad():
                    logits,value = model(data)
                    logvector = torch.log_softmax(logits,0)
                if not torch.isfinite(logvector).all() or not torch.isfinite(value):
                    raise RuntimeError('nonfinite rollout')
                u = (quantile('training-policy',seed,env_id,obs.index) if collect else
                     quantile('evaluation-policy',namespace,env_id,stream,obs.index))
                choice = sample_index(logits.cpu().numpy(),u)
                action = actions[choice]
                if collect:
                    trajectory.append((data,choice,float(logvector[choice]),float(value)))
            env.step(action)
            decisions += 1
        metrics = env.metrics()
        signals = terminal_signals(env,state.reference['per_flow'],{}) if state.reference is not None else None
        if signals is not None and abs(signals['raw']-metrics['P_s'])>1e-14:
            raise RuntimeError('public reward and final objective diverged')
        row = {'purpose':purpose,'namespace':namespace,'environment':env_id,'arm':arm,'seed':seed,
               'episode':episode,'stream':stream,'control':control,'seconds':time.perf_counter()-start,
               'decisions':decisions,'max_actions':max_actions,**metrics}
        state.records.append(row)
        with (ART/'results.jsonl').open('a',encoding='utf-8') as out:
            out.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')
        b.finish()
        return row,trajectory,signals
    except BaseException as ex:
        b.finish(type(ex).__name__+': '+str(ex))
        raise


def aggregate(rows):
    if not rows:
        return None
    result = {'P_s':float(np.mean([r['P_s'] for r in rows])),'per_flow':{}}
    for f in FLOWS:
        vals = [r['per_flow'][f] for r in rows if r['per_flow'][f] is not None]
        result['per_flow'][f] = float(np.mean(vals)) if vals else None
    return result


def qualified(value,reference):
    return (value is not None and value['P_s']>=reference['P_s']-.005 and
            all(value['per_flow'][f] is not None and reference['per_flow'][f] is not None and
                value['per_flow'][f]>=reference['per_flow'][f]-.01 for f in FLOWS))


def rows_for(state,purpose,arm=None,seed=None,episode=None):
    return [r for r in state.records if r['purpose']==purpose and r['arm']==arm and r['seed']==seed and r['episode']==episode]


def evaluate_model(state,purpose,namespace,ids,arm,seed,episode,model):
    for env_id in ids:
        for stream in range(2):
            execute(state,purpose,namespace,env_id,arm,seed,episode,stream,model=model)
    state.save()


def update_model(state,learner,batch,arm,seed):
    b = state.budget
    model,opt = learner['model'],learner['optimizer']
    targets,advantages = [],[]
    for row,traj,signals in batch:
        z = signals['raw']+sum(learner['multipliers'][f]*signals['constraints'][f] for f in FLOWS)
        targets.append(z)
        advantages.append(torch.tensor([z-x[3] for x in traj],dtype=torch.float64))
    before_sha = model_sha(model)
    first = learner['updates']==0
    check = None
    diagnostics = []
    before_logits = None
    if first:
        with torch.no_grad(): before_logits = model(batch[0][1][0][0])[0].clone()
    for epoch in range(4):
        b.check()
        actor_losses,critic_losses,ratios_all = [],[],[]
        for j,(_,traj,_) in enumerate(batch):
            pairs = [model(x[0]) for x in traj]
            new_selected = torch.stack([torch.log_softmax(z,0)[x[1]] for (z,v),x in zip(pairs,traj)])
            old = torch.tensor([x[2] for x in traj],dtype=torch.float64)
            ratios = torch.exp(new_selected-old)
            surrogate = torch.minimum(ratios*advantages[j],ratios.clamp(.8,1.2)*advantages[j])
            actor_losses.append(-surrogate.mean())
            values = torch.stack([v for z,v in pairs])
            critic_losses.append(((values-targets[j])**2).mean())
            ratios_all.append(ratios.detach())
        actor = torch.stack(actor_losses).mean()
        critic = torch.stack(critic_losses).mean()
        loss = actor+.5*critic
        if not torch.isfinite(loss): raise RuntimeError('nonfinite PPO loss')
        opt.zero_grad(set_to_none=True);loss.backward()
        pars = dict(model.named_parameters())
        if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in pars.values()):
            raise RuntimeError('nonfinite PPO gradient')
        actor_grad = float(model.actor[-1].weight.grad.norm())
        critic_grad = float(model.critic[-1].weight.grad.norm())
        norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(),.5))
        verify = first and epoch==0
        old_p = {n:p.detach().clone() for n,p in pars.items()} if verify else None
        grads = {n:p.grad.detach().clone() for n,p in pars.items() if p.grad is not None} if verify else None
        b.check()
        if b.data['training_updates']>=144:
            raise RuntimeError('144 optimizer-step ceiling; no extension')
        opt.step()
        b.data['training_updates'] += 1
        learner['updates'] += 1
        if any(not torch.isfinite(p).all() for p in pars.values()): raise RuntimeError('nonfinite parameter')
        if verify:
            errors = [float((pars[n].detach()-(old_p[n]-PPO['learning_rate']*g/(g.abs()+opt.defaults['eps']))).abs().max()) for n,g in grads.items()]
            with torch.no_grad(): after_logits = model(batch[0][1][0][0])[0]
            logprob_change = float((torch.log_softmax(after_logits,0)-torch.log_softmax(before_logits,0)).abs().max())
            check = {'max_first_Adam_error':max(errors),'actor_head_gradient':actor_grad,
                     'critic_head_gradient':critic_grad,'parameter_changed':model_sha(model)!=before_sha,
                     'first_state_steps_one':all(int(s['step'])==1 for s in opt.state.values()),
                     'first_observation_logprob_change':logprob_change}
            if max(errors)>1e-12 or actor_grad<=0 or critic_grad<=0 or not check['parameter_changed'] or not check['first_state_steps_one'] or logprob_change<=0:
                raise RuntimeError('real first update mechanism failed')
        diagnostics.append({'epoch':epoch+1,'actor':float(actor.detach()),'critic':float(critic.detach()),
                            'loss':float(loss.detach()),'gradient_norm_before_clip':norm,
                            'actor_gradient':actor_grad,'critic_gradient':critic_grad,
                            'clip_fraction':float(torch.cat(ratios_all).sub(1).abs().gt(.2).double().mean())})
    flow_means = {}
    for f in FLOWS:
        vals = [sig['per_flow'][f] for _,_,sig in batch if sig['per_flow'][f] is not None]
        flow_means[f] = float(np.mean(vals)) if vals else None
    learner['multipliers'] = multiplier_update(learner['multipliers'],flow_means,state.reference['per_flow'])
    learner['episodes'] += len(batch)
    if learner['updates'] != learner['episodes']:
        raise RuntimeError('four-episode/four-epoch accounting mismatch')
    state.updates.append({'arm':arm,'seed':seed,'episode':learner['episodes'],'actual_optimizer_steps':learner['updates'],
                          'before_sha256':before_sha,'after_sha256':model_sha(model),'real_update_check':check,
                          'multipliers':learner['multipliers'],'batch_raw_mean':float(np.mean([r['P_s'] for r,_,s in batch])),
                          'epochs':diagnostics})
    atomic_json(ART/'updates.json',state.updates)
    b.save()


def prefix_cost(checkpoint):
    return 16+checkpoint+(16 if checkpoint>=8 else 0)+(16 if checkpoint>=16 else 0)+(35+40)/9


def development_gate(state):
    metrics = {}
    for arm in ARMS:
        for seed in SEEDS:
            key = f'{arm}/{seed}'
            metrics[key] = {}
            hit = None
            for cp in (0,8,16):
                value = aggregate(rows_for(state,'initial' if cp==0 else 'development',arm,seed,cp))
                metrics[key][str(cp)] = value
                if hit is None and qualified(value,state.reference): hit = cp
            state.chosen[key] = 16 if hit is None else hit
            metrics[key]['first_qualified'] = hit
    changes = [metrics[f'VQ_guided/{s}']['16']['P_s']-metrics[f'VQ_guided/{s}']['0']['P_s'] for s in SEEDS]
    quality = all(qualified(metrics[f'VQ_guided/{s}']['16'],state.reference) for s in SEEDS)
    signal = float(np.mean(changes))>=.005 and min(changes)>=0
    savings = {}
    for arm in ('history','VQ_state'):
        guide_cost,control_cost,per_seed = [],[],{}
        for seed in SEEDS:
            g = metrics[f'VQ_guided/{seed}']['first_qualified']
            c = metrics[f'{arm}/{seed}']['first_qualified']
            gc = prefix_cost(g) if g is not None else prefix_cost(16)
            cc = prefix_cost(c) if c is not None else prefix_cost(16)
            guide_cost.append(gc);control_cost.append(cc)
            per_seed[str(seed)] = {'guided_first_hit':g,'control_first_hit':c,
                'saving_lower_bound':1-gc/cc,'control_right_censored':c is None}
        savings[arm] = {'saving_lower_bound':1-sum(guide_cost)/sum(control_cost),'per_seed':per_seed}
    efficiency = (all(metrics[f'VQ_guided/{s}']['first_qualified'] not in (None,0) for s in SEEDS)
                  and all(x['saving_lower_bound']>=.25 and min(v['saving_lower_bound'] for v in x['per_seed'].values())>=0 for x in savings.values()))
    # Secondary business route is prespecified; same chosen policy, no best-score weights.
    business_gains = [metrics[f'VQ_guided/{s}'][str(state.chosen[f'VQ_guided/{s}'])]['P_s']-state.reference['P_s'] for s in SEEDS]
    business = float(np.mean(business_gains))>=.005 and min(business_gains)>=0
    gate = {'guided_quality_at16':quality,'noninitialization_signal':signal,'guided16_minus_initial':dict(zip(map(str,SEEDS),changes)),
            'efficiency_candidate':efficiency,'business_candidate_point_screen':business,'savings':savings,
            'metrics':metrics,'confirmation_admissible':bool(quality and signal and (efficiency or business))}
    state.gate = gate
    atomic_json(ART/'development_gate.json',gate);state.save()
    return gate


def run(state):
    b = state.budget
    # Choose one same-information reference before constructing learners.
    for name in SPEC['controls']['names']:
        for env_id in range(2000,2008):
            execute(state,'reference_development','development',env_id,control=name)
        print(json.dumps({'stage':'reference_development','method':name,'starts':b.data['starts'],'minutes':b.elapsed()/60}),flush=True)
    aggregates = {name:aggregate([r for r in state.records if r['purpose']=='reference_development' and r['control']==name]) for name in SPEC['controls']['names']}
    name = max(SPEC['controls']['names'],key=lambda k:aggregates[k]['P_s'])
    state.reference_name,state.reference = name,aggregates[name]
    if any(v is None for v in state.reference['per_flow'].values()): raise RuntimeError('reference per-flow target undefined')
    atomic_json(ART/'reference_frozen_before_learning.json',{'name':name,'reference':state.reference,'all_methods':aggregates})
    learners = {}
    b.stage = 'initialization_evaluation'
    for arm in ARMS:
        for seed in SEEDS:
            model = Policy(seed)
            opt = torch.optim.Adam(model.parameters(),lr=PPO['learning_rate'])
            b.data['optimizer_constructions'] += 1
            learners[(arm,seed)] = {'model':model,'optimizer':opt,'episodes':0,'updates':0,'multipliers':{f:0. for f in FLOWS}}
            checkpoint(model,arm,seed,0)
            evaluate_model(state,'initial','development',range(2000,2008),arm,seed,0,model)
            print(json.dumps({'stage':'initial','arm':arm,'seed':seed,'starts':b.data['starts'],'minutes':b.elapsed()/60}),flush=True)
    for end_episode in (4,8,12,16):
        b.stage = f'training_to_{end_episode}'
        for arm in ARMS:
            for s,seed in enumerate(SEEDS):
                learner = learners[(arm,seed)]
                batch = []
                for episode in range(end_episode-3,end_episode+1):
                    row,traj,sig = execute(state,'training','train',1000+100*s+episode-1,arm,seed,episode,
                                           model=learner['model'],collect=True)
                    batch.append((row,traj,sig))
                update_model(state,learner,batch,arm,seed)
                checkpoint(learner['model'],arm,seed,end_episode)
        if end_episode==4:
            checks = [x for x in state.updates if x['real_update_check'] is not None]
            if len(checks)!=9: raise RuntimeError('not all nine true first updates verified')
            atomic_json(ART/'real_update_gate.json',{'passed':True,'models':checks,'starts':b.data['starts'],'training_updates':b.data['training_updates']})
            print(json.dumps({'stage':'real_update_gate','passed':True,'models':9,'starts':b.data['starts'],'minutes':b.elapsed()/60}),flush=True)
        if end_episode in (8,16):
            if end_episode==16:
                # These fixed training-set evaluations precede the final dev gate.
                # CP0/8 first hits are already known; otherwise use CP16 as registered.
                b.stage = 'fixed_training_probes'
                for arm in ARMS:
                    for s,seed in enumerate(SEEDS):
                        cp = next((k for k in (0,8) if qualified(aggregate(rows_for(state,'initial' if k==0 else 'development',arm,seed,k)),state.reference)),16)
                        model = load_model(arm,seed,cp)
                        evaluate_model(state,'train_probe','train',range(1000+100*s,1008+100*s),arm,seed,cp,model)
            b.stage = f'development_{end_episode}'
            for arm in ARMS:
                for seed in SEEDS:
                    model = learners[(arm,seed)]['model']
                    evaluate_model(state,'development','development',range(2000,2008),arm,seed,end_episode,model)
            print(json.dumps({'stage':b.stage,'starts':b.data['starts'],'minutes':b.elapsed()/60}),flush=True)
        state.save()
    gate = development_gate(state)
    print(json.dumps({'stage':'development_gate','passed':gate['confirmation_admissible'],'quality':gate['guided_quality_at16'],
                      'signal':gate['noninitialization_signal'],'starts':b.data['starts'],'minutes':b.elapsed()/60}),flush=True)
    if not gate['confirmation_admissible']:
        return 'development_gate_failed_confirmation_sealed'
    b.confirmation_unsealed = True
    b.stage = 'confirmation';b.save()
    for name in SPEC['controls']['names']:
        for env_id in range(3000,3012):
            execute(state,'reference_confirmation','confirmation',env_id,control=name)
    for arm in ARMS:
        for seed in SEEDS:
            cp = state.chosen[f'{arm}/{seed}']
            model = load_model(arm,seed,cp)
            evaluate_model(state,'confirmation','confirmation',range(3000,3012),arm,seed,cp,model)
    return 'completed'


def main():
    torch.set_num_threads(1)
    ART.mkdir(exist_ok=False)
    (ART/'weights').mkdir()
    prior = json.loads((BASE/'budget.json').read_text())
    if prior['starts']!=35 or abs(prior['compute_seconds']-363.0740228999639)>1e-6:
        raise RuntimeError('inherited cost differs from registered technical receipt')
    freeze = json.loads((BASE/'freeze.json').read_text(encoding='utf-8'))
    final = json.loads((BASE/'implementation_final.json').read_text(encoding='utf-8'))
    guard = {**freeze['hashes'],**final['source_hashes']}
    guard[str((BASE/'stop_record.json').relative_to(ROOT.parent)).replace('\\','/')] = hashlib.sha256((BASE/'stop_record.json').read_bytes()).hexdigest()
    for p,d in guard.items():
        if hashlib.sha256((ROOT.parent/p).read_bytes()).hexdigest()!=d: raise RuntimeError('frozen source changed: '+p)
    atomic_json(ART/'execution_freeze.json',{'date':'2026-10-18','authorization':'User explicitly authorized 3 seeds x 3 arms x16 episodes with unchanged limits',
        'pid':os.getpid(),'inherited_budget':prior,'guard':guard,
        'runner_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'learning':'four complete episodes per batch; four PPO epochs; episodic gamma=lambda=1; no advantage normalization; episode-mean actor/critic losses',
        'order':'reference dev, initial, batches4/8/12/16; dev8; fixed train probes before dev16 gate; confirmation only if passed',
        'caps':{'starts':1100,'compute_seconds':7200,'safety_reserve_seconds':2},'training_updates_limit':144})
    budget = Budget(prior);E.BUDGET = budget;state = State(budget)
    status,error = 'failed',None
    print(json.dumps({'pid':os.getpid(),'inherited_starts':prior['starts'],'inherited_minutes':prior['compute_seconds']/60}),flush=True)
    try:
        status = run(state)
    except BudgetStop as ex:
        status,error = 'budget_stopped',str(ex)
    except BaseException as ex:
        error = type(ex).__name__+': '+str(ex)
        traceback.print_exc()
    finally:
        state.save();budget.save()
        changed = [p for p,d in guard.items() if hashlib.sha256((ROOT.parent/p).read_bytes()).hexdigest()!=d]
        if changed: status,error = 'source_guard_failed',repr(changed)
        atomic_json(ART/'stop_record.json',{'date':'2026-10-18','status':status,'reason':error,'pid':os.getpid(),
                    'budget':budget.data,'stage':budget.stage,'confirmation_unsealed':budget.confirmation_unsealed,
                    'source_changes':changed,'real_update_verified':(ART/'real_update_gate.json').exists(),
                    'completed_pilot_executions':len(state.records),'episodes_per_model':{f'{a}/{s}':sum(r['purpose']=='training' and r['arm']==a and r['seed']==s for r in state.records) for a in ARMS for s in SEEDS}})
        try:
            from .analyze import summarize
            summarize(ART)
        except BaseException as ex:
            atomic_json(ART/'analysis_error.json',{'error':type(ex).__name__+': '+str(ex)})
        budget.save()
        receipt = json.loads((ART/'stop_record.json').read_text(encoding='utf-8'))
        receipt['budget'] = budget.data
        atomic_json(ART/'stop_record.json',receipt)
        print(json.dumps({'status':status,'reason':error,'starts':budget.data['starts'],'minutes':budget.elapsed()/60}),flush=True)


if __name__=='__main__':
    main()
