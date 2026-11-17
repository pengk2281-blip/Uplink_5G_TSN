"""Controlled C plus B/BV/R/RV, one shot; includes imports in hard wall time."""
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
from ..thesis_bc0_eval_only_v1 import run as Q
from ..thesis_message_service_v1_io_v1.runtime import rng_state, restore_rng, _tree_equal
from ..thesis_message_service_v1_io_v1.storage import Journal, ProgressView, atomic_json, atomic_bytes

ROOT=Path(__file__).resolve().parents[3]
OLD=ROOT/'r20_6g_tsn/artifacts/thesis_bc_rl_vq_stage1_v1'
PRIOR=ROOT/'r20_6g_tsn/artifacts/thesis_bc0_eval_only_v1'
ART=ROOT/'r20_6g_tsn/artifacts/thesis_bc_rl_vq_controlled_v1'
METHODS=('C','B','BV','R','RV');SEEDS=(19,43,67);ARMS=METHODS[1:]


def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
class Stop(RuntimeError):pass


class Budget:
    def __init__(self):
        self.initial=read(PRIOR/'stop_record.json')['budget'];self.data=copy.deepcopy(self.initial)
        self.data['run_count']+=1;self.current=None;self.stage='freeze';self.last=BEGIN
        self.journal=Journal(ART/'ledger');self.progress=ProgressView(ART)
        if self.journal.latest is not None:raise RuntimeError('existing ledger; no reset or automatic retry')
        self.cost={'teacher_queries':0,'teacher_recomputed':0,'teacher_seconds':0.,'vq_snapshots':0,
            'vq_seconds':0.,'C_updates':0,'supervised_updates':0,'rl_updates':0,
            'persistence_seconds':0.,'checkpoint_restore_constructions':0,'phase_costs':{}}
        self.save('open')
    def elapsed(self):return self.initial['compute_seconds']+time.perf_counter()-BEGIN
    def save(self,kind='snapshot'):
        self.data['compute_seconds']=self.elapsed()
        if self.data['completed']+self.data['failed']+int(self.current is not None)!=self.data['starts']:
            raise RuntimeError('ledger invariant')
        item={'budget':copy.deepcopy(self.data),'cost':copy.deepcopy(self.cost),'active_execution':self.current,
              'stage':self.stage,'pid':os.getpid(),'confirmation_unsealed':False}
        self.journal.append(kind,item);self.progress.write(item);self.last=time.perf_counter()
    def check(self):
        if time.perf_counter()-BEGIN>=1795 or self.elapsed()>=7195:raise Stop('hard wall cap; 5s commit reserve')
        if time.perf_counter()-self.last>=15:self.save()
    def node(self,kind,n=1):
        self.check();self.data['projection_branches' if kind=='projection' else 'model_transitions']+=n
    def start(self,name):
        self.check()
        if self.current is not None:raise RuntimeError('unclosed environment')
        if self.data['starts']-self.initial['starts']>=336 or self.data['starts']>=1100:raise Stop('336 new/1100 total starts')
        self.data['starts']+=1;self.current={'name':name,'start':self.data['starts']};self.save('start')
    def finish(self,error=None):
        if self.current is None:return
        self.data['failed' if error else 'completed']+=1;self.current=None;self.save('failed' if error else 'completed')


def freeze(b):
    inherited=read(PRIOR/'freeze.json');guard=copy.deepcopy(inherited['guard'])
    for p in PRIOR.rglob('*'):
        if p.is_file() and '__pycache__' not in p.parts:guard[p.relative_to(ROOT).as_posix()]=sha(p)
    for p in (Path(__file__),Path(__file__).with_name('__init__.py'),
              ROOT/'r20_6g_tsn/docs/THESIS_BC_RL_VQ_CONTROLLED_V1_PROTOCOL_20261018.md'):
        guard[p.relative_to(ROOT).as_posix()]=sha(p)
    changed=[p for p,h in inherited['guard'].items() if sha(ROOT/p)!=h]
    if changed:raise RuntimeError('inherited frozen source differs: '+repr(changed))
    if b.initial['starts']!=514 or abs(b.initial['compute_seconds']-3800.810002799961)>1e-8:
        raise RuntimeError('exact inherited budget mismatch')
    if P.REF!=inherited['reference']['per_flow'] or P.REF_P!=inherited['reference']['P_s']:
        raise RuntimeError('reference mismatch')
    doc={'date':'2026-10-18','pid':os.getpid(),'guard':guard,'prior_budget':b.initial,
        'methods':METHODS,'seeds':SEEDS,'C_additional_updates':256,'four_arm_episodes':8,
        'caps':{'new_starts':336,'new_updates':864,'new_seconds':1800,'total_starts':1100,'total_seconds':7200},
        'training_ids':{str(s):list(range(4100+100*i,4108+100*i)) for i,s in enumerate(SEEDS)},
        'development_keys':[(m,s,e,q) for m in METHODS for s in SEEDS for e in range(2000,2008) for q in (0,1)],
        'reference':inherited['reference'],'comparison_signal':{'mean_pp_min':.5,'all_seeds_nonnegative':True,'leave_one_environment_mean_positive':True},
        'confirmation_unsealed':False,'C_success_required_for_four_arms':False,'old_gates_unchanged':True}
    atomic_json(ART/'freeze.json',doc);return doc


def load_branch(seed,item,b):
    l=P.new_learner(seed,b)
    l['model'].load_state_dict(copy.deepcopy(item['model']));l['optimizer'].load_state_dict(copy.deepcopy(item['optimizer']))
    for k in ('warm_steps','continue_steps','episodes','multipliers','common_sha256','rng'):l[k]=copy.deepcopy(item[k])
    l['minibatch_rng'].bit_generator.state=copy.deepcopy(item['minibatch_rng'])
    if not _tree_equal(P.pack_learner(l),item):raise RuntimeError('full branch differs from sealed BC0')
    P.validate(l);return l


def optimizer_step(l,loss,b,kind,verify=False):
    b.check();model,opt=l['model'],l['optimizer'];pars=list(model.parameters())
    if not torch.isfinite(loss):raise RuntimeError('nonfinite loss')
    opt.zero_grad(set_to_none=True);loss.backward()
    if any(p.grad is None or not torch.isfinite(p.grad).all() for p in pars):raise RuntimeError('missing/nonfinite gradient')
    actor_grad=float(torch.sqrt(sum(p.grad.square().sum() for p in model.actor.parameters())))
    critic_grad=float(torch.sqrt(sum(p.grad.square().sum() for p in model.critic.parameters())))
    norm=float(torch.nn.utils.clip_grad_norm_(pars,.5));expected=[]
    if verify:
        for group in opt.param_groups:
            beta1,beta2=group['betas']
            for p in group['params']:
                z=opt.state[p];t=int(z['step'])+1;g=p.grad
                m=beta1*z['exp_avg']+(1-beta1)*g
                v=beta2*z['exp_avg_sq']+(1-beta2)*g.square()
                expected.append(p.detach().clone()-group['lr']*(m/(1-beta1**t))/((v/(1-beta2**t)).sqrt()+group['eps']))
    before=P.tensor_sha(model)
    if b.data['training_updates']-b.initial['training_updates']>=864:raise Stop('864 new actual update cap')
    opt.step();b.data['training_updates']+=1;b.cost[kind+'_updates']+=1
    l['warm_steps' if kind=='C' else 'continue_steps']+=1;l['rng']=rng_state();P.validate(l)
    diagnostic={'loss':float(loss.detach()),'actor_gradient_norm':actor_grad,'critic_gradient_norm':critic_grad,
                'gradient_norm_before_clip':norm,'parameter_changed':before!=P.tensor_sha(model)}
    if verify:
        error=max(float((p.detach()-z).abs().max()) for p,z in zip(pars,expected))
        diagnostic['loaded_Adam_formula_max_error']=error
        diagnostic['Adam_step_after_first_new_update']=l['warm_steps']+l['continue_steps']
        if error>1e-12 or min(actor_grad,critic_grad)<=0 or not diagnostic['parameter_changed']:
            raise RuntimeError('real continuation Adam check failed')
    return diagnostic


def probe(model,demos,b,baseline=None):
    probabilities=[];agreement=0;teacher_ce=[];teacher_probs=[];critic=[];kl=[]
    with torch.no_grad():
        for ep in demos:
            for step in ep['trajectory']:
                b.check();logits,value=model(step['features']);critic.append(float((value-step['target'])**2))
                if len(step['actions'])<=1:continue
                lp=torch.log_softmax(logits,0);p=lp.exp();label=step['label']
                teacher_ce.append(float(-lp[label]));teacher_probs.append(float(p[label]));agreement+=int(int(logits.argmax())==label)
                if baseline is not None:kl.append(float((p*(lp-baseline[len(probabilities)])).sum()))
                probabilities.append(lp.detach().clone())
    result={'multi_states':len(probabilities),'teacher_agreement':agreement/len(probabilities),
        'teacher_probability_mean':float(np.mean(teacher_probs)),
        'teacher_CE_mean':float(np.mean(teacher_ce)),'critic_MSE_mean':float(np.mean(critic)),
        'mean_KL_current_to_BC0':float(np.mean(kl)) if kl else 0.,'model_sha256':P.tensor_sha(model)}
    return result,probabilities


def optimize_C(l,demos,seed,b,learners,dataset,records,baselines,probes):
    b.stage=f'C/{seed}';begin=time.perf_counter();restore_rng(l['rng'])
    for k in range(256):
        b.check();sample=[]
        for _ in range(64):
            ep=demos[int(l['minibatch_rng'].integers(len(demos)))];sample.append(ep['trajectory'][int(l['minibatch_rng'].integers(len(ep['trajectory'])))])
        ce=[];values=[]
        for step in sample:
            logits,value=l['model'](step['features']);ce.append(-torch.log_softmax(logits,0)[step['label']]);values.append((value-step['target'])**2)
        actor=torch.stack(ce).mean();critic=torch.stack(values).mean()
        info=optimizer_step(l,actor+.5*critic,b,'C',verify=k==0)
        P.append('updates.jsonl',{'method':'C','seed':seed,'new_step':k+1,'Adam_step':l['warm_steps'],
                 'actor_loss':float(actor.detach()),'critic_loss':float(critic.detach()),**info})
        if k in (63,127,191,255):P.checkpoint(b,learners,dataset,[],records,f'C_{seed}_{k+1}')
    probes[f'C/{seed}'],_=probe(l['model'],demos,b,baselines[seed]);atomic_json(ART/'probes.json',probes)
    b.cost['phase_costs'][f'C/{seed}']={'seconds':time.perf_counter()-begin,'new_updates':256,'new_environments':0}
    b.save();print(json.dumps({'C_finished':seed,'probe':probes[f'C/{seed}'],'seconds':time.perf_counter()-BEGIN}),flush=True)


def label_batch(batch,arm,b,seed,batch_index):
    before=time.perf_counter();P.add_labels(batch,arm,b)
    total=informative=pairs=teacher_top=teacher_cases=0
    for ep in batch:
        for step in ep['trajectory']:
            total+=1
            if 'q' in step:
                q=step['q'];n=int((q[:,None]-q[None,:]>1e-10).sum());pairs+=n;informative+=int(n>0)
                if step['label'] is not None:
                    teacher_cases+=1;teacher_top+=int(float(q.max()-q[step['label']])<=1e-10)
    row={'arm':arm,'seed':seed,'batch':batch_index,'snapshots':total,'informative_VQ_snapshots':informative,
         'VQ_ranked_pairs':pairs,'teacher_in_VQ_top':teacher_top,'teacher_labelled_VQ_snapshots':teacher_cases,
         'label_seconds':time.perf_counter()-before}
    P.append('label_diagnostics.jsonl',row);return row


def update_batch(l,batch,arm,seed,b,batch_index):
    targets=[];advantages=[];dual_before=copy.deepcopy(l['multipliers']);begin=time.perf_counter();restore_rng(l['rng'])
    for ep in batch:
        sig=ep['signals'];z=sig['raw']+sum(dual_before[f]*sig['constraints'][f] for f in P.REF)
        targets.append(z);advantages.append(torch.tensor([z-step['old_value'] for step in ep['trajectory']],dtype=torch.float64))
    for epoch in range(4):
        actors=[];critics=[];ranks=[];ratios_all=[]
        for j,ep in enumerate(batch):
            pairs=[l['model'](step['features']) for step in ep['trajectory']]
            new=torch.stack([torch.log_softmax(logits,0)[step['selected']] for (logits,v),step in zip(pairs,ep['trajectory'])])
            old=torch.tensor([step['old_logp'] for step in ep['trajectory']],dtype=torch.float64)
            ratios=torch.exp(new-old);ratios_all.append(ratios.detach())
            if epoch==0 and float((ratios-1).abs().max())>1e-12:raise RuntimeError('batch collection weights not fixed')
            if arm in ('B','BV'):
                actor=torch.stack([-torch.log_softmax(logits,0)[step['label']] for (logits,v),step in zip(pairs,ep['trajectory'])]).mean()
                target=ep['signals']['raw']
            else:
                actor=-torch.minimum(ratios*advantages[j],ratios.clamp(.8,1.2)*advantages[j]).mean();target=targets[j]
            value=torch.stack([v for logits,v in pairs]);actors.append(actor);critics.append(((value-target)**2).mean())
            ranks.append(torch.stack([P.ranking(logits,step['q']) for (logits,v),step in zip(pairs,ep['trajectory'])]).mean()
                         if arm in ('BV','RV') else actor*0)
        actor=torch.stack(actors).mean();critic=torch.stack(critics).mean();rank=torch.stack(ranks).mean()
        loss=actor+.5*critic+(.1*rank if arm in ('BV','RV') else 0)
        info=optimizer_step(l,loss,b,'supervised' if arm in ('B','BV') else 'rl',verify=l['continue_steps']==0)
        P.append('updates.jsonl',{'method':arm,'seed':seed,'batch':batch_index,'epoch':epoch+1,
            'new_step':l['continue_steps'],'Adam_step':l['warm_steps']+l['continue_steps'],
            'actor_loss':float(actor.detach()),'critic_loss':float(critic.detach()),'VQ_rank_loss':float(rank.detach()),
            'ratio_clip_fraction':float((torch.cat(ratios_all)-1).abs().gt(.2).double().mean()),**info})
    if arm in ('R','RV'):
        means={f:float(np.mean([ep['signals']['per_flow'][f] for ep in batch if ep['signals']['per_flow'][f] is not None]))
               if any(ep['signals']['per_flow'][f] is not None for ep in batch) else None for f in P.REF}
        l['multipliers']=P.F.multiplier_update(dual_before,means,P.REF)
    l['episodes']+=4
    P.append('batch_diagnostics.jsonl',{'method':arm,'seed':seed,'batch':batch_index,'episodes':l['episodes'],
        'raw_mean':float(np.mean([ep['signals']['raw'] for ep in batch])),
        'advantages_mean':float(torch.cat(advantages).mean()),'advantages_std':float(torch.cat(advantages).std(unbiased=False)),
        'multipliers_before':dual_before,'multipliers_after':l['multipliers'],'seconds':time.perf_counter()-begin})


def aggregate(rows):return Q.aggregate(rows)
def quality(a):return Q.quality(a)


def analyze(records,probes,b):
    dev=[r for r in records if r['purpose']=='final_dev']
    keys={(r['method'],r['seed'],r['environment'],r['stream']) for r in dev}
    expected={(m,s,e,q) for m in METHODS for s in SEEDS for e in range(2000,2008) for q in (0,1)}
    if len(dev)!=240 or keys!=expected or sum(r['purpose']=='continue' for r in records)!=96:
        raise RuntimeError('completed task grid differs')
    initial=[json.loads(x) for x in (PRIOR/'results.jsonl').read_text(encoding='utf-8').splitlines()]
    if len(initial)!=48:raise RuntimeError('BC0 baseline incomplete')
    all_rows=dev+initial;methods={}
    for method in ('BC0',)+METHODS:
        rows=[r for r in all_rows if r['method']==method];seeds=[]
        for seed in SEEDS:
            sr=[r for r in rows if r['seed']==seed];a=aggregate(sr)
            loo=[{'omitted_environment':e,**aggregate([r for r in sr if r['environment']!=e]),
                  **quality(aggregate([r for r in sr if r['environment']!=e]))} for e in range(2000,2008)]
            seeds.append({'seed':seed,**a,**quality(a),'difference_rule_pp':100*(a['P_s']-P.REF_P),'leave_one_environment_out':loo})
        a=aggregate(rows);methods[method]={'seeds':seeds,'pooled':{**a,**quality(a),'difference_rule_pp':100*(a['P_s']-P.REF_P)},
            'qualified_seeds':sum(r['qualified'] for r in seeds)}
    index={(r['method'],r['seed'],r['environment'],r['stream']):r for r in all_rows};comparisons={}
    for left,right in (('C','BC0'),('B','BC0'),('R','B'),('BV','B'),('RV','BV'),('RV','R'),('RV','C'),('RV','BC0')):
        means=[];per_seed=[];pooled_loo=[]
        for seed in SEEDS:
            diffs={e:float(np.mean([index[left,seed,e,q]['P_s']-index[right,seed,e,q]['P_s'] for q in (0,1)])) for e in range(2000,2008)}
            mean=float(np.mean(list(diffs.values())));means.append(mean)
            per_seed.append({'seed':seed,'mean_pp':100*mean,'per_environment_pp':{str(e):100*v for e,v in diffs.items()},
                'leave_one_environment_out_pp':{str(e):100*float(np.mean([v for j,v in diffs.items() if j!=e])) for e in diffs}})
        for omitted in range(2000,2008):
            values=[index[left,s,e,q]['P_s']-index[right,s,e,q]['P_s'] for s in SEEDS for e in range(2000,2008) if e!=omitted for q in (0,1)]
            pooled_loo.append({'omitted_environment':omitted,'difference_pp':100*float(np.mean(values))})
        mean_pp=100*float(np.mean(means));loo_min=min(x['difference_pp'] for x in pooled_loo)
        comparisons[f'{left}-{right}']={'mean_pp':mean_pp,'seeds':per_seed,'leave_one_environment_out':pooled_loo,
            'all_seeds_nonnegative':min(means)>=0,'delete_one_mean_positive':loo_min>0,
            'development_increment_signal':mean_pp>=.5 and min(means)>=0 and loo_min>0,
            'left_all_seeds_qualified':methods[left]['qualified_seeds']==3}
    interaction=comparisons['RV-R']['mean_pp']-comparisons['BV-B']['mean_pp']
    result={'methods':methods,'comparisons':comparisons,'VQ_interaction_pp':interaction,'fixed_snapshot_probes':probes,
        'development_only':True,'confirmation_unsealed':False,'formal_contribution_certified':False,
        'generalization_gap':'unknown_no_fixed_weight_training_task_probe',
        'C_more_updates_than_four_arms':True,'formal_speedup':'unknown_no_new_same_batch_rule_timing',
        'budget_before_analysis_close':b.data,'cost':b.cost}
    atomic_json(ART/'analysis.json',result);return result


def run():
    ART.mkdir(exist_ok=False)
    b=Budget();P.ART=ART;P.E.BUDGET=b;torch.set_num_threads(1)
    records=[];learners={};dataset=None;pending=[];frozen=None;probes={};baselines={};status='not_started';error=None;analysis=None;manifest=None
    try:
        frozen=freeze(b)
        source_manifest=read(OLD/'stop_record.json')['complete_checkpoint']
        source=torch.load(OLD/source_manifest['path'],map_location='cpu',weights_only=True)
        ds=source['dataset'];data_bytes=(OLD/ds['path']).read_bytes()
        if hashlib.sha256(data_bytes).hexdigest()!=ds['sha256']:raise RuntimeError('shared data changed')
        atomic_bytes(ART/'common_teacher_data.pt',data_bytes);dataset={'path':'common_teacher_data.pt','sha256':ds['sha256']}
        demos=torch.load(ART/dataset['path'],map_location='cpu',weights_only=True)
        if [ep['row']['environment'] for ep in demos]!=list(range(4000,4008)):raise RuntimeError('wrong fixed demo dataset')
        fits={r['seed']:r for r in read(OLD/'fit_gate.json')['seeds']}
        for seed in SEEDS:
            item=source['learners'][f'BC0/{seed}']
            if (item['warm_steps'],item['continue_steps'],item['episodes'])!=(256,0,0) or any(item['multipliers'].values()):
                raise RuntimeError('wrong sealed cursor/initial duals')
            if item['common_sha256']!=fits[seed]['model_sha256']:raise RuntimeError('wrong common model hash')
            for method in METHODS:learners[f'{method}/{seed}']=load_branch(seed,item,b)
            tensors=[]
            for method in METHODS:
                l=learners[f'{method}/{seed}']
                tensors.extend(p.data_ptr() for p in l['model'].parameters())
                tensors.extend(v.data_ptr() for z in l['optimizer'].state.values() for k,v in z.items() if k in ('exp_avg','exp_avg_sq'))
            if len(set(tensors))!=len(tensors):raise RuntimeError('mutable parameter/Adam storage shared across branches')
            probes[f'BC0/{seed}'],baselines[seed]=probe(learners[f'C/{seed}']['model'],demos,b)
        atomic_json(ART/'fork_gate.json',{'same_full_state_as_sealed_BC0':True,'independent_tensor_storage':True,
            'all_Adam_steps':256,'branches':list(learners),'C_quality_not_a_gate':True})
        P.checkpoint(b,learners,dataset,pending,records,'forked')
        print(json.dumps({'pid':os.getpid(),'planned_starts':336,'planned_updates':864,'inherited_starts':b.initial['starts'],
            'inherited_seconds':b.initial['compute_seconds'],'fork_passed':True}),flush=True)
        for seed in SEEDS:optimize_C(learners[f'C/{seed}'],demos,seed,b,learners,dataset,records,baselines,probes)
        for i,seed in enumerate(SEEDS):
            for batch_index in (1,2):
                for arm in ARMS:
                    b.stage=f'continue/{seed}/{arm}/batch{batch_index}';l=learners[f'{arm}/{seed}'];pending=[];start=time.perf_counter()
                    for j in range(4):
                        env_id=4100+100*i+4*(batch_index-1)+j
                        pending.append(P.execute(b,records,'continue','train',env_id,arm,seed,l['model'],collect=True))
                        P.checkpoint(b,learners,dataset,pending,records,f'pending_{arm}_{seed}_{batch_index}_{j}')
                    label_batch(pending,arm,b,seed,batch_index);update_batch(l,pending,arm,seed,b,batch_index);pending=[]
                    P.checkpoint(b,learners,dataset,pending,records,f'CP{l["episodes"]}_{arm}_{seed}')
                    b.cost['phase_costs'][f'{arm}/{seed}/batch{batch_index}']={'seconds':time.perf_counter()-start,'new_updates':4,'new_environments':4}
                    print(json.dumps({'batch_finished':b.stage,'new_starts':b.data['starts']-b.initial['starts'],
                        'new_updates':b.data['training_updates']-b.initial['training_updates'],'seconds':time.perf_counter()-BEGIN}),flush=True)
            for arm in ARMS:
                probes[f'{arm}/{seed}'],_=probe(learners[f'{arm}/{seed}']['model'],demos,b,baselines[seed])
            atomic_json(ART/'probes.json',probes)
        if b.data['training_updates']-b.initial['training_updates']!=864:raise RuntimeError('actual update total differs')
        b.stage='final_development'
        for method in METHODS:
            for seed in SEEDS:
                for env_id in range(2000,2008):
                    for stream in (0,1):P.execute(b,records,'final_dev','development',env_id,method,seed,learners[f'{method}/{seed}']['model'],stream)
                print(json.dumps({'evaluated':f'{method}/{seed}','completed_dev':sum(r['purpose']=='final_dev' for r in records),
                                  'seconds':time.perf_counter()-BEGIN}),flush=True)
        b.check();analysis=analyze(records,probes,b);status='completed_controlled_comparison_confirmation_sealed'
    except BaseException as ex:
        status='stopped_budget' if isinstance(ex,Stop) else 'stopped_error';error=repr(ex)
        atomic_json(ART/'error.json',{'error':error,'traceback':traceback.format_exc()})
    finally:
        if b.current is not None:b.finish(error or 'stopped during environment')
        b.stage='stopped'
        try:manifest=P.checkpoint(b,learners,dataset,pending,records,'final',restore_check=True)
        except BaseException as ex:status='stopped_checkpoint_failure';error=(error or '')+'; '+repr(ex)
        changes=[] if frozen is None else [p for p,h in frozen['guard'].items() if sha(ROOT/p)!=h]
        if changes:status='stopped_source_change';error='frozen scientific source changed'
        b.save('stop');budget=copy.deepcopy(b.data)
        dev_count=sum(r['purpose']=='final_dev' for r in records);train_count=sum(r['purpose']=='continue' for r in records)
        stop={'status':status,'error':error,'budget':budget,'cost':b.cost,'complete_checkpoint':manifest,
            'new_starts':budget['starts']-b.initial['starts'],'new_completed':budget['completed']-b.initial['completed'],
            'new_failed':budget['failed']-b.initial['failed'],'new_compute_seconds':budget['compute_seconds']-b.initial['compute_seconds'],
            'new_actual_updates':budget['training_updates']-b.initial['training_updates'],
            'completed_training_tasks':train_count,'completed_development_tasks':dev_count,
            'remaining_training_tasks':96-train_count,'remaining_development_tasks':240-dev_count,
            'confirmation_unsealed':False,'old_gates_and_stops_unchanged':True,'source_changes':changes,'pid':os.getpid(),
            'bounds_met':budget['starts']-b.initial['starts']<=336 and budget['starts']<=1100 and
                         budget['training_updates']-b.initial['training_updates']<=864 and
                         budget['compute_seconds']-b.initial['compute_seconds']<=1800 and budget['compute_seconds']<=7200}
        atomic_json(ART/'stop_record.json',stop)
        print(json.dumps({'stop':stop,'pooled_results':None if analysis is None else {m:{'P_s':a['pooled']['P_s'],
              'qualified_seeds':a['qualified_seeds']} for m,a in analysis['methods'].items()}},ensure_ascii=False),flush=True)


if __name__=='__main__':run()
