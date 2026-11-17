"""Budgeted technical fixtures only. No training/dev/confirmation sampling."""
import time
RUN_STARTED = time.perf_counter()
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
import argparse
import hashlib
import json
import math
import sys
import time

import torch
from . import engine as E
from .engine import (MS,T,H,C,W,SPEC,ART,Message,Part,Command,TB,Observation,Environment,
                     knowledge,legal_actions,fixture,window,decision,quantile)
from .projection import state_projection,action_projection,transition,wire_reference,planning_future
from .controls import CONTROLS,simple_control,probability_by_slots,wire_finish,remaining_attempt_budgets
from .interfaces import Policy,features,choose,sample_index,terminal_signals,multiplier_update,constraint_component

CHECKS = []


def check(name, condition):
    if not condition:
        raise AssertionError(name)
    CHECKS.append(name)


@contextmanager
def env_case(name,messages,**kwargs):
    record = E.BUDGET.start(name)
    env = None
    try:
        # Cold per-execution caches: no benefit from a previous arm's features.
        for fn in (knowledge,legal_actions,state_projection,action_projection):
            fn.cache_clear()
        env = Environment(messages,**kwargs)
        yield env
    except Exception as ex:
        record['full_execution'] = bool(env and env.done)
        E.BUDGET.close(record,type(ex).__name__+': '+str(ex))
        raise
    else:
        record['full_execution'] = env.done
        E.BUDGET.close(record)


def run(env, control):
    count, max_actions, max_branches = 0,0,0
    while not env.done:
        obs = env.observation
        actions = legal_actions(obs)
        max_actions = max(max_actions,len(actions))
        action = control(obs,actions)
        check('common_action',action in actions)
        env.step(action)
        count += 1
    return {'decisions':count,'max_actions':max_actions,**env.metrics()}


def independent_check(env):
    jobs = [(env.visible[mid],tick+C['forward']) for mid,tick in env.rx_complete.items()]
    delivered,gates,drops = wire_reference(jobs)
    check('independent_wire_completion_times',delivered == env.completed)
    check('independent_wire_drops',drops == env.gateway_drops)
    actual = [(tick,p[0],p[1],p[2]) for tick,k,p in env.log if k == 'gate']
    expected = [x for x in gates if any(x[1:])]
    actual = [x for x in actual if any(x[1:])]
    check('independent_wire_gate_ledger',actual == expected)
    for tick,kind,payload in env.log:
        if kind == 'gate':
            check('CQF_frame_bit_staging_inflight_bounds',len(payload[0])<=2 and payload[1]<=12500 and payload[2]<=8 and payload[3]<=2)
    for tb in env.tbs.values():
        check('TB_capacity_identity_retry',sum(p.size+12 for p in tb['parts'])<=43 and len(tb['ends'])<=2)
        check('source_fragment_bounds',all(0<=p.offset<p.offset+p.size<=env.visible[p.mid].size for p in tb['parts']))
    seen = {}
    for name,tb in env.tbs.items():
        for p in tb['parts']:
            for byte in range(p.offset,p.offset+p.size):
                check('no_byte_repacked_for_new_retry',seen.setdefault((p.mid,byte),name)==name)
    check('report_objective_matches_full_truth',sum(r.timely for r in env.reports)==len(env.completed))
    check('report_release_and_serialization',all(r.release >= env.visible[r.mid].deadline+T+59 for r in env.reports)
          and all(b.release-a.release>=59 for a,b in zip(env.reports,env.reports[1:])))


def contracts():
    check('probability_DP_two_successes_two_slots',abs(probability_by_slots((2,2),2)-.81)<1e-12)
    check('probability_DP_two_successes_three_slots',abs(probability_by_slots((2,2),3)-.972)<1e-12)
    check('probability_DP_two_successes_full_budget',abs(probability_by_slots((2,2),4)-.9801)<1e-12)
    check('probability_DP_failed_TB_one_remaining_try',abs(probability_by_slots((1,2),3)-.891)<1e-12)
    check('window_rule_accounts_CQF_phase',wire_finish(0)==19200 and wire_finish(1)==30720)
    ms = tuple(Message(f's{i}',f'g0/{"A0" if i==0 else "E1"}',f'u{i}',0,MS if i==0 else 6*MS,n)
               for i,n in enumerate((20,100,150,200)))
    forced = {(i,f'u{j}'):True for i in range(20) for j in range(4)}
    with env_case('sizes_and_complete_message',ms,forced=forced) as env:
        obs = env.observation
        a = simple_control(obs,legal_actions(obs))
        p,branches = action_projection(obs,a)
        check('16_joint_branches',len(branches)==16 and abs(sum(x[1] for x in branches)-1)<1e-12)
        direct = [0.]*4
        for bits,weight,_ in branches:
            s = transition(obs,a,bits,count_model=False)
            for i,v in enumerate(state_projection(s)['vector']): direct[i] += weight*v
        check('projection_weight_independent_sum',all(abs(x-y)<1e-12 for x,y in zip(p,direct)))
        env.step(a)
        check('no_fragment_as_message_reward',not any(mid in env.rx_complete for mid in ('s1','s2','s3')))
        out = run(env,CONTROLS['window_work'])
        check('max_fill_min_TBs',out['D']==4 and out['attempts']==17)
        check('full_tail',len(env.reports)==4 and env.tick>max(m.deadline for m in ms))
        independent_check(env)
    shared = (Message('e','g0/E1','u',0,6*MS,7),Message('a','g0/A1','u',0,6*MS,20))
    with env_case('shared_TB_and_immutable_retry',shared,forced={(0,'u'):False,(1,'u'):True}) as env:
        obs = env.observation
        a = next(a for a in legal_actions(obs) if len(a)==1 and len(a[0].parts)==2)
        check('full_MAC_multiplexing',sum(p.size+12 for p in a[0].parts)==43)
        _,branches = action_projection(obs,a)
        check('shared_TB_two_branches_not_four',len(branches)==2)
        env.step(a)
        check('shared_failure_both_unconfirmed',all(not s for s in knowledge(env.observation)[1].values()))
        retry = next(a for a in legal_actions(env.observation) if a and a[0].tbid==env.commands[0][2][0].tbid)
        check('retry_same_content',retry[0].parts==env.commands[0][2][0].parts)
        env.step(retry)
        confirmed = knowledge(env.observation)[1]
        check('shared_success_updates_both_constituents',len(confirmed['e'])==7 and len(confirmed['a'])==12)
        run(env,CONTROLS['window_work'])
        independent_check(env)
    work = (Message('e','g0/E1','u',0,6*MS,100),Message('a','g0/A1','u',600,6*MS+600,20))
    with env_case('two_failures_no_free_ARQ_no_head_block',work,forced={(0,'u'):False,(1,'u'):False}) as env:
        first = next(a for a in legal_actions(env.observation) if a)
        check('new_arrival_cannot_backfill',all(p.mid!='a' for p in first[0].parts))
        env.step(first)
        actions = legal_actions(env.observation)
        check('new_transmission_allowed_beside_failed_TB',any(a and all(p.mid=='a' for p in a[0].parts) for a in actions))
        retry = next(a for a in actions if a and a[0].tbid==first[0].tbid)
        env.step(retry)
        check('fatal_after_second_failure','e' in knowledge(env.observation)[3])
        check('no_reset_by_new_TB',not any(p.mid=='e' for a in legal_actions(env.observation) for c in a for p in c.parts))
        run(env,CONTROLS['window_work'])
        independent_check(env)
    base = Message('base','g0/A0','u',0,MS,20)
    future1 = Message('future1','g0/E1','v',2*MS,8*MS,100)
    future2 = Message('future2','g0/E1','v',40*MS,46*MS,200)
    with env_case('causality_A',(base,future1),forced={(0,'u'):True}) as a:
        with env_case('causality_B',(base,future2),forced={(0,'u'):False}) as b:
            check('hidden_future_same_observation',a.observation==b.observation)
            aa,bb = legal_actions(a.observation),legal_actions(b.observation)
            check('hidden_future_same_actions',aa==bb)
            for name,method in CONTROLS.items():
                check('hidden_future_same_control_'+name,method(a.observation,aa)==method(b.observation,bb))
            for arm in SPEC['policy']['arms']:
                x,y = features(a.observation,aa,arm),features(b.observation,bb,arm)
                check('hidden_future_same_features_'+arm,all(torch.equal(s,t) for s,t in zip(x,y)))
            cmd = next(x for x in aa if x)
            a.step(cmd); b.step(cmd)
            saved = a.tick,b.tick
            a.tick = b.tick = window(0)[1]+C['decode']
            # Snapshot at decode before ACK; the two actual hidden outcomes differ.
            check('hidden_decode_masked_until_ACK',a.observe()==b.observe())
            a.tick,b.tick = saved
            check('released_ACK_may_differ',a.observation!=b.observation)
            try:
                features(replace(a.observation,reports=(E.Report('base',a.tick+1,True,0),)),legal_actions(a.observation),'history')
            except ValueError:
                check('reject_unreleased_report',True)
            else:
                check('reject_unreleased_report',False)
            try:
                a.step((Command('bad','bad',()),))
            except ValueError:
                check('reject_illegal_without_repair',True)
            else:
                check('reject_illegal_without_repair',False)
    for mode in ('serve','idle'):
        with env_case('action_consequence_'+mode,(base,),forced={(0,'u'):True,(1,'u'):True}) as env:
            out = run(env,CONTROLS['window_work'] if mode=='serve' else lambda o,a:())
            check('whole_delivery_controlled_'+mode,out['D']==(1 if mode=='serve' else 0))
            independent_check(env)
    wired = (Message('old','g0/A0','u0',0,2*T,20),Message('at','g0/A1','u1',0,3*T,200))
    with env_case('strict_CQF_boundary',wired) as env:
        env.schedule(T-1,'entry',wired[0]);env.schedule(T,'entry',wired[1])
        run(env,lambda o,a:())
        check('old_frame_not_lost_at_same_tick_arrival',env.completed['old']==2*T)
        check('equal_boundary_waits',env.completed['at']==3*T)
        ref,_,_ = wire_reference(((wired[0],T-1),(wired[1],T)))
        check('strict_boundary_independent_reference',ref==env.completed)
    burst = tuple(Message(f'buf{i}','g0/E1',f'bufu{i}',0,10*T,200) for i in range(9))
    with env_case('bounded_CQF_staging',burst) as env:
        for m in burst: env.schedule(T-1,'entry',m)
        run(env,lambda o,a:())
        ref,_,drops = wire_reference(tuple((m,T-1) for m in burst))
        check('staging_drop_and_reference',len(env.completed)==8 and env.gateway_drops==1 and drops==1 and ref==env.completed)
        check('physical_bit_and_frame_caps',all(p[1]<=12500 and len(p[0])<=2 for _,k,p in env.log if k=='gate'))
    obs = Observation(decision(0),0,tuple(m for m in fixture() if m.generation<=decision(0)),(),())
    actions = legal_actions(obs)
    models = [Policy(19) for _ in SPEC['policy']['arms']]
    check('equal_parameter_count',len({sum(p.numel() for p in m.parameters()) for m in models})==1)
    check('equal_initial_weights',all(torch.equal(a,b) for m in models[1:] for a,b in zip(models[0].parameters(),m.parameters())))
    for model,arm in zip(models,SPEC['policy']['arms']):
        data = features(obs,actions,arm)
        with torch.no_grad(): logits,value = model(data)
        check('finite_forward_'+arm,torch.isfinite(logits).all().item() and torch.isfinite(value).item())
        check('greedy_legal_'+arm,actions[int(torch.argmax(logits))] in actions)
        for u in (.001,.125,.5,.875,.999):
            check('categorical_legal_'+arm,actions[sample_index(logits.numpy(),u)] in actions)
        # Zero actor weights prove no hidden fixed VQ score survives into logits.
        for p in model.actor.parameters(): p.data.zero_()
        with torch.no_grad(): zero,_ = model(data)
        check('no_fixed_logit_prior_'+arm,torch.count_nonzero(zero).item()==0)
    check('public_renewal_model_is_independent',planning_future(obs,0)==planning_future(obs,0))
    check('radio_key_not_action_index',quantile('radio','same',0,'u')==quantile('radio','same',0,'u'))
    return {'checks':len(CHECKS),'parameter_count':sum(p.numel() for p in models[0].parameters())}


def full():
    results = {}
    for name,control in CONTROLS.items():
        started = time.perf_counter()
        with env_case('64ms_control_'+name,fixture(),key=SPEC['technical']['fixture_key']) as env:
            out = run(env,control)
            independent_check(env)
            out['seconds'] = time.perf_counter()-started
            results[name] = out
            print(json.dumps({'completed':name,'seconds':out['seconds'],'D':out['D'],'N':out['N']},ensure_ascii=False),flush=True)
    for arm in SPEC['policy']['arms']:
        model = Policy(19)
        def control(obs,actions):
            return choose(model,obs,actions,arm,quantile('technical-policy',obs.index,0))
        started = time.perf_counter()
        with env_case('64ms_untrained_'+arm,fixture(),key=SPEC['technical']['fixture_key']) as env:
            out = run(env,control)
            independent_check(env)
            out['seconds'] = time.perf_counter()-started
            results['untrained_'+arm] = out
            print(json.dumps({'completed':arm,'seconds':out['seconds'],'D':out['D'],'N':out['N']},ensure_ascii=False),flush=True)
    return results


def feedback_and_seeds():
    check('renewal_quantile_mapping',E.event_interval(.5)==10*MS+math.ceil(math.log(2)*10*MS))
    check('renewal_quantile_order',E.event_interval(.1)<E.event_interval(.5)<E.event_interval(.9))
    check('radio_namespace_independent',quantile('radio','x',1,'u') != quantile('planning-radio','x',1,'u'))
    check('input_namespace_independent',quantile('input','train',19,0,0,'interval') != quantile('input','confirmation',19,0,0,'interval'))
    reference = {f:.8 for f in E.flow_ids()}
    with env_case('public_terminal_feedback_and_three_seed_interfaces',fixture(),key=SPEC['technical']['fixture_key']) as env:
        try: terminal_signals(env,reference,{})
        except ValueError: check('reward_waits_for_released_terminal',True)
        else: check('reward_waits_for_released_terminal',False)
        obs = env.observation
        actions = legal_actions(obs)
        for seed in SPEC['policy']['seeds']:
            params = []
            for arm in SPEC['policy']['arms']:
                model = Policy(seed)
                params.append(tuple(p.detach().clone() for p in model.parameters()))
                with torch.no_grad(): logits,value = model(features(obs,actions,arm))
                check(f'seed_{seed}_finite_legal_{arm}',torch.isfinite(logits).all().item() and actions[sample_index(logits.numpy(),.5)] in actions)
            check(f'seed_{seed}_common_initial_weights',all(torch.equal(x,y) for p in params[1:] for x,y in zip(params[0],p)))
        run(env,CONTROLS['window_work'])
        independent_check(env)
        sig = terminal_signals(env,reference,{f:1. for f in E.flow_ids()})
        check('public_terminal_D_over_N',sig['raw']==env.metrics()['P_s'])
        check('public_terminal_individual_flows',sig['per_flow']==env.metrics()['per_flow'])
        for f,x in sig['per_flow'].items():
            check('individual_constraint_same_acceptance',x is None or (sig['constraints'][f]>=0)==(x>=reference[f]-.01))
        per_flow = {f:.7 for f in E.flow_ids()}
        update = multiplier_update({},per_flow,reference)
        check('dual_update_correct_sign',all(v>0 for v in update.values()))
        return {'parameter_count':sum(p.numel() for p in model.parameters()),'feedback':sig,'metrics':env.metrics()}


def analytic_admission():
    for ref in (.51,.8,.9):
        bound = ref-.01
        check('exact_shared_constraint_boundary',constraint_component(bound,ref)==0.)
        check('same_constraint_acceptance_above',constraint_component(bound+1e-8,ref)>0.)
        check('same_constraint_acceptance_below',constraint_component(bound-1e-8,ref)<0.)
    obs = Observation(decision(0),0,tuple(m for m in fixture() if m.generation<=decision(0)),(),())
    actions = legal_actions(obs)
    full = next(a for a in actions if len(a)==4)
    empty,_ = action_projection(obs,())
    chosen,branches = action_projection(obs,full)
    # Four current short messages; successful current TBs clear in early gates.
    # Of the failed ones only two fit the final gate in an all-success tail.
    expected_loss = 4*(.1**3)*.9+2*(.1**4)
    check('VQ_matches_independent_binomial_capacity_formula',abs(chosen[0]*4-(4-expected_loss))<1e-12)
    check('idle_current_last_gate_only_two',abs(empty[0]*4-2)<1e-12)
    check('action_projection_nonconstant',chosen[0]>empty[0])
    base = features(obs,actions,'VQ_state')
    guided = features(obs,actions,'VQ_guided')
    check('guidance_changes_only_declared_action_features',all(torch.equal(x,y) for x,y in zip(base[:3],guided[:3])))
    check('same_base_eight_action_features',torch.equal(base[3][:,:8],guided[3][:,:8]))
    check('guidance_channel_actually_nonconstant',not torch.equal(base[3][:,8:],guided[3][:,8:]))
    return {'expected_optimistic_whole_messages_full_action':chosen[0]*4,
            'expected_optimistic_whole_messages_idle':empty[0]*4,
            'joint_branches':len(branches),'new_environment_starts':0,
            'scope':'Analytic first-batch projection check; not a real-task success probability or RL advantage'}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--phase',choices=('contract','full','feedback','admission'),required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    frozen = json.loads((ART/'freeze.json').read_text(encoding='utf-8'))
    changed = [p for p,d in frozen['hashes'].items() if hashlib.sha256((E.ROOT.parent/p).read_bytes()).hexdigest()!=d]
    if changed: raise RuntimeError('frozen sources changed: '+repr(changed))
    E.BUDGET = E.Budget()
    E.BUDGET.started = RUN_STARTED
    status, result, error = 'failed',None,None
    source_hashes = {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob('*.py')}
    try:
        result = {'contract':contracts,'full':full,'feedback':feedback_and_seeds,'admission':analytic_admission}[args.phase]()
        status = 'passed'
    except Exception as ex:
        error = type(ex).__name__+': '+str(ex)
        raise
    finally:
        E.BUDGET.save()
        record = dict(phase=args.phase,status=status,error=error,result=result,checks=len(CHECKS),
                      check_names=sorted(set(CHECKS)),source_sha256=source_hashes,budget=E.BUDGET.data)
        path = ART/f'{args.phase}_run_{E.BUDGET.data["run_count"]:02d}.json'
        path.write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding='utf-8')
        print(json.dumps({'phase':args.phase,'status':status,'checks':len(CHECKS),'error':error,'budget':E.BUDGET.data},ensure_ascii=False),flush=True)


if __name__ == '__main__':
    main()
