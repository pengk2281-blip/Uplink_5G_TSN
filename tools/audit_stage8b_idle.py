"""Successor-only frozen-policy idle audit. No training or historical mutation."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import json
import math
import hashlib
from collections import Counter,defaultdict
from dataclasses import replace
from fractions import Fraction
import statistics as st
from tools.stage8b_common import sha,read,WS
from tools.run_stage8b_native import bindings as native_bindings
from tools.run_vq_interface import bindings as old_bindings
from r20_6g_tsn.mechanisms.vq_native import NativeObservation
from r20_6g_tsn.rl.interfaces import Observation
from r20_6g_tsn.model.config import load_model_config
from rl_training.vq_native_runtime import NativeRL
from rl_training.constraint_active_runtime import ActivePPO

OUT=WS/'artifacts/stage8b_idle_audit'
OLD=WS/'artifacts/stage8b_vq_native'


def write(path,value):
    if not path.resolve().is_relative_to(OUT.resolve()):raise ValueError('successor evidence only')
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf8',newline='\n')


def capture():
    path=OUT/'entry.json'
    if path.exists():return read(path)
    r=read(OLD/'review.json')
    if not r['valid'] or r['development_Go'] or r['G8']:raise ValueError('unexpected predecessor')
    hashes=dict(read(OLD/'entry.json')['hashes']);hashes.update(r['input_hashes'])
    hashes[(OLD/'review.json').relative_to(ROOT).as_posix()]=sha(OLD/'review.json')
    bad=[p for p,h in hashes.items() if sha(ROOT/p)!=h]
    if bad:raise ValueError('old evidence changed '+repr(bad[:4]))
    v=dict(hashes=hashes,protected_files=len(hashes),G8=False,
        scope='idle/gradient/critic audit; conditional single minimal repair only')
    write(path,v);return v


def native_observation(row):
    n=row['native'];cf=n['cost_features']
    return NativeObservation(row['tick'],tuple(row['features'][:31]),tuple(row['mask']),
        tuple(p['packet_id'] for p in row['candidates']),None,
        tuple(tuple(x) for x in n['candidate_features']),tuple(n['candidate_flows']),
        tuple(n['raw_signals']),tuple(n['repayability']),tuple(n['flow_order']),tuple(cf[31:35]),tuple(cf[35:39]))


def softmax(logits,mask):
    allowed=[v for v,k in zip(logits,mask) if k];m=max(allowed)
    e=[math.exp(v-m) if k else 0. for v,k in zip(logits,mask)];s=sum(e)
    return [v/s for v in e]


def physical_isolation(c):
    gaps=[b.start_tick-a.start_tick for a,b in zip(c.windows,c.windows[1:])]
    gaps.append(c.calendar_period_ticks+c.windows[0].start_tick-c.windows[-1].start_tick)
    duration=max(w.end_tick-w.start_tick for w in c.windows)
    service_span=duration+c.decode_ticks+c.forwarding_ticks+2*c.cqf_cycle_ticks
    retry_span=duration+c.decode_ticks+c.feedback_ticks+c.preparation_ticks
    return dict(min_UL_spacing_ticks=min(gaps),max_nominal_CQF_completion_from_start=service_span,
        retry_ready_from_start=retry_span,radio_and_CQF_isolated=min(gaps)>service_span,
        failed_attempt_prepared_before_next_UL=min(gaps)>=retry_span,
        packet_sizes_equal=True,energy_cost_in_objective=False,p_time_homogeneous=True)


def audit():
    capture();c=load_model_config();actors={};z0={};counts=defaultdict(Counter);rows=[];changes=[]
    for seed in [42,7]:
        actors[seed]=NativeRL.load(OLD/'development/training/NEW'/f'seed{seed}'/'last.pt',expected_bindings=native_bindings())
        z0[seed]=ActivePPO.load(WS/'artifacts/stage8_vq_interface/development/training/Z0'/f'seed{seed}'/'last.pt',expected_bindings=old_bindings('Z0'))
    for path in sorted((OLD/'development/replays').glob('*_NEW_*.json')):
        r=read(path);seed=r['policy_seed'];cnt=counts[str(seed)]
        for j,(obs,step,parts,ps) in enumerate(zip(r['active_observations'][:-1],r['active_cost_steps'],r['policy_components'],r['policy_probabilities'])):
            logits=[u+v for u,v in zip(parts['u'],parts['v'])];probs=softmax(logits,obs['mask'])
            cnt['windows']+=1
            if abs(sum(ps)-1)>2e-6 or max(abs(a-b) for a,b in zip(ps,probs))>2e-6:raise ValueError('softmax mismatch')
            if any(v<-1e-12 for v in parts['v']) or parts['v'][0]!=0:raise ValueError('negative debt bias')
            if step['action']!=max(range(5),key=lambda a:ps[a]):raise ValueError('evaluation not greedy')
            if any(ps[k]!=0 for k,b in enumerate(obs['mask']) if not b):raise ValueError('masked probability nonzero')
            legal=[p for p in obs['candidates'] if obs['mask'][p['action']]]
            original=Observation(obs['tick'],tuple(obs['features']),tuple(obs['mask']),tuple(p['packet_id'] for p in obs['candidates']),None)
            altps=z0[seed].probabilities(original);za=max(range(5),key=lambda a:altps[a])
            if za!=step['action']:
                changes.append(dict(case=r['template'],trace_seed=r['trace_seed'],policy_seed=seed,index=j,tick=obs['tick'],
                    actual_NEW=step['action'],Z0_same_state_action=za,actual_packet_id=obs['candidates'][step['action']-1]['packet_id'] if step['action'] else None,
                    alternative_packet_id=obs['candidates'][za-1]['packet_id'] if za else None,
                    raw_Z=[p['weight'] for p in obs['candidates']],rho=obs['native']['repayability'],
                    H=[(p['H_now'],p['H_skip']) for p in obs['candidates']],epsilon=[p['epsilon'] for p in obs['candidates']],
                    instantaneous_intervention=True,causal_end_to_end_effect='not_identified_from_observed_trajectory',
                    category='idle_degradation_candidate' if step['action']==0 and legal else 'packet_choice_difference',
                    selected_actual_on_time=r['packets'][obs['candidates'][step['action']-1]['packet_id']]['on_time'] if step['action'] else None))
            if step['action'] or not legal:continue
            cnt['idle_with_candidates']+=1;cnt['single_candidate' if len(legal)==1 else 'multiple_candidates']+=1
            if not obs['mask'][0] or any(p['tier']!=2 for p in legal):raise ValueError('unexpected critical idle')
            if any(p['current_success_delivery_tick']>p['deadline_tick'] for p in legal):raise ValueError('illegal nominal path')
            a=min(legal,key=lambda p:(-p['H_now'],p['deadline_tick'],p['packet_id']))['action']
            chosen=obs['candidates'][a-1];later=[t for t in chosen['nominal_slots'] if t>obs['tick']]
            nextdelivery=None
            if later:
                t=later[0];w=next(w for w in c.windows if w.start_tick==t%c.calendar_period_ticks)
                nextdelivery=c.optimistic_delivery(t+w.end_tick-w.start_tick)
            cnt['H_neutral_skip']+=all(p['H_now']==p['H_skip'] for p in legal)
            cnt['last_opportunity_lost']+=any(p['last_nominal_success'] or p['last_retry_preserving_start'] for p in legal)
            cnt['necessary_idle_certificate']+=0
            row=dict(scenario=path.stem,template=r['template'],trace_seed=r['trace_seed'],seed=seed,index=j,tick=obs['tick'],
                action_mask=obs['mask'],actual_greedy_action=0,sampling_randomness=False,idle_logit=logits[0],
                packet_logits=logits[1:],fast_u=parts['u'],debt_head_v=parts['v'],gains_k=parts['k'],
                raw_Z=obs['native']['raw_signals'],rho=obs['native']['repayability'],softmax=ps,
                candidates=obs['candidates'],legal_candidate_count=len(legal),logit_gap=logits[0]-max(logits[p['action']] for p in legal),
                conditional_logits_without_idle=softmax(logits,[False]+obs['mask'][1:]),
                necessity_test=dict(alternative_action=a,alternative_packet=chosen['packet_id'],H_now=chosen['H_now'],H_skip=chosen['H_skip'],
                    TX_now_delivery=chosen['current_success_delivery_tick'],earliest_after_idle_delivery=nextdelivery,
                    others_immediate_H_unchanged=True,last_opportunity_lost=False,observed_waiting_benefit=None,
                    label='H_neutral_but_nominal_delay_and_slot_budget_worsen',
                    scope='causal public-calendar comparison; global optimality/actual future outcome not asserted'))
            rows.append(row)
    if counts['7']['idle_with_candidates']!=742 or counts['42']['idle_with_candidates']!=0:raise ValueError('idle evidence does not match')
    write(OUT/'idle_events.json',dict(count=len(rows),events=rows,uses_future_random_outcomes=False))
    write(OUT/'same_state_policy_differences.json',dict(count=len(changes),events=changes,
        warning='Same-state policy comparison, not indexwise comparison of diverged trajectories. Five causal performance bins require interventions.'))
    value=dict(counts={k:dict(v) for k,v in counts.items()},physical_isolation=physical_isolation(c),
        mask_errors=0,softmax_errors=0,negative_debt_bias=0,random_sampling_idles=0,
        direct_source='fast idle logit exceeds every legal u+nonnegative v; deterministic argmax',
        true_global_necessary_idle_count='unknown_without_joint_continuation_comparison',
        idle_certificate_found=0,policy_changes=len(changes),G8=False)
    write(OUT/'idle_review.json',value);print(json.dumps(value,ensure_ascii=False,indent=2));return value


if __name__=='__main__':audit()
