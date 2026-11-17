from collections import deque,Counter
from fractions import Fraction as F
from pathlib import Path
from time import monotonic
from dataclasses import replace
import torch
from .run import OUT as SOURCE,PRE,METHODS,PROFILES,trace,old_flat,window_values
from .runtime import trial,ec_choice,drift,ec
from ..g8_three_arm_mvp_v1.core import BASE,ROOT,read,write,sha,parameter_hash
from ..g8_three_arm_mvp_v1.run import verify,seal
from ..g8_relation_table_v1_2.run import restore
from ..g8_legal_choice_review_v1.run import from_packets
from ..g8_public_arrival_lookahead_v1.run import summarize
from ..stage8c4n.structure import safety
from ...model.config import load_model_config

OUT=BASE/'artifacts/g8_within_run_drift_review_v1'


def independent_p(profile,tick,R):
    if profile=='flat':return F(1,10)
    if profile=='abrupt':return F(1,5) if tick>=32*R else F(1,10)
    return F(1,10)+F(1,10)*max(F(0),min(F(1),F(tick-16*R,32*R)))


def check_actual(tr,bundle,profile,model):
    attempts={(r['packet_id'],r['number']):r for r in tr['radio_attempts']}
    assert len(attempts)==len(tr['actual_decodes'])==tr['metrics']['attempts']
    for event in tr['actual_decodes']:
        pid,n=event['packet_id'],event['attempt'];a=attempts[pid,n]
        assert event['tx_start']==a['tx_start_tick'] and event['decode_tick']==a['decode_tick']
        p=independent_p(profile,a['tx_start_tick'],model.ticks_per_ms)
        u=bundle['private_uniform64'][pid][n-1]
        assert u==event['private_uniform64'] and F(event['true_probability'])==p
        result=u>=(p.numerator*(1<<64))//p.denominator
        assert result==event['success']==a['success']
    return len(attempts)


def independent_estimates(tr):
    window=deque(maxlen=64);cursor=0;rows=[]
    actual={(a['packet_id'],a['number']):a for a in tr.get('radio_attempts',[])}
    for row in tr['actions']:
        obs,ctx=restore(row['observation'],row['context'])
        assert all(p.generation<=ctx.tick for p in obs.packets)
        assert all(v.watermark<=ctx.tick for v in obs.flows)
        assert all(f.tick<=ctx.tick for f in ctx.feedback_history)
        if actual:
            for f in ctx.feedback_history:
                a=actual[f.packet_id,f.attempt]
                assert f.tick==a['feedback_tick'] and f.success==a['success']
        assert len(ctx.feedback_history)>=cursor
        for f in ctx.feedback_history[cursor:]:window.append(int(not f.success))
        cursor=len(ctx.feedback_history);p=F(2+sum(window),20+len(window));rows.append(p)
        if 'estimated_probability' in row:assert F(row['estimated_probability'])==p
    return rows


def independent_window(tr,left):
    # Sweep receiver transitions without calling unavailable_segments/between.
    from ...structured_rl.contracts import make_contract
    h=tr['metrics']['accounting_tick'];average=time=F(0);rates=[];good=total=sat=0
    for fid in ('A0','A1','B0','B1'):
        c=make_contract(fid,fid[0]);pp=[p for p in tr['packet_outcomes'] if p['flow']==fid]
        selected=[p for p in pp if left<p['deadline']<=h];n=len(selected);miss=sum(not p['on_time'] for p in selected)
        rate=F(miss,n);average+=max(F(0),rate-c.epsilon)/4;rates.append(rate);ok=rate<=c.epsilon
        if c.has_time:
            events=[]
            for p in pp:
                if p['on_time']:events.append((p['delivery'],0))
                if not p['on_time']:events.append((p['deadline'],1))
            first=None;cursor=0;amount=0
            for tick,kind in sorted(events)+[(h,2)]:
                if tick>h:continue
                if first is not None:amount+=max(0,tick-max(cursor,left,first+c.survival_ticks+1))
                cursor=tick
                if kind==0:first=None
                elif kind==1 and first is None:first=tick
            time+=max(F(0),F(amount,h-left)-c.eta)/2;ok=ok and F(amount,h-left)<=c.eta
        total+=n;good+=n-miss;sat+=ok
    return dict(business_J=average+time,average_excess=average,time_excess=time,worst_flow_miss=max(rates),
        on_time_ratio=F(good,total),satisfied_ratio=F(sat,4))


def main():
    assert not OUT.exists() and read(SOURCE/'decision.json')['execution_passed']
    frozen=dict(read(SOURCE/'delivery_manifest.json')['bindings']);verify(frozen)
    for path in (SOURCE/'delivery_manifest.json',Path(__file__)):
        frozen[path.relative_to(ROOT).as_posix()]=sha(path)
    write(OUT/'entry.json',dict(bindings=frozen,new_training=False,fixed_BC_replays=[0,39],G8_original=False))
    start=monotonic();replays=0
    try:
        model=load_model_config(require_verified_gates=False);bundles=read(drift.OUT/'private_tapes.json')
        answer=read(SOURCE/'analysis.json');all_values={};post={};decodes=histories=shadow_checks=0;H_violations=Counter()
        for profile in PROFILES:
            all_values[profile]={m:[] for m in METHODS};post[profile]={m:[] for m in METHODS}
            for method in METHODS:
                for i in range(40):
                    raw=read(SOURCE/'runs'/profile/method/f'tape{i}.json');tr=trace(profile,method,i)
                    all_values[profile][method].append(from_packets(tr['packet_outcomes'],tr['metrics']))
                    if profile!='flat':
                        left=(32 if profile=='abrupt' else 48)*model.ticks_per_ms
                        v=independent_window(tr,left);assert v==window_values(tr,left);post[profile][method].append(v)
                    if 'reused_from' in raw:
                        target=ROOT/raw['reused_from'];assert sha(target)==raw['sha256']
                        if method=='EC_ACK':
                            s=read(SOURCE/'offline_shadows'/profile/f'tape{i}.json')
                            assert all(r['EC_ACK']==r['EC_fixed'] for r in s)
                        continue
                    decodes+=check_actual(tr,bundles[i],profile,model);phat=independent_estimates(tr);histories+=len(phat)
                    if profile!='flat' and method!='EC_ACK':
                        old=read(old_flat(method,i));cut=(32 if profile=='abrupt' else 16)*model.ticks_per_ms
                        assert [r['action'] for r in tr['actions'] if r['tick']<cut]==[r['action'] for r in old['actions'] if r['tick']<cut]
                    assert tr['full_FLUSH'] and tr['decisions']==128 and tr['nominal_probability']=='1/10' and tr['online_reference_calls']==0
                    for j,(row,p_hat) in enumerate(zip(tr['actions'],phat)):
                        obs,ctx=restore(row['observation'],row['context']);view=safety(model,obs,ctx,use_dominance=False)
                        assert list(view.actions)==row['actions'] and list(view.h_mask)==row['H_legal']
                        assert row['action'] in view.actions
                        if not row['H_legal'][row['actions'].index(row['action'])]:H_violations[method]+=1
                        if method.startswith('EC'):
                            assert row['H_legal'][row['actions'].index(row['action'])]
                            used=p_hat if method=='EC_ACK' else F(1,10);assert F(row['probability_used'])==used
                            if j in (0,32,64,96):assert ec_choice(replace(model,tb_failure_probability=used),obs,ctx)[0]==row['action']
            # Rebuild every causal probability estimate and diagnostic decision.
            for i in range(40):
                tr=trace(profile,'EC_fixed',i);estimates=independent_estimates(tr)
                s=read(SOURCE/'offline_shadows'/profile/f'tape{i}.json')
                for row,estimate,shadow in zip(tr['actions'],estimates,s):
                    obs,ctx=restore(row['observation'],row['context']);p=independent_p(profile,ctx.tick,model.ticks_per_ms)
                    assert estimate==F(shadow['estimated_probability']) and p==F(shadow['offline_current_probability'])
                    assert ec_choice(replace(model,tb_failure_probability=estimate),obs,ctx)[0]==shadow['EC_ACK']
                    assert ec_choice(replace(model,tb_failure_probability=p),obs,ctx)[0]==shadow['current_p_reference'];shadow_checks+=1
        for profile in PROFILES:
            for method in METHODS:
                a=all_values[profile]['EC_fixed'];b=all_values[profile][method]
                for part,aa,bb in (('all',a,b),('first_half',a[:20],b[:20]),('second_half',a[20:],b[20:])):
                    assert summarize(aa,bb)==answer['vs_fixed_EC'][profile][method][part]
                assert summarize(all_values['flat'][method],b)==answer['each_method_vs_own_flat'][profile][method]
                if profile!='flat':assert summarize(post[profile]['EC_fixed'],post[profile][method])==answer['post_drift_window_vs_fixed_EC'][profile][method]
        policies=drift.policies();hashes={k:parameter_hash(v) for k,v in policies.items()}
        for profile in ('abrupt','gradual'):
            for i in (0,39):
                for method in ('BC42','BC43','BC44'):
                    _,new=trial(bundles[i],profile,method,policies['C'+method[2:]])
                    old=trace(profile,method,i)
                    for key in ('metrics','packet_outcomes','actions','actual_decodes','radio_attempts'):assert ec.rational(new[key])==old[key]
                    write(OUT/'replays'/profile/method/f'tape{i}.json',new);replays+=1
        assert all(parameter_hash(policies[k])==v for k,v in hashes.items())
        assert hashes==read(SOURCE/'decision.json')['policy_hashes']
        write(OUT/'decision.json',dict(review_passed=True,logical_results_recomputed=600,actual_decodes_checked=decodes,
            causal_decision_histories_checked=histories,causal_shadow_decisions_recomputed=shadow_checks,
            independent_post_drift_integrals=True,all_pair_halves_and_static_controls=True,
            frozen_BC_physical_but_not_H_actions=dict(H_violations),registered_BC_replays=replays,
            policy_hashes_unchanged=True,online_RL_tested=False,new_training=False,seconds=monotonic()-start,G8_original=False))
        print(read(OUT/'decision.json'),flush=True)
    except BaseException as exc:write(OUT/'failure.json',dict(error=repr(exc),registered_BC_replays=replays));raise
    finally:seal(OUT,frozen)


if __name__=='__main__':torch.set_num_threads(1);main()
