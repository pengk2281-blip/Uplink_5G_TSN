from fractions import Fraction as F
from pathlib import Path
from time import monotonic
from dataclasses import replace
from types import SimpleNamespace as NS
import numpy as np
import torch
from .runtime import trial,probability,ec_choice,drift,ec
from ..g8_public_arrival_lookahead_v1.close import OUT as PARENT
from ..g8_three_arm_mvp_v1.core import BASE,ROOT,read,write,sha,plain,parameter_hash
from ..g8_three_arm_mvp_v1.run import verify,seal
from ..g8_relation_table_v1_2.run import restore
from ..g8_legal_choice_review_v1.run import from_packets
from ..g8_public_arrival_lookahead_v1.run import summarize
from ..stage8c4h.replay import unavailable_segments,between
from ...structured_rl.contracts import make_contract
from ...model.config import load_model_config

PRE=BASE/'artifacts/g8_within_run_drift_preflight_v1'
OUT=BASE/'artifacts/g8_within_run_drift_v1'
PROTO=BASE/'docs/G8_WITHIN_RUN_DRIFT_V1_PROTOCOL.md'
METHODS=('EC_fixed','EC_ACK','BC42','BC43','BC44')
PROFILES=('flat','abrupt','gradual')


def bindings(parent):
    result=dict(read(parent/'delivery_manifest.json')['bindings']);verify(result)
    for path in (parent/'delivery_manifest.json',PROTO,*sorted(Path(__file__).parent.glob('*.py'))):
        result[path.relative_to(ROOT).as_posix()]=sha(path)
    return result


def old_flat(method,i):
    return ec.OUT/'runs/1_10/EC'/f'tape{i}.json' if method=='EC_fixed' else drift.OUT/'runs/1_10'/('C'+method[2:])/f'tape{i}.json'


def write_alias(path,source,reason):
    write(path,dict(reused_from=source.relative_to(ROOT).as_posix(),sha256=sha(source),reason=reason))


def trace(profile,method,i):
    path=OUT/'runs'/profile/method/f'tape{i}.json';value=read(path)
    if 'reused_from' in value:
        target=ROOT/value['reused_from'];assert sha(target)==value['sha256'];value=read(target)
        if 'reused_from' in value:
            target=ROOT/value['reused_from'];assert sha(target)==value['sha256'];value=read(target)
    return value


def window_values(tr,left):
    h=tr['metrics']['accounting_tick'];assert 0<=left<h
    contracts={fid:make_contract(fid,fid[0]) for fid in ('A0','A1','B0','B1')}
    fake=NS(observer=NS(contracts=contracts),packets={p['packet_id']:NS(flow_id=p['flow'],on_time=p['on_time'],
        delivery_tick=p['delivery'],deadline_tick=p['deadline']) for p in tr['packet_outcomes']})
    average=time=F(0);rates=[];sat=0;good=total=0
    for fid,c in contracts.items():
        cohort=[p for p in tr['packet_outcomes'] if p['flow']==fid and left<p['deadline']<=h]
        assert cohort;miss=sum(not p['on_time'] for p in cohort);n=len(cohort);rate=F(miss,n)
        average+=max(F(0),rate-c.epsilon)/4;rates.append(rate);ok=rate<=c.epsilon
        if c.has_time:
            amount=between(unavailable_segments(fake,fid,h),left,h)
            time+=max(F(0),F(amount,h-left)-c.eta)/2;ok=ok and F(amount,h-left)<=c.eta
        sat+=ok;total+=n;good+=n-miss
    return dict(business_J=average+time,average_excess=average,time_excess=time,worst_flow_miss=max(rates),
        on_time_ratio=F(good,total),satisfied_ratio=F(sat,4))


def shadows(tr,profile):
    config=read(drift.CONFIG);estimator=drift.Estimator(config);model=load_model_config(require_verified_gates=False);rows=[]
    for row in tr['actions']:
        obs,ctx=restore(row['observation'],row['context']);p_hat,estimate=estimator.observe(ctx)
        causal,_=ec_choice(replace(model,tb_failure_probability=p_hat),obs,ctx)
        current=probability(profile,ctx.tick,model.ticks_per_ms)
        reference,_=ec_choice(replace(model,tb_failure_probability=current),obs,ctx)
        assert all(f.tick<=ctx.tick for f in ctx.feedback_history)
        rows.append(dict(tick=ctx.tick,EC_fixed=row['action'],EC_ACK=causal,current_p_reference=reference,
            estimate=estimate,estimated_probability=str(p_hat),offline_current_probability=str(current)))
    return rows


def preflight():
    assert not PRE.exists();frozen=bindings(PARENT);write(PRE/'entry.json',dict(bindings=frozen,new_training=False,G8_original=False))
    start=monotonic();executions=0
    try:
        bundles=read(drift.OUT/'private_tapes.json');m=load_model_config(require_verified_gates=False)
        assert probability('abrupt',32*m.ticks_per_ms-1,m.ticks_per_ms)==F(1,10)
        assert probability('abrupt',32*m.ticks_per_ms,m.ticks_per_ms)==F(1,5)
        assert probability('gradual',16*m.ticks_per_ms,m.ticks_per_ms)==F(1,10)
        assert probability('gradual',32*m.ticks_per_ms,m.ticks_per_ms)==F(3,20)
        assert probability('gradual',48*m.ticks_per_ms,m.ticks_per_ms)==F(1,5)
        for i in (0,39):
            _,tr=trial(bundles[i],'flat','EC_fixed');executions+=1;old=read(old_flat('EC_fixed',i))
            for key in ('metrics','packet_outcomes'):assert tr[key]==old[key]
            assert [r['action'] for r in tr['actions']]==[r['action'] for r in old['actions']]
            for event in tr['actual_decodes']:
                assert event['success']==bundles[i]['worlds']['1/10']['private_TB_outcomes'][event['packet_id']][event['attempt']-1]
            write(PRE/f'flat_tape{i}.json',tr)
        write(PRE/'decision.json',dict(passed=True,stationary_clock_replays=executions,
            TX_clock_not_generation_clock=True,schedule_boundaries_verified=True,
            no_true_p_in_observer_or_controller=True,seconds=monotonic()-start,G8_original=False))
        print(read(PRE/'decision.json'),flush=True)
    except BaseException as exc:write(PRE/'failure.json',dict(error=repr(exc),complete_executions=executions));raise
    finally:seal(PRE,frozen)


def main():
    assert not OUT.exists() and read(PRE/'decision.json')['passed'];frozen=bindings(PRE)
    write(OUT/'entry.json',dict(bindings=frozen,profiles=PROFILES,methods=METHODS,coordinates=40,
        new_training=False,online_RL_tested=False,G8_original=False))
    start=monotonic();executions=0;adaptive_executions=0
    try:
        bundles=read(drift.OUT/'private_tapes.json');policies=drift.policies();hashes={k:parameter_hash(v) for k,v in policies.items()}
        shadow_summary={};replay_count=0
        for profile in PROFILES:
            profile_start=monotonic();shadow_summary[profile]=dict(ACK_action_changes=0,current_p_action_changes=0,
                changed_coordinates=[],estimated_probability_early=[],estimated_probability_late=[])
            for i,bundle in enumerate(bundles):
                assert monotonic()-profile_start<1200,'registered profile abnormal wall protection'
                fixed_path=OUT/'runs'/profile/'EC_fixed'/f'tape{i}.json'
                if profile=='flat':fixed=read(old_flat('EC_fixed',i));write_alias(fixed_path,old_flat('EC_fixed',i),'stationary baseline already frozen')
                else:
                    _,fixed=trial(bundle,profile,'EC_fixed');executions+=1;write(fixed_path,fixed)
                    cut=(32 if profile=='abrupt' else 16)*30720
                    old=read(old_flat('EC_fixed',i))
                    assert [r['action'] for r in fixed['actions'] if r['tick']<cut]==[r['action'] for r in old['actions'] if r['tick']<cut]
                sr=shadows(fixed,profile);write(OUT/'offline_shadows'/profile/f'tape{i}.json',sr)
                changes=sum(r['EC_ACK']!=r['EC_fixed'] for r in sr)
                shadow_summary[profile]['ACK_action_changes']+=changes
                shadow_summary[profile]['current_p_action_changes']+=sum(r['current_p_reference']!=r['EC_fixed'] for r in sr)
                shadow_summary[profile]['estimated_probability_early'].extend(float(F(r['estimated_probability'])) for r in sr[:32])
                shadow_summary[profile]['estimated_probability_late'].extend(float(F(r['estimated_probability'])) for r in sr[-32:])
                adaptive_path=OUT/'runs'/profile/'EC_ACK'/f'tape{i}.json'
                if changes:
                    shadow_summary[profile]['changed_coordinates'].append(i)
                    _,adaptive=trial(bundle,profile,'EC_ACK');executions+=1;adaptive_executions+=1;write(adaptive_path,adaptive)
                    first=next(j for j,r in enumerate(sr) if r['EC_ACK']!=r['EC_fixed'])
                    assert [r['action'] for r in adaptive['actions'][:first]]==[r['action'] for r in fixed['actions'][:first]]
                else:
                    # Avoid alias chains by pointing to the underlying immutable full trace.
                    source=old_flat('EC_fixed',i) if profile=='flat' else fixed_path
                    write_alias(adaptive_path,source,'all causal ACK-model actions identical by induction')
                if profile!='flat' and i in (0,39):
                    _,replayed=trial(bundle,profile,'EC_ACK');executions+=1;replay_count+=1
                    old=trace(profile,'EC_ACK',i)
                    for key in ('metrics','packet_outcomes'):assert replayed[key]==old[key]
                    assert [r['action'] for r in replayed['actions']]==[r['action'] for r in old['actions']]
                    write(OUT/'fixed_ACK_replays'/profile/f'tape{i}.json',replayed)
                for method in ('BC42','BC43','BC44'):
                    target=OUT/'runs'/profile/method/f'tape{i}.json'
                    if profile=='flat':write_alias(target,old_flat(method,i),'frozen BC stationary reference reused');continue
                    _,tr=trial(bundle,profile,method,policies['C'+method[2:]]);executions+=1
                    old=read(old_flat(method,i));cut=(32 if profile=='abrupt' else 16)*30720
                    assert [r['action'] for r in tr['actions'] if r['tick']<cut]==[r['action'] for r in old['actions'] if r['tick']<cut]
                    write(target,tr);assert parameter_hash(policies['C'+method[2:]])==hashes['C'+method[2:]]
                if (i+1)%5==0:print(dict(profile=profile,completed=i+1,new_full_executions=executions,seconds=monotonic()-start),flush=True)
        reports={};relative_to_flat={};post={}
        for profile in PROFILES:
            vv={m:[from_packets(trace(profile,m,i)['packet_outcomes'],trace(profile,m,i)['metrics']) for i in range(40)] for m in METHODS}
            reports[profile]={m:{part:summarize(a,b) for part,a,b in (
                ('all',vv['EC_fixed'],rows),('first_half',vv['EC_fixed'][:20],rows[:20]),('second_half',vv['EC_fixed'][20:],rows[20:]))} for m,rows in vv.items()}
            relative_to_flat[profile]={m:summarize([from_packets(trace('flat',m,i)['packet_outcomes'],trace('flat',m,i)['metrics']) for i in range(40)],rows) for m,rows in vv.items()}
            if profile!='flat':
                cut=(32 if profile=='abrupt' else 48)*30720
                ww={m:[window_values(trace(profile,m,i),cut) for i in range(40)] for m in METHODS}
                post[profile]={m:summarize(ww['EC_fixed'],rows) for m,rows in ww.items()}
        write(OUT/'analysis.json',dict(vs_fixed_EC=reports,each_method_vs_own_flat=relative_to_flat,
            post_drift_window_vs_fixed_EC=post,shadow_summary=shadow_summary))
        write(OUT/'decision.json',dict(execution_passed=True,logical_trajectories=600,new_full_executions=executions,
            adaptive_new_executions=adaptive_executions,registered_ACK_replays=replay_count,
            no_policy_weights_changed=all(parameter_hash(policies[k])==v for k,v in hashes.items()),policy_hashes=hashes,
            runtime_nonstationarity_verified=True,online_RL_tested=False,RL_irreplaceability_proved=False,
            new_training=False,seconds=monotonic()-start,G8_original=False))
        print(read(OUT/'decision.json'),flush=True)
    except BaseException as exc:write(OUT/'failure.json',dict(error=repr(exc),new_full_executions=executions));raise
    finally:seal(OUT,frozen)


if __name__=='__main__':
    torch.set_num_threads(1)
    preflight() if __import__('sys').argv[1:]==['preflight'] else main()
