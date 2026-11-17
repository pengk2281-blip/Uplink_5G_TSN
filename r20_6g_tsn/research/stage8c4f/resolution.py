"""Prospective resolution contract only; no new trace or policy episode."""
from fractions import Fraction as F
from math import ceil,floor
import hashlib
from .common import *

def main():
    ticks=30720;eta=F(1,10000);H=1280*ticks
    grids=[]
    for n in (8,16,32,64,100,128,320,640):
        grids.append(dict(N=n,miss_grid_percent=float(F(100,n)),max_miss_at_epsilon_01=floor(F(n,10)),
            zero_miss_to_one_miss_changes_SLA=n<10))
    old=read(DEV);counts=[]
    for s in old:
        cs={c['flow_id']:c['contract'] for c in s['contracts']}
        nn={fid:sum(p['flow_id']==fid for p in s['packets']) for fid in cs}
        counts.append(dict(trace=s['id'],counts=nn,classes=cs))
    horizons=[]
    for ms in (15.125,16,200,1250,1280):
        h=F(str(ms))*ticks
        horizons.append(dict(horizon_ms=ms,tick_grid_ratio=float(1/h),allowed_unavailability_ticks=float(eta*h),
            allowed_unavailability_us=float(eta*F(str(ms))*1000),
            one_report_cycle_unavailability_ratio=float(F(3840)/h),
            cycle_is_not_quantization_unit=True))
    write('resolution.json',dict(miss_grids=grids,old_flow_counts=counts,availability=horizons,
        one_tick_ns=float(F(1000000,30720)),report_delay_us=125,
        old_short_horizon_ticks=464640,
        minimum_N_for_one_miss_to_satisfy_epsilon01=10,
        minimum_N_for_1pp_grid=100,minimum_N_for_point5pp_grid=200,
        minimum_horizon_ms_for_125us_event_ratio_at_eta=float(F(1,8)/eta),
        statistical_warning='Grid resolution is not confidence-interval precision. Correlated misses and rare availability events require separate statistical design.',
        no_old_result_reclassified=True,no_certification_access=True))
    scenario_specs=[]
    # Preserve old family definitions, but freeze new IDs/generation horizon.
    # Traffic seeds are already declared exogenous seeds, not additional RL seeds.
    for s in old:
        scenario_specs.append(dict(id='prospective-v2/'+s['id'],source_family=s['id'],
            source_family_sha=hashlib.sha256(canonical(s)).hexdigest(),
            trace_seed=s.get('trace_seed'),contracts=s['contracts'],
            phase_ticks=s['phase_ticks'],
            arrival_rule='Each declared flow follows its fixed Class A/B contract period. Recovery-family extra flows are event-activated during [320ms,640ms), then stop; primary flows continue. No outcome-driven arrivals.',
            recovery_burst_interval_ticks=[320*ticks,640*ticks] if 'recovery' in s['id'] else None))
    protocol=dict(id='PROSPECTIVE-DEVELOPMENT-V2-RESOLUTION-v1',status='frozen configuration; NOT generated or trained',
        title='面向6G-TSN混合流的虚拟队列引导强化学习调度研究',
        reasons=['Class A N=8 grid is 12.5pp, coarser than epsilon=.1','Report-cycle-scale outages dominate a short availability denominator'],
        horizon_ticks=H,horizon_ms=1280,stop_arrivals_at=H,
        class_A=dict(payload_bytes=20,period_ticks=61440,deadline_ticks=30720,epsilon='1/10',survival_ticks=61440,eta_time='1/10000',N_if_full_horizon=640),
        class_B=dict(payload_bytes=20,period_ticks=122880,deadline_ticks=30720,epsilon='1/5',N_if_full_horizon=320),
        historical_B_epsilon='1/10 UNCHANGED; not used in new mixed contract',
        generation_rule='Per-flow fixed phase+integer k*period while generation<H; recovery extra flows only in the declared interval. IDs stable by scenario/flow/k. Packet denominators include every generated packet.',
        failure_rule='Frozen iid attempt p=.1 model; packet-ID and attempt-index keyed exogenous outcomes using each existing family trace_seed; independent of action order.',
        scenarios=scenario_specs,policy_seeds=[42,7],episodes_per_seed=6,
        deterministic_episode_assignment=[s['id'] for s in scenario_specs],
        training_budget=dict(episodes_total=12,scheduled_opportunities_per_full_episode=2560,
            comment='Longer episode increases decision samples; prospective design only, not an extension or rerun of old evidence.',
            training_mechanism='Existing frozen Stage8C-4 optimizer settings remain the reference. New policy objective/interface requires separate approval; this contract authorizes no training.'),
        reward_state_action_H_guidance='unchanged; no new SLA threshold bonus',
        measurement=dict(packet_metric='all generated packets after FLUSH',
            time_metric='Integrate to canonical cycle boundary at max(H,last physical accounting event); release report delay excluded from time denominator. Require future implementation proof.',
            raw_window_duration_recorded=True,tail_FLUSH_preserved=True,
            confidence_method='Report per-seed paired effects and intervals; no significance claim from grid size alone'),
        metrics=dict(primary=['overall_on_time','worst_flow_miss','positive_average_SLA_excess','positive_time_unavailability_excess','SLA_satisfied_flow_ratio'],
            secondary=['fairness','tail_delay','raw_Z_Y','opportunity_regret','recovery']),
        future_ablations=['A0 PPO','A1 PPO+H','A2 H+basic Z','A3 H+heterogeneous VQ','A4 H+VQ+Ohat/fallback','A5 structured VQ-guided RL','EWMA+same Ohat','cumulative+same Ohat'],
        prerequisites=['C-O gate passed','Ohat and fallback interface frozen','training objective approved separately','no held-out use for development'],
        certification_policy='The six existing certification traces remain byte-identical and unopened. Their potential finite-horizon resolution problem requires a separate certification protocol review; V2 does not replace them.',
        training_authorized=False)
    path=ROOT/'configs/STAGE8C4F_PROSPECTIVE_DEV_V2.json'
    if path.exists():raise FileExistsError('Prospective V2 already frozen')
    path.write_text(__import__('json').dumps(encode(protocol),ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    write('prospective_v2_freeze.json',dict(path=path.relative_to(REPO).as_posix(),sha256=sha(path),
        old_development_sha=sha(DEV),certification_replaced=False,generated=False,policy_training=False))
    print('Prospective V2 config frozen: 1280ms, A640/B320 full-horizon packets; no traces generated',flush=True)

if __name__=='__main__':main()
