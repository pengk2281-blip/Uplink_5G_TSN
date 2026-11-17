"""Bounded necessary-capacity certificate for joint small/full SR cleanup.

No environment, controller trajectory, training or new traffic is executed.
The frozen-menu window bound covers any dispatch of its small and full DGs.
"""
from __future__ import annotations
import time
PROCESS_ENTER=time.perf_counter()
import json
from pathlib import Path
import sys
import traceback
from r20_6g_tsn.research import standard_nr_kj1_performance_probe_v1 as P

ROOT=Path(__file__).resolve().parents[2]
PREVIOUS=ROOT/'r20_6g_tsn/artifacts/standard_nr_kj1_incremental_reuse_v1_20261029'
OUT=ROOT/'r20_6g_tsn/artifacts/standard_nr_kj1_joint_cleanup_capacity_v1_20261029'
MODULE='r20_6g_tsn.research.standard_nr_kj1_joint_cleanup_capacity_v1'
DESIGN=ROOT/'r20_6g_tsn/artifacts/standard_nr_joint_calendar_small_bsr_readonly_v1_20261027/review.json'
PROFILE=ROOT/'r20_6g_tsn/configs/standard_nr_kj1_model_profile_v1.json'
MENU=ROOT/'r20_6g_tsn/research/standard_nr_kj1_causal_adapter_v1.py'
SR=ROOT/'r20_6g_tsn/research/standard_nr_kj1_sr_successor_v1.py'
NR_DATA=Path('C:/Users/KPP/Desktop/3GPP协议/TS38.214_物理层数据程序/38214-j50.docx')


def freeze():
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'launch.json').exists():raise FileExistsError('capacity certificate already frozen')
    previous=P.read(PREVIOUS/'protocol.json');bindings=dict(previous['input_sha256'])
    for path in PREVIOUS.iterdir():
        if path.is_file():bindings[path.relative_to(ROOT).as_posix()]=P.sha(path)
    bindings[Path(__file__).relative_to(ROOT).as_posix()]=P.sha(__file__)
    bindings[str(NR_DATA)]=P.sha(NR_DATA)
    for path,digest in bindings.items():
        if P.sha(ROOT/path)!=digest:raise RuntimeError(('protected source changed',path))
    protocol=dict(id='KJ1_JOINT_SMALL_FULL_DG_CLEANUP_CAPACITY_CERTIFICATE_V1_20261029',
        authorization='用户执行下一步：检验原菜单内小DG及完整新DG共同收尾；发现可能覆盖全部该菜单调度的必要容量反例，先独立复核；若成立，按goals有效性/范围排除不再启动被排除的控制器实现及全长尝试；不改业务/资源/旧停止，不训练/调参/NOMA/P2/VQ，未知不填',
        inherited_charged_seconds=P.read(PREVIOUS/'results.json')['cumulative_project_charged_seconds'],
        budget={'new_engineering_wall_seconds':120,'aggregate_RSS_bytes':2*1024**3,'RSS_sample_seconds':.1},
        budget_rationale='pure frozen-source arithmetic, at mostone exhaustive finite interval scan plus independent witness counts; no model rollout. Existing same-menu upper bound may exclude all joint dispatch, making another full trace uninformative',
        data=previous['data'],trace=previous['trace'],input_sha256=bindings,
        joint_contract={'identity':'design only, not yet adopted or claimed implemented',
            'inputs':'strictly released public SR and committed new grants, same original physical menu',
            'admissible':'for oldest uncovered public SR with a legal new grant, allow both existing small and full DG options to the same UE, equally for rule and future learner',
            'reference_rule':'earliest registered TX then reserved area then original order; baseline convention, not normative or tuned',
            'costs':'all existing DCI/CCE/PRB-symbol and receiver costs; old HARQ retx not new capacity; no refund or free RA',
            'gate':'if necessary window capacity is insufficient even for oracle allocation of ALL small/full rows, do not implement a dispatch policy or launch another cost trajectory inside that excluded menu'},
        bound_scope='this frozen COST0 and registered reservation menu/SR/RA-exit contract; not NR generally, not changed menus, changed RA/reconfiguration, or all RL',
        proof_rules={'unique_UE':'nonperiodic UE>=4 generates one E2 event and has no CG; any useful grant, positive SR suppression, or local cancellation still needs a charged DG reservation to that UE',
            'no_DG':'with no useful DG and no CG, first positive SR within2ms, sr-Prohibit1ms does not skip2ms occasions, counter4 reaches RA at next occasion within10ms of generation; expiry alone does not cancel SR',
            'reservation_horizon':'original menu bounds DG TX by control+2ms; therefore even grant-before-TX cancellation cannot require a TX later than generation+12ms; give another2ms before generation for optimistic preauthorization accounting',
            'row_upper':'13 late full rows minus at leastone fixed CG row plus max6 early small rows OR one shared early full =at most18 separate UE reservations per ms; controls/decoding/B-CG/causality/BSR payload costs relaxed in the upper',
            'counterexample_search':'fixed tape interval enumeration only, no parameter/seed/configuration scan; independently recount selected uniqueUEs and exact parity row upper'})
    P.atomic(OUT/'protocol.json',protocol)
    P.atomic(OUT/'launch.json',dict(protocol_sha256=P.sha(OUT/'protocol.json'),
        registration_seconds=time.perf_counter()-PROCESS_ENTER,source_count=len(bindings)))
    print(json.dumps(dict(status='JOINT_CAPACITY_FROZEN',wall_seconds=120,
        inherited_seconds=protocol['inherited_charged_seconds'],protocol_sha256=P.sha(OUT/'protocol.json'))),flush=True)


def verify():
    p=P.read(OUT/'protocol.json')
    if P.sha(OUT/'protocol.json')!=P.read(OUT/'launch.json')['protocol_sha256']:raise RuntimeError('capacity protocol changed')
    for name,digest in p['input_sha256'].items():
        if P.sha(ROOT/name)!=digest:raise RuntimeError(('capacity source changed',name))
    return p


def worker(deadline):
    memory=P.MemoryProbe();next_rss=-1.
    def guard():
        nonlocal next_rss
        now=time.perf_counter()
        if now>=deadline:raise P.EngineeringStop('CAPACITY_CERTIFICATE_WALL')
        if now>=next_rss:
            if memory.rss()>2*1024**3:raise P.EngineeringStop('CAPACITY_CERTIFICATE_RSS')
            next_rss=now+.1
    try:
        p=verify();guard();profile=P.read(PROFILE);parent=P.read(DESIGN)
        menu=MENU.read_text(encoding='utf-8');sr=SR.read_text(encoding='utf-8')
        assert profile['mac_and_bearer']['sr_trans_max']==4
        assert profile['mac_and_bearer']['sr_prohibit_timer_ms']==1
        assert 'self.tick + 2 * MS' in menu and 'range(36, 48, 2)' in menu
        assert 'ue%2!=epoch%2' in sr and 'self._sr_prohibit[ue]=now+R.MS' in sr
        assert "if not grants:" in sr and "empty queue alone is not an SR cancellation" in sr
        late=parent['late_full_TBs']
        assert len(late)==13 and all(x['PRBs']==12 and x['symbols']==2 for x in late)
        assert sum(x['slot']==1 and x['start_symbol']==2 and x['start_PRB']==0 for x in late)==1
        per_parity={}
        for parity in (0,1):
            allowed=[x for x in late if not (x['slot']==1 and x['start_symbol']==2 and
                        (x['start_PRB']==0 or (x['start_PRB']==12 and parity==0)))]
            per_parity[parity]=len(allowed)+6
        assert per_parity=={0:17,1:18}
        tape=ROOT/p['data']['path']/'private_tape.jsonl';raw=tape.read_bytes()
        assert P.sha(tape)==p['data']['tape_sha256']
        all_rows=[json.loads(line) for line in raw.splitlines()]
        events=[x for x in all_rows if x['class_id']=='E2' and x['ue']>=4]
        assert len(events)==9996 and len({x['ue'] for x in events})==9996
        assert all(x['generation_tick']%30720==0 for x in events)
        counts=[0]*1000
        for x in events:counts[x['generation_tick']//30720]+=1
        prefix=[0]
        for count in counts:prefix.append(prefix[-1]+count)
        # The14ms extension is2ms optimistic advance +10ms max no-DG SR
        # time +2ms registered scheduling horizon. All actual restrictions are
        # relaxed except reservation rows and unique UE ownership.
        best=None
        for a in range(1000):
            guard()
            for b in range(a,1000):
                demand=prefix[b+1]-prefix[a];epochs=(b-a+1)+14;upper=18*epochs
                candidate=(demand-upper,a,b,demand,upper)
                if best is None or candidate[0]>best[0]:best=candidate
        excess,a,b,demand,upper=best
        selected=[x for x in events if a<=x['generation_tick']//30720<=b]
        independent=len({x['ue'] for x in selected})
        low,high=a-2,b+12
        parity_upper=sum(per_parity[e%2] for e in range(low,high+1))
        assert independent==demand and parity_upper<=upper and excess==demand-upper>0
        assert high<1005
        certificate=dict(status='VERIFIED_SAME_MENU_NO_RA_COMPLETION_EXCLUDED',
            scope=p['bound_scope'],witness={'generation_ms_inclusive':[a,b],
            'unique_nonperiodic_UEs':demand,'optimistic_reservation_ms_inclusive':[low,high],
            'optimistic_epochs':high-low+1,'DG_per_epoch_relaxed_upper':18,
            'relaxed_reservation_upper':upper,'minimum_uncovered_UEs':excess,
            'independent_uniqueUE_recount':independent,'independent_parity_row_upper':parity_upper},
            checks={'frozen_sources_and_tape':True,'profile_SR4_prohibit1_and2ms_calendar':True,
            'CG_row_reservation_kept':True,'all_original_small_and_full_rows_credited':True,
            'early_small_full_overlap_not_double_counted':True,'exact_interval_and_parity_counts':True,
            'controls_receiver_QoS_and_causality_relaxed_in_upper':True},
            conclusions={'all_dispatch_within_registered_menu_can_finish_COST0_without_RA':False,
            'global_standard_NR_impossible':False,'RL_value_determined':False,
            'new_menu_or_explicit_paid_RA_would_need_separate_authorization_and_sources':True},
            trajectory_runs=0,training_updates=0)
        P.atomic(OUT/'certificate.json',certificate);guard()
        result=dict(status='BOUND_VERIFIED_NO_FULL_COST_RUN',complete=False,certificate_complete=True,
            reason='necessary_window_capacity_excludes_any_same_menu_joint_small_full_dispatch',
            full_cost_attempts=0,environment_trajectories=0,training_updates=0,optimizer_constructions=0,
            business_metrics=None,full_cost_seconds=None,E1_resumable=False)
    except BaseException as error:
        result=dict(status='CAPACITY_CERTIFICATE_INCOMPLETE_STOP',complete=False,certificate_complete=False,
            reason=str(error),traceback=traceback.format_exc(),full_cost_attempts=0,
            environment_trajectories=0,training_updates=0,business_metrics=None)
    memory.close();P.atomic(OUT/'worker_result.json',result)


if __name__=='__main__':
    P.OUT=OUT;P.MODULE=MODULE;P.PROCESS_ENTER=PROCESS_ENTER;P.verify=verify
    if sys.argv[1]=='freeze':freeze()
    elif sys.argv[1]=='run':P.coordinate()
    elif sys.argv[1]=='worker':worker(float(sys.argv[2]))
    else:raise ValueError('unknown capacity certificate mode')
