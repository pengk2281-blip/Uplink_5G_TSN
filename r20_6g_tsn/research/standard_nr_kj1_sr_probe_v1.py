"""Frozen bounded SR successor validation and one unchanged-rule cost episode.

Reuses the existing performance harness/supervisor. No learner or optimizer.
"""
from __future__ import annotations
import time
PROCESS_ENTER=time.perf_counter()

import json
import os
from pathlib import Path
import sys
import traceback

from r20_6g_tsn.research import standard_nr_kj1_performance_probe_v1 as P

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'r20_6g_tsn/artifacts/standard_nr_kj1_sr_successor_v1_20261029'
PREVIOUS=ROOT/'r20_6g_tsn/artifacts/standard_nr_kj1_performance_probe_v1_20261029'
MODULE='r20_6g_tsn.research.standard_nr_kj1_sr_probe_v1'
MAC=Path('C:/Users/KPP/Desktop/3GPP协议/TS38.321_MAC层协议/38321-j40.docx')
TECHNICAL_END=None


def freeze():
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'launch.json').exists():raise FileExistsError('SR engineering already registered')
    protocol=P.read(PREVIOUS/'protocol.json')
    bindings=dict(protocol['input_sha256'])
    for path in PREVIOUS.iterdir():
        if path.is_file():bindings[path.relative_to(ROOT).as_posix()]=P.sha(path)
    for path in (Path(__file__),Path(__file__).with_name('standard_nr_kj1_sr_successor_v1.py')):
        bindings[path.relative_to(ROOT).as_posix()]=P.sha(path)
    bindings[str(MAC)]=P.sha(MAC)
    for path,digest in bindings.items():
        if P.sha(ROOT/path)!=digest:raise RuntimeError(('SR input changed',path))
    protocol.update(id='KJ1_MINIMAL_SR_STATE_SUCCESSOR_V1_20261029',
        authorization='有界SR状态机最小后继：补齐授权身份、合法SR取消和计时器、故障快照，规则不变；定向验证后仅一条全长成本，继承757.83秒，10000UE/20B/期限/资源及旧停止保持，真实SR耗尽仍退出，不免费恢复，无训练/调参/NOMA/P2/VQ，未知不填',
        scope='normative SR semantic correction in an explicit new runtime, not a lossless-equivalence claim against the old flawed SR transitions',
        inherited_charged_seconds=P.read(PREVIOUS/'results.json')['cumulative_project_charged_seconds'],
        source_clause={'path':str(MAC),'version':'TS38.321 V19.4.0 Release19',
            'clauses':['5.4.4 SR pending/cancel/prohibit/fresh counter','5.4.5 BSR and new-data grant timer'],
            'mechanism_question':'newer applicable standard state-machine correction; no new access resource or free recovery'},
        SR_contract={
            'grant_identity':'carry actual grant_id through receipt; distinguish mode/RNTI/PID/NDI and received effective new-data capacity',
            'capacity':'dry-run inherited byte/LCP/readiness assembly on a UE-only clone of current data and concrete received future DG; never future unseen source or old HARQ bytes as new capacity',
            'configured_grants':'existing concrete CG TX/assembly time retained; no invented advance activation/calendar or unlimited future CG accumulation',
            'cancel_SR':'valid new grants accommodate all current data OR actual qualifying MAC transmission; stop prohibit; do not automatically clear BSR',
            'fresh_trigger':'SR_COUNTER zero only on a newly pending configuration; repeated trigger while pending does not reset',
            'discard':'inherited actual expiry and RLC no-submitted-segment discard; empty buffer alone does not cancel SR; no HARQ flush',
            'timers':'retxBSR restart only for effective received new-data grant or fresh generated BSR, not cached old-BSR retransmission',
            'RA':'same hard scope exit at registered4; private snapshot, no cleanup/resource refund or invented RA parameters',
            'audit':'perUE bounded32 recent local events; relevant source/queue/HARQ and last16 grants on failure; never actor input'},
        targeted_tests=['fresh SR versus repeated trigger','32B grant-before-TX cancellation and separate BSR',
            'insufficient5B retains pending until actual BSR TX, CRC does not undo local cancellation',
            'expiry empty buffer retains SR absent valid grant; paid zero BSR clears',
            'new data after already-received grant respects preparation',
            'retransmission does not extend new-data/BSR-generation timers',
            'partial RLC/HARQ survive expiry','true exhaustion still exits with private context'],
        equivalence='rule source/menu/features unchanged; identical public inputs give identical actions; old/new actual SR observations may differ by intended standards correction',
        input_sha256=bindings)
    P.atomic(OUT/'protocol.json',protocol)
    P.atomic(OUT/'launch.json',dict(protocol_sha256=P.sha(OUT/'protocol.json'),
        registration_seconds=time.perf_counter()-PROCESS_ENTER,source_count=len(bindings)))
    print(json.dumps(dict(status='SR_SUCCESSOR_FROZEN',new_engineering_wall_seconds=1800,
        inherited_seconds=protocol['inherited_charged_seconds'],protocol_sha256=P.sha(OUT/'protocol.json'))),flush=True)


def verify():
    launch=P.read(OUT/'launch.json')
    if P.sha(OUT/'protocol.json')!=launch['protocol_sha256']:raise RuntimeError('SR protocol changed')
    protocol=P.read(OUT/'protocol.json')
    for path,digest in protocol['input_sha256'].items():
        if P.sha(ROOT/path)!=digest:raise RuntimeError(('SR source changed',path))
    if TECHNICAL_END is not None:
        protocol['budget']['technical_wall_seconds']=max(0,TECHNICAL_END-time.perf_counter())
    return protocol


def targeted(S,R,guard):
    checks=[]
    def case(name,fn):
        guard();start=time.perf_counter();detail=fn();guard()
        checks.append(dict(name=name,passed=True,seconds=time.perf_counter()-start,detail=detail))

    def fresh():
        r=S.SrRuntime(mode='IDEAL_STRUCTURE');r._sr_count[5]=3
        r.inject_message(5,'E2',0,'fresh');r.advance(0)
        assert r._sr_count[5]==0 and r._ue(5).sr_pending
        r._sr_count[5]=2;r._ue(5).trigger_bsr('retx')
        assert r._sr_count[5]==2
        return {'fresh_resets':True,'repeated_pending_does_not_reset':True}
    case('fresh_and_repeated_trigger',fresh)

    def sufficient():
        r=S.SrRuntime(mode='EXPLICIT_TECHNICAL',outcomes={'full':False})
        r.inject_message(5,'E2',R.MS,'full-data');r.advance(R.MS+6000)
        assert r._sr_count[5]==1 and r._ue(5).sr_pending
        count=r._sr_count[5]
        g=R.Grant('full',5,2,1,4,24,12,1,0,2,'first',1);r.issue(g)
        r.advance(g.control[1])
        assert not r._ue(5).sr_pending and 5 not in r._sr_prohibit
        assert r._sr_count[5]==count and r._ue(5).bsr_pending
        assert r._ue(5).buffer_bytes()[1]==23 and r._ue(5).queues[1][0].offset==0
        assert r.costs['CCE']==2 and r.costs['DG_reserved_PRB_symbols']==24
        r.advance(g.interval[1]+R.DECODE+1)
        assert not r._ue(5).sr_pending and not r._ue(5).bsr_pending
        assert next(x for _,x in r.public_records() if x.get('grant_id')=='full')['crc']!='OK'
        return {'grant_before_TX_SR_cancel':True,'BSR_separate':True,'clone_does_not_consume_data':True,'CRC_does_not_undo':True}
    case('sufficient_new_grant_and_CRC',sufficient)

    def small():
        r=S.SrRuntime(mode='EXPLICIT_TECHNICAL',outcomes={'small':False})
        r.inject_message(5,'E2',0,'small-data');r.advance(0)
        g=R.Grant('small',5,1,0,3,36,2,1,0,0,'late',2);r.issue(g);r.advance(g.control[1])
        assert r._ue(5).sr_pending and r._ue(5).buffer_bytes()[1]==23
        r.advance(g.interval[1]+R.DECODE+1)
        assert not r._ue(5).sr_pending and not r._ue(5).bsr_pending
        assert r._ue(5).buffer_bytes()[1]==23
        return {'5B_cannot_accommodate23B':True,'actual_BSR_cancels_without_receiver_success':True}
    case('insufficient5B_actual_report',small)

    def discarded():
        r=S.SrRuntime(mode='IDEAL_STRUCTURE');r.inject_message(5,'E2',0,'expired')
        r.advance(2*R.MS)
        assert r._ue(5).buffer_bytes()[1]==0 and r._ue(5).sr_pending and r._ue(5).bsr_pending
        g=R.Grant('zero',5,3,0,3,36,2,1,0,2,'late',2);r.issue(g);r.advance(g.control[1])
        assert not r._ue(5).sr_pending and r._ue(5).bsr_pending
        r.advance(g.interval[1]+R.DECODE+1)
        rec=next(x for _,x in r.public_records() if x.get('grant_id')=='zero')
        assert rec['crc']=='OK' and any(x['lower_bytes']==0 for x in rec['bsr'])
        assert not r._ue(5).bsr_pending and r.costs['DG_reserved_PRB_symbols']==4 and r.costs['CCE']==2
        assert not r.validation()['deliveries']
        return {'empty_not_auto_SR_cancel':True,'paid_zero_BSR':True,'no_business_delivery_or_resource_refund':True}
    case('discard_then_paid_zero_report',discarded)

    def preparation():
        r=S.SrRuntime(mode='IDEAL_STRUCTURE');r.inject_message(5,'E2',R.MS,'new-after-grant')
        g=R.Grant('early',5,1,0,3,36,12,1,0,0,'late',2);r.issue(g)
        r.advance(R.MS+7000)
        assert r._ue(5).sr_pending and any(x['kind']=='SR' and x['ue']==5 for _,x in r.public_records())
        assert r.costs['actual_PUSCH_transmissions']==0
        return {'received_grant_not_usable_for_unprepared_later_data':True,'skipped_PUSCH_not_fake_SR_overlap':True}
    case('preparation_and_later_arrival',preparation)

    def retry():
        r=S.SrRuntime(mode='EXPLICIT_TECHNICAL',outcomes={'origin':False,'retry':True})
        r.inject_message(5,'E2',0,'retry-data')
        g=R.Grant('origin',5,0,1,4,24,12,1,0,0,'first',1);r.issue(g)
        r.advance(g.interval[1]+R.DECODE+1);due=r._retx_bsr[5];raw=r._ue(5).buffers[1].raw
        h=R.Grant('retry',5,1,1,4,24,12,1,0,1,'first',1);r.issue(h,mode='retx')
        r.advance(h.control[1]);assert r._retx_bsr[5]==due
        r.advance(h.interval[1]+R.DECODE+1)
        assert r._retx_bsr[5]==due and r._ue(5).buffers[1].raw==raw
        return {'old_TB_same_bytes':True,'retry_not_new_grant_timer_restart':True,'old_BSR_not_new_generation':True}
    case('retransmission_timer_identity',retry)

    def retry_not_capacity():
        r=S.SrRuntime(mode='EXPLICIT_TECHNICAL',outcomes={'CG:2:A0':True,'mixed-origin':False})
        r.inject_message(0,'E2',R.MS,'mixed-event')
        r.inject_message(0,'A0',2*R.MS,'mixed-periodic0')
        r.inject_message(0,'A0',4*R.MS,'mixed-periodic1')
        g=R.Grant('mixed-origin',0,2,1,4,24,12,1,0,2,'first',1);r.issue(g)
        r.advance(g.interval[1]+R.DECODE+1)
        assert r._ue(0).buffers[1].tbs==32
        h=R.Grant('mixed-retry',0,4,1,4,24,12,1,0,4,'first',1);r.issue(h,mode='retx')
        r.advance(h.control[1])
        assert r._ue(0).buffer_bytes()[0]==23 and r._ue(0).sr_pending
        assert 'mixed-retry' not in r._received_new
        return {'old32B_HARQ_not_capacity_for_new23B':True,'fixed_mixed_UE_and_periodic_contract':True}
    case('retx_is_not_new_data_capacity',retry_not_capacity)

    def partial_and_scope():
        r=S.SrRuntime(mode='IDEAL_STRUCTURE');r.inject_message(5,'E2',0,'partial');r.advance(0)
        local=r._ue(5)
        # Explicit lower-layer submission fixture, not a traffic or policy run.
        local.bsr_pending=False;local.sr_pending=False
        pdu=local.build_new(1,0,5,R.PREP)
        assert pdu is not None and local.queues[1][0].offset==2
        r.advance(2*R.MS)
        assert local.queues[1][0].offset==2 and local.buffers[1].raw==pdu.raw
        q=S.SrRuntime(mode='IDEAL_STRUCTURE');q.inject_message(5,'E2',0,'true-exhaustion')
        try:q.advance(10*R.MS)
        except S.SrScopeExit as error:
            snap=error.snapshot
            assert snap['ue']==5 and snap['SR_counter']==4 and snap['sr_pending'] and snap['not_actor_input']
        else:raise AssertionError('real exhaustion silently continued')
        return {'partial_RLC_and_HARQ_retained':True,'real_SR4_still_scope_exit':True,'private_snapshot':True}
    case('partial_discard_and_true_exhaustion',partial_and_scope)
    return {'status':'PASS','checks':checks,'rules_or_parameters_changed':False}


def configure():
    P.OUT=OUT;P.MODULE=MODULE;P.PROCESS_ENTER=PROCESS_ENTER;P.verify=verify


def worker(deadline):
    global TECHNICAL_END
    protocol=verify()
    TECHNICAL_END=min(deadline,PROCESS_ENTER+protocol['budget']['technical_wall_seconds'])
    memory=P.MemoryProbe()
    def guard():
        if time.perf_counter()>=TECHNICAL_END:raise P.EngineeringStop('SR_TARGETED_TECHNICAL_WALL')
        if memory.rss()>protocol['budget']['aggregate_RSS_bytes']:raise P.EngineeringStop('SR_TARGETED_RSS')
    try:
        from r20_6g_tsn.research import standard_nr_kj1_runtime_v1 as R
        from r20_6g_tsn.research import standard_nr_kj1_public_model_v1 as M
        from r20_6g_tsn.research import standard_nr_kj1_sr_successor_v1 as S
        profile=P.read(R.PROFILE)
        if P.sha(R.PARENT)!=profile['bindings']['parent_design_sha256']:raise RuntimeError('parent mismatch')
        R.load_profile=M.load_profile=lambda:json.loads(json.dumps(profile))
        proof=targeted(S,R,guard)
        P.atomic(OUT/'sr_technical.json',proof)
        guard();memory.close()
        # Runtime factory only. Neither old file bytes nor rule/menu code change.
        R.Kj1Runtime=S.SrRuntime
        S.FAULT_SINK=lambda snapshot:P.atomic(OUT/'private_fault_snapshot.json',snapshot)
        P.worker(deadline)
    except BaseException as error:
        P.atomic(OUT/'worker_result.json',dict(status='INCOMPLETE_SR_TECHNICAL_STOP',complete=False,
            reason=str(error),exception_type=type(error).__name__,traceback=traceback.format_exc(),
            training_updates=0,full_cost_attempts=0,business_metrics=None))
        memory.close()


if __name__=='__main__':
    configure()
    if sys.argv[1]=='freeze':freeze()
    elif sys.argv[1]=='run':P.coordinate()
    elif sys.argv[1]=='worker':worker(float(sys.argv[2]))
    else:raise ValueError('unknown SR probe mode')
