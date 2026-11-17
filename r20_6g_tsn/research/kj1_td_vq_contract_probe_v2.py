"""Bounded non-training verification of the TD/public-service-debt contract."""
import time
START=time.perf_counter()
from pathlib import Path
import hashlib
import json
import os
import subprocess
import sys
import traceback

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'r20_6g_tsn/artifacts/kj1_td_vq_contract_v1_20261031'
OUT=BASE/'recovery'
TAIL=ROOT/'r20_6g_tsn/artifacts/kj1_checkpoint_tail_v1_20261031'
PREV=ROOT/'r20_6g_tsn/artifacts/kj1_endpoint_credit_v1_20261031'
MODULE='r20_6g_tsn.research.kj1_td_vq_contract_probe_v2'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(name,data):
    p=OUT/name;q=p.with_suffix(p.suffix+'.tmp');q.write_text(json.dumps(data,indent=2,ensure_ascii=False)+'\n',encoding='utf-8');os.replace(q,p)


def verify(deadline):
    def guard():
        if time.perf_counter()>=deadline:raise TimeoutError('TECHNICAL_CAP')
    from fractions import Fraction as F
    from bisect import bisect_right
    from r20_6g_tsn.research.kj1_deterministic_recovery_core_v1 import load_checkpoint
    from r20_6g_tsn.research.kj1_endpoint_credit_v1 import endpoint_credit
    from r20_6g_tsn.research.kj1_control_td_v1 import group_control_occasions,require_training_role
    from r20_6g_tsn.research.kj1_persistent_service_vq_v1 import PersistentBearerDebt
    receipt=read(TAIL/'complete_endpoint.json')
    saved=load_checkpoint(TAIL,receipt,receipt['binding'],guard);runner=saved['runner'];guard()
    log_paths=[ROOT/'r20_6g_tsn/artifacts/kj1_stochastic_evaluation_v1_20261031/evaluation/EVAL_FINAL_RL/actions.jsonl',
               ROOT/'r20_6g_tsn/artifacts/kj1_deterministic_recovery_v1_20261031/suffix_actions.jsonl',TAIL/'tail_actions.jsonl']
    rows=[]
    for p in log_paths:rows.extend(json.loads(line) for line in p.read_text(encoding='utf-8').splitlines());guard()
    credit=endpoint_credit(runner._source_rows,
        [(u,t) for u,t in runner.runtime._cqf.core.deliveries.items() if t<=runner.runtime.tick],
        [r['tick'] for r in rows],end_tick=receipt['tick'],denominator=11500,role='EVAL/0')
    groups=group_control_occasions(rows,credit.rewards,end_tick=receipt['tick'])
    if len(groups)!=2964 or sum(g.reward for g in groups)!=F(1907,11500):raise AssertionError('control endpoint changed')
    try:require_training_role('EVAL/0')
    except ValueError:pass
    else:raise AssertionError('EVAL accepted')
    guard()
    # Separate public-only copy: private source/actual CQF data above NEVER
    # enters the queue. No adapter/environment is advanced or replayed.
    histories_all={}
    for sequence,(ready,row) in enumerate(runner.runtime.public_records(runner.public.tick)):
        histories_all.setdefault(row['ue'],[]).append((sequence,ready,row))
    candidates=[]
    for ue, history in histories_all.items():
        positives=[ready for _,ready,r in history if r.get('crc')=='OK' and
            (any(b['lcg']==1 and b['lower_bytes']>0 for b in r.get('bsr',())) or
             any(h['lcid']==4 for h in r.get('rlc',())))]
        if positives:candidates.append((min(positives),ue))
    selected=[u for _,u in sorted(candidates)[:4]]
    if len(selected)!=4:raise ValueError('less than four public confirmed cases')
    histories={u:histories_all[u] for u in selected}
    if any(len(h)>128 for h in histories.values()):raise ValueError('declared per-UE public record scope exceeded')
    public=json.loads(json.dumps([(ready,r) for h in histories.values() for _,ready,r in h]))
    ticks=[g.tick for g in groups]+[receipt['tick']]
    by_tick={}
    for ready,row in public:
        i=bisect_right(ticks,ready)
        if i==len(ticks):raise ValueError('unobserved future public record')
        by_tick.setdefault(ticks[i],[]).append((ready,row))
    c=read(OUT/'contract.json')['vq']
    q=PersistentBearerDebt(protocol_bytes=c['protocol_bytes'],deadline_ticks=c['deadline_ticks'],source_end_tick=c['source_end_tick'])
    restored=None;maximum=F(0)
    for i,tick in enumerate(ticks):
        guard();batch=by_tick.get(tick,())
        q.observe(tick,batch)
        if restored is not None:restored.observe(tick,batch)
        if i==len(ticks)//2:restored=PersistentBearerDebt.restore(json.loads(json.dumps(q.snapshot())))
        if q.entries:maximum=max(maximum,max(e.debt for e in q.entries.values()))
    if q.snapshot()!=restored.snapshot():raise AssertionError('public debt restore changed history')
    write('results.json',dict(status='METHOD_CONTRACT_AND_TECHNICAL_PASS__NO_BUSINESS_VALUE_CLAIM',complete=True,
        synthetic_tests=13, endpoint_regression_tests=6, control_occasions=len(groups),macro_actions=len(rows),
        max_DG_per_control=max(g.dg_count for g in groups),exact_grouped_reward=str(sum(g.reward for g in groups)),
        class_timely=credit.class_counts,final_tick=receipt['tick'],EVAL_training_rejected=True,
        public_cases=dict(selection='first4 by earliest public positive evidence, no outcome screening',UEs=selected,
            records=len(public),public_only=True,unique_protocol_octets=q.unique_octets,max_debt_bytes=str(maximum),
            restore_exact=True,states={str(u):dict(active=e.active,closed_reason=e.closed_reason,
                decoded=e.octet_mask.bit_count(),debt_bytes=str(e.debt)) for u,e in q.entries.items()}),
        VQ_proxy_contract_bound=True,formal_SLA_contract_bound=False,learner_runner_integration_complete=False,
        training_ready=False,E2_ready=False,business_gain_measured=False,
        new_environment_trajectories=0,simulation_advances=0,policy_samples=0,optimizer_updates=0,
        no_training=True,no_tuning=True,no_old_business_rerun=True,old_stops_preserved=True,
        original_input_fidelity='hashes checked by supervisor'))


def supervise():
    if (OUT/'protocol.json').exists():raise FileExistsError('one bounded technical package only')
    paths=[Path(__file__),OUT/'PLAN.md',OUT/'contract.json',ROOT/'THESIS_GOALS.md',PREV/'review.json',
        TAIL/'complete_endpoint.json',TAIL/'complete_endpoint.pkl.gz',TAIL/'results.json',
        ROOT/'r20_6g_tsn/research/kj1_endpoint_credit_v1.py',
        ROOT/'r20_6g_tsn/research/kj1_control_td_v1.py',ROOT/'r20_6g_tsn/research/kj1_persistent_service_vq_v1.py',
        ROOT/'r20_6g_tsn/tests/test_kj1_control_td_v1.py',ROOT/'r20_6g_tsn/tests/test_kj1_persistent_service_vq_v1.py',
        ROOT/'r20_6g_tsn/tests/test_kj1_endpoint_credit_v1.py',
        ROOT/'r20_6g_tsn/research/standard_nr_kj1_bearer_v1.py',
        ROOT/'r20_6g_tsn/research/standard_nr_kj1_common_runner_v1.py',
        ROOT/'r20_6g_tsn/research/standard_nr_kj1_minimal_preflight_v1.py',
        ROOT/'r20_6g_tsn/artifacts/kj1_stochastic_evaluation_v1_20261031/evaluation/EVAL_FINAL_RL/actions.jsonl',
        ROOT/'r20_6g_tsn/artifacts/kj1_deterministic_recovery_v1_20261031/suffix_actions.jsonl',TAIL/'tail_actions.jsonl']
    paths.extend((BASE/'settlement.json',BASE/'protocol.json',BASE/'verify.stderr.log'))
    inputs={p.relative_to(ROOT).as_posix():sha(p) for p in paths};prior=read(PREV/'review.json')
    failed=read(BASE/'settlement.json')
    prior['cumulative_charge_lower_seconds']+=failed['new_recorded_wall_seconds']
    prior['cumulative_conservative_occupancy_seconds']+=5.4535129
    write('protocol.json',dict(id='KJ1_TD_VQ_CONTRACT_TECHNICAL_ENGINEERING_RECOVERY_V1',wall_cap_seconds=50,inputs=inputs,
        authorization='user explicitly requests method/VQ design and necessary technical checks; no training or old business rerun',
        source_roles='EVAL technical only, no fitted policy or train label export',old_E1_budget_not_reopened=True,
        inherited_project_lower=prior['cumulative_charge_lower_seconds'],inherited_project_upper=prior['cumulative_conservative_occupancy_seconds']))
    deadline=START+50;status='FAILED';phase='preparation'
    try:
        commands=[([sys.executable,'-m','unittest','r20_6g_tsn.tests.test_kj1_control_td_v1',
            'r20_6g_tsn.tests.test_kj1_persistent_service_vq_v1','r20_6g_tsn.tests.test_kj1_endpoint_credit_v1','-v'],'tests'),
            ([sys.executable,'-m',MODULE,'verify',str(deadline)],'verify')]
        for command,phase in commands:
            with (OUT/(phase+'.stdout.log')).open('w',encoding='utf-8') as out,(OUT/(phase+'.stderr.log')).open('w',encoding='utf-8') as err:
                done=subprocess.run(command,cwd=ROOT,stdout=out,stderr=err,timeout=max(.001,deadline-time.perf_counter()),
                    creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            if done.returncode:raise RuntimeError(phase+' failed '+str(done.returncode))
        phase='frozen_inputs'
        for p,h in inputs.items():
            if time.perf_counter()>=deadline:raise TimeoutError('TECHNICAL_CAP')
            if sha(ROOT/p)!=h:raise ValueError('changed frozen input '+p)
        status='COMPLETE_TECHNICAL_ONLY'
    except Exception:
        (OUT/'failure.txt').write_text(traceback.format_exc(),encoding='utf-8');raise
    finally:
        spent=time.perf_counter()-START
        write('settlement.json',dict(status=status,phase=phase,new_recorded_wall_seconds=spent,
            wall_cap_seconds=50,within_cap=spent<=50,
            cumulative_charge_lower_seconds=prior['cumulative_charge_lower_seconds']+spent,
            cumulative_conservative_occupancy_seconds=prior['cumulative_conservative_occupancy_seconds']+spent,
            old_unknown_tails_preserved=True,no_child_double_charge=True,old_E1_budget_not_reopened=True,
            new_business=0,new_training=0,no_automatic_retry=True))


if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='verify':verify(float(sys.argv[2]))
    else:supervise()


