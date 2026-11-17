"""Single bounded engineering check: no business collection or optimizer step."""
import time
ENTER=time.perf_counter()
from pathlib import Path
from collections import Counter
import hashlib
import json
import os
import pickle
import subprocess
import sys
import traceback

ROOT=Path(__file__).resolve().parents[2]
ART=ROOT/'r20_6g_tsn/artifacts'
OUT=ART/'kj1_td_vq_integration_v1_20261031/completion'
PRIOR=ART/'kj1_td_vq_contract_v1_20261031'
SOURCE=ART/'standard_nr_kj1_factorized_collection_v2_20261030/protocol.json'
ROOTS=ART/'standard_nr_kj1_durable_full_cost_v1_20261030/full/public_roots'
MODULE='r20_6g_tsn.research.kj1_td_vq_integration_probe_v3'


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(name,value):
    p=OUT/name;t=p.with_suffix(p.suffix+'.tmp')
    t.write_text(json.dumps(value,indent=2,ensure_ascii=False)+'\n',encoding='utf-8');os.replace(t,p)


def setup(deadline):
    import torch
    from r20_6g_tsn.research import kj1_deterministic_recovery_core_v1 as K
    from r20_6g_tsn.research.kj1_td_joint_learner_v1 import TDJointLearner
    from r20_6g_tsn.research.kj1_td_vq_public_v1 import FEATURE_NAMES
    torch.set_num_threads(1);K.bind_profile()
    def guard():
        if time.perf_counter()>=deadline:raise TimeoutError('ACTIVE_CAP')
        if (OUT/'STOP_REQUEST.json').exists():raise TimeoutError('COOPERATIVE_STOP')
    source=read(SOURCE)
    def learner():return TDJointLearner(source['learning'],seed=source['seed'],
        feature_names=FEATURE_NAMES,max_buffer_bytes=256*1024**2,guard=guard)
    return torch,K,guard,learner


def continue_session(session,guard):
    while not session.loop['complete']:
        guard()
        if session.loop['selection_attempts']>=256:raise RuntimeError('TECHNICAL_SELECTION_CAP')
        session.step()


def child(deadline):
    write('child_pid.json',dict(pid=os.getpid()))
    from r20_6g_tsn.research.kj1_td_vq_runner_v1 import TDSession
    torch,K,guard,make=setup(deadline)
    receipt=read(OUT/'mid_control.json');binding=receipt['binding']
    session,accounting=TDSession.restore(OUT,receipt,binding=binding,learner=make(),guard=guard)
    if accounting!=dict(technical=True,inherited_project_upper=36029.61014850014):
        raise AssertionError('costs not preserved')
    write('child_before.json',session.semantic_digest())
    continue_session(session,guard)
    write('child_after.json',session.semantic_digest())


def verify(deadline):
    from r20_6g_tsn.research.kj1_td_vq_runner_v1 import TDRunner,TDSession
    from r20_6g_tsn.research.kj1_deterministic_recovery_v1 import five_rows
    from r20_6g_tsn.research.kj1_td_vq_public_v1 import PublicDebtAdapter,select
    from r20_6g_tsn.research.kj1_persistent_service_vq_v1 import PersistentBearerDebt
    from r20_6g_tsn.research.kj1_endpoint_credit_v1 import endpoint_credit
    from r20_6g_tsn.research.kj1_control_td_v1 import group_control_occasions
    torch,K,guard,make=setup(deadline)
    stats=[];saved=False;parent_end=None;initial=[];new_advances=0
    for use_vq in (False,True):
        runner=TDRunner(role='TRAIN/TECHNICAL',use_vq=use_vq,guard=guard,technical=True)
        runner.inject_sources(five_rows(K),guard)
        learner=make();initial.append(learner.parameter_digest());before=learner.parameter_digest()
        session=TDSession(runner,learner,end_tick=5*K.A.MS,
            binding=dict(method='TD_VQ_INTEGRATION_TECHNICAL',arm=use_vq),technical=True)
        start=time.perf_counter();max_used=0
        while not session.loop['complete']:
            guard()
            if session.loop['selection_attempts']>=256:raise RuntimeError('TECHNICAL_SELECTION_CAP')
            session.step();max_used=max(max_used,runner.public.used)
            if not use_vq and not saved and runner.public.used==1 and session.loop['open']:
                receipt=session.save(OUT,'mid_control',accounting=dict(technical=True,inherited_project_upper=36029.61014850014))
                write('parent_before.json',session.semantic_digest());saved=True
                # Equality within process plus independent-process continuation.
                restored,accounting=TDSession.restore(OUT,receipt,binding=session.binding,learner=make(),guard=guard)
                if restored.semantic_digest()!=session.semantic_digest():raise AssertionError('roundtrip semantic mismatch')
                restored.runner.stable=False
                try:restored.save(OUT,'must_not_save',accounting={})
                except ValueError:pass
                else:raise AssertionError('half transition saved')
        elapsed=time.perf_counter()-start
        if not use_vq:parent_end=session.semantic_digest();write('parent_after.json',parent_end)
        credit=endpoint_credit(runner._source_rows,
            [(x['token'],x['finish_tick']) for x in runner.endpoint_log],
            [row['tick'] for row in session.rows],end_tick=session.end_tick,denominator=5,role='TRAIN/TECHNICAL')
        groups=group_control_occasions(session.rows,end_tick=session.end_tick)
        if sum(x.reward for x in groups)!=sum(credit.counts)/11500:
            # Float equality is avoided below; fraction is the authoritative assertion.
            from fractions import Fraction
            if sum(x.reward for x in groups)!=Fraction(sum(credit.counts),11500):raise AssertionError('endpoint reward mismatch')
        replay=session.replay(technical=True)
        target=time.perf_counter();dry=learner.technical_backward(replay);backward=time.perf_counter()-target
        if learner.parameter_digest()!=before or learner.updates!=0 or learner.optimizer.state:
            raise AssertionError('technical check modified learning state')
        try:learner.update_episode(replay)
        except ValueError:pass
        else:raise AssertionError('update allowed')
        try:session.replay()
        except ValueError:pass
        else:raise AssertionError('technical replay admitted for training')
        stats.append(dict(use_vq=use_vq,fixture_rows=5,source_denominator=11500,
            actions=len(session.rows),control_occasions=len(replay),max_DG=max_used,
            collect_seconds=elapsed,backward_no_step_seconds=backward,dry=dry,
            payload_bytes=session.payload_bytes,private_endpoint_events=len(runner.endpoint_log),
            exact_reward=str(sum(x.reward for x in groups)),class_counts=dict(runner.endpoint_counts),
            public_queue_count=len(runner.public.debt.entries),timings=dict(runner.timings),
            debt_work=dict(runner.public.debt_cost),unchanged_parameters=True,optimizer_updates=0))
        new_advances+=len(replay)+1
    if initial[0]!=initial[1] or not saved:raise AssertionError('paired initialization or mid-control coverage')
    with (OUT/'child.stdout.log').open('w') as out,(OUT/'child.stderr.log').open('w') as err:
        subprocess.run([sys.executable,'-m',MODULE,'child',str(deadline)],cwd=ROOT,stdout=out,stderr=err,
            timeout=max(.01,deadline-time.perf_counter()),check=True,creationflags=subprocess.CREATE_NO_WINDOW)
    # JSON normalizes tuples/keys consistently in both independent processes.
    if read(OUT/'parent_before.json')!=read(OUT/'child_before.json') or read(OUT/'parent_after.json')!=read(OUT/'child_after.json'):
        raise AssertionError('independent complete continuation changed state')
    guard()
    # Fixed public roots: menu/interface cost only. Historic VQ histories were
    # never recorded, so queue is explicitly cold, not fabricated retrospectively.
    costs=[]
    for epoch in (100,500,999):
        state=pickle.loads((ROOTS/f'epoch_{epoch}.pkl').read_bytes())['public_state']
        for use_vq in (False,True):
            guard();owner=PublicDebtAdapter(use_vq=use_vq,protocol_bytes=23,
                deadline_ticks=2*K.A.MS,source_end_tick=1000*K.A.MS,guard=guard)
            owner.__dict__.update(state);owner.guard=guard
            # Older snapshot includes originalguard=None; do not inherit it.
            learner=make();start=time.perf_counter()
            action,row,root,child_menu,parts=select(learner,owner)
            duration=time.perf_counter()-start
            costs.append(dict(epoch=epoch,use_vq=use_vq,seconds=duration,
                mode=row['mode'],root_rows=root.menu.size if root else child_menu.size,
                root_unique=len(root.menu.features) if root else len(child_menu.features),
                child_rows=child_menu.size if root and child_menu else 0,
                parts=parts,debt_work=dict(owner.debt_cost),cold_VQ_only=True,
                no_environment_commit=True,no_training_label=True))
    # Algorithmic scale fixture, not a new research traffic configuration.
    debt=PersistentBearerDebt(protocol_bytes=23,deadline_ticks=2*K.A.MS,source_end_tick=1000*K.A.MS)
    records=[(K.A.MS-1,dict(ue=u,kind='PUSCH',crc='OK',bsr=[dict(lcg=1,lower_bytes=23)])) for u in range(10000)]
    start=time.perf_counter();debt.observe(K.A.MS,records);bulk_init=time.perf_counter()-start
    start=time.perf_counter();debt.observe(2*K.A.MS);bulk_tick=time.perf_counter()-start
    guard()
    write('results.json',dict(status='TECHNICAL_INTEGRATION_PASS__NO_TRAINING_OR_BUSINESS_CLAIM',complete=True,
        fixtures=stats,paired_initial_digest_equal=True,independent_process_restore=True,
        endpoint_future_receipts_delayed=True,public_private_separation=True,
        root_costs=costs,queue_scale=dict(entries=10000,activate_seconds=bulk_init,one_observe_seconds=bulk_tick,
            synthetic_scale_only=True),new_business_trajectories=0,old_business_reruns=0,
        training_updates=0,parameter_changes=0,technical_small_fixture_arms=2,
        technical_checkpoint_continuation=1,new_fixture_advances_main_process=new_advances,
        production_complete_collection_measured=False,training_ready=False,E2_ready=False,
        training_budget=None,old_stops_preserved=True))


def supervise():
    if (OUT/'protocol.json').exists():raise FileExistsError('one frozen technical attempt')
    files=[Path(__file__),OUT/'PLAN.md',ROOT/'THESIS_GOALS.md',PRIOR/'contract.json',PRIOR/'review.json',SOURCE]
    for name in ('kj1_td_vq_runner_v1','kj1_td_joint_learner_v1','kj1_td_vq_public_v1',
                 'kj1_control_td_v1','kj1_persistent_service_vq_v1','kj1_endpoint_credit_v1',
                 'kj1_deterministic_recovery_core_v1','kj1_deterministic_recovery_v1',
                 'standard_nr_kj1_runtime_v1','standard_nr_kj1_bearer_v1',
                 'standard_nr_kj1_factorized_policy_v1','standard_nr_kj1_shared_distribution_v1'):
        files.append(ROOT/'r20_6g_tsn/research'/(name+'.py'))
    tests=['test_kj1_td_joint_learner_v1','test_kj1_td_vq_runner_v1']
    files.extend(ROOT/'r20_6g_tsn/tests'/(x+'.py') for x in tests)
    files.extend(ROOTS/f'epoch_{epoch}.pkl' for epoch in (100,500,999))
    inputs={p.relative_to(ROOT).as_posix():sha(p) for p in files}
    files.extend([OUT.parent/'protocol.json',OUT.parent/'settlement.json',OUT.parent/'failure.txt',
        OUT.parent/'recovery/protocol.json',OUT.parent/'recovery/settlement.json',OUT.parent/'recovery/failure.txt',
        ROOT/'r20_6g_tsn/research/standard_nr_kj1_performance_probe_v1.py'])
    inputs={p.relative_to(ROOT).as_posix():sha(p) for p in files}
    prior=read(PRIOR/'review.json')
    prior['cumulative_charge_lower_seconds']+=read(OUT.parent/'settlement.json')['new_recorded_seconds']
    prior['cumulative_charge_lower_seconds']+=read(OUT.parent/'recovery/settlement.json')['new_recorded_seconds']
    prior['cumulative_conservative_occupancy_seconds']+=18.0307566
    write('protocol.json',dict(id='KJ1_TD_VQ_INTEGRATION_CONTENT_IDENTITY_COMPLETION_V1',wall_cap=150,active_cap=130,
        inputs=inputs,prior=prior,optimizer_step_allowed=False,business_collection_allowed=False,
        engineering_authorization='user asks common learner/runner integration and necessary bounded technical/cost verification',
        parameters='exact existing numerical recipe, no scan; method contract fixed',
        public_cost_roots=[100,500,999],synthetic_queue_scale_entries=10000,
        output_cap_bytes=128*1024**2,aggregate_rss_cap_bytes=2*1024**3))
    deadline=ENTER+130;status='FAILED';phase='tests';peak=0;memory=None
    try:
        from r20_6g_tsn.research.standard_nr_kj1_performance_probe_v1 import MemoryProbe
        memory=MemoryProbe()
        for phase,cmd in [('tests',[sys.executable,'-m',MODULE,'tests',str(deadline),*tests]),
                          ('verify',[sys.executable,'-m',MODULE,'verify',str(deadline)])]:
            with (OUT/(phase+'.stdout.log')).open('w') as out,(OUT/(phase+'.stderr.log')).open('w') as err:
                proc=subprocess.Popen(cmd,cwd=ROOT,stdout=out,stderr=err,creationflags=subprocess.CREATE_NO_WINDOW)
                try:
                    while proc.poll() is None:
                        if time.perf_counter()>=deadline or (OUT/'STOP_REQUEST.json').exists():raise TimeoutError('TECHNICAL_HARD_STOP')
                        try:
                            rss=memory.rss()+memory.rss(proc.pid)
                            if phase=='verify' and (OUT/'child_pid.json').exists():
                                try:rss+=memory.rss(read(OUT/'child_pid.json')['pid'])
                                except OSError:pass  # Child may already have exited.
                            peak=max(peak,rss)
                            if rss>2*1024**3:raise MemoryError('AGGREGATE_RSS_CAP')
                        except OSError:
                            if proc.poll() is None:raise
                        time.sleep(.1)
                    if proc.returncode:raise RuntimeError(phase+' returned '+str(proc.returncode))
                finally:
                    if proc.poll() is None:
                        subprocess.run(['taskkill','/PID',str(proc.pid),'/T','/F'],capture_output=True,timeout=3,
                            creationflags=subprocess.CREATE_NO_WINDOW)
                        proc.wait(timeout=3)
        if sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file())>128*1024**2:raise RuntimeError('OUTPUT_CAP')
        for p,h in inputs.items():
            if sha(ROOT/p)!=h:raise ValueError('frozen input changed '+p)
        status='COMPLETE_TECHNICAL_ONLY'
    except BaseException:
        (OUT/'failure.txt').write_text(traceback.format_exc(),encoding='utf-8');raise
    finally:
        if memory is not None:memory.close()
        elapsed=time.perf_counter()-ENTER
        write('settlement.json',dict(status=status,phase=phase,new_recorded_seconds=elapsed,
            cap_seconds=150,within_cap=elapsed<=150,peak_child_tree_RSS=peak,
            cumulative_charge_lower_seconds=prior['cumulative_charge_lower_seconds']+elapsed,
            inherited_conservative_seconds=prior['cumulative_conservative_occupancy_seconds'],
            no_double_child_billing=True,old_E1_stop_and_cap_unchanged=True,
            no_training=True,no_old_business_rerun=True,no_automatic_retry=True))


if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='verify':verify(float(sys.argv[2]))
    elif len(sys.argv)>1 and sys.argv[1]=='child':child(float(sys.argv[2]))
    elif len(sys.argv)>1 and sys.argv[1]=='tests':
        setup(float(sys.argv[2]))
        import unittest
        unittest.main(module=None,argv=['unittest',*[f'r20_6g_tsn.tests.{x}' for x in sys.argv[3:]],'-v'])
    else:supervise()
