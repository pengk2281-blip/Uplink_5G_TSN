"""Approved paired TD/VQ diagnostic with independent stages and full checkpoints.

No default execution on import. prepare freezes and gates; a separately
scheduled pythonw supervisor calls worker only after admission.
"""
import time
ENTER=time.perf_counter()
from collections import Counter
from pathlib import Path
import copy
import gc
import hashlib
import json
import os
import pickle
import stat
import subprocess
import sys
import traceback
from r20_6g_tsn.research.kj1_durable_meter_v1 import atomic,read,sha

ROOT=Path(__file__).resolve().parents[2]
ART=ROOT/'r20_6g_tsn/artifacts'
OUT=ART/'kj1_rtg_recovery_v1_20261101'
PRIOR=ART/'kj1_td_vq_integration_v1_20261031'
METHOD=ART/'kj1_td_vq_contract_v1_20261031/contract.json'
CONFIG=ART/'standard_nr_kj1_factorized_collection_v2_20261030/protocol.json'
MODULE='r20_6g_tsn.research.kj1_rtg_recovery_v1'
IDENTITY='KJ1_RTG_VQ_PAIRED_DEV_E1_20261101'
STAGES=tuple((arm,kind) for kind in ('UPDATE0','TRAIN1','UPDATE1','EVAL') for arm in ('no_vq','vq'))


def require(condition,reason):
    if not condition:raise ValueError(reason)


def same_state(left,right):
    """Compare complete optimizer state without replay-schema restrictions.

    Adam uses integer parameter keys; update history contains sets. Keep those
    types and tensor values rather than hashing their pickle object layout.
    """
    import torch
    if isinstance(left,torch.Tensor):
        return isinstance(right,torch.Tensor) and left.dtype==right.dtype and torch.equal(left,right)
    if isinstance(left,dict):
        return isinstance(right,dict) and left.keys()==right.keys() and all(same_state(left[k],right[k]) for k in left)
    if isinstance(left,(tuple,list)):
        return type(left) is type(right) and len(left)==len(right) and all(same_state(a,b) for a,b in zip(left,right))
    return type(left) is type(right) and left==right


def configure():
    import torch
    from r20_6g_tsn.research import kj1_deterministic_recovery_core_v1 as K
    torch.set_num_threads(1);K.bind_profile()
    return torch,K


def make_learner(p,guard,*,arm=None,updates=False):
    from r20_6g_tsn.research.kj1_rtg_joint_learner_v1 import RTGJointLearner as TDJointLearner
    from r20_6g_tsn.research.kj1_td_vq_public_v1 import FEATURE_NAMES
    return TDJointLearner(p['learning'],seed=p['seed'],feature_names=FEATURE_NAMES,
        max_buffer_bytes=p['limits']['replay_bytes'],guard=guard,allow_updates=updates,
        training_identity=IDENTITY+'/'+arm if arm else None)


def check_inputs(p,guard=lambda:None):
    for path,h in p['inputs'].items():
        guard();require(sha(ROOT/path)==h,'frozen input changed '+path)


def technical(deadline):
    """Isolated scratch update/resume check; no fake production endpoint."""
    torch,K=configure()
    from r20_6g_tsn.research.kj1_rtg_joint_learner_v1 import RTGJointLearner as TDJointLearner,content_digest
    from r20_6g_tsn.research.kj1_td_vq_public_v1 import FEATURE_NAMES
    from r20_6g_tsn.research.kj1_rtg_recovery_support_v1 import TDRunner,FastSession as TDSession, import_train0
    from r20_6g_tsn.research.kj1_deterministic_recovery_v1 import five_rows
    from r20_6g_tsn.research.kj1_td_vq_execution_checks_v1 import load_registered_tape,admit_rule_reuse
    p=read(OUT/'protocol.json')
    def guard():
        if time.perf_counter()>=deadline:raise TimeoutError('PREFLIGHT_CAP')
    qualified={}
    for role in ('TRAIN/0','TRAIN/1','EVAL/0'):
        rows,q=load_registered_tape(role,guard=guard,for_training=role.startswith('TRAIN/'))
        qualified[role]=q
    atomic(OUT/'data_admission.json',qualified)
    rule=admit_rule_reuse(qualified['EVAL/0'],guard=guard);atomic(OUT/'rule_reuse.json',rule)
    learner=make_learner(p,guard)
    runner=TDRunner(role='TRAIN/TECHNICAL',use_vq=True,guard=guard,technical=True)
    runner.inject_sources(five_rows(K),guard)
    session=TDSession(runner,learner,end_tick=5*K.A.MS,technical=True,
        binding=dict(behavior_policy_digest=learner.parameter_digest(),technical_only=True))
    while not session.loop['complete']:
        guard();require(session.loop['selection_attempts']<256,'technical select cap');session.step()
    replay=session.replay(technical=True);base=learner.snapshot()
    class TechnicalLearner(TDJointLearner):
        def _admit_update(self,value):
            require(value.technical_only and value.role=='TRAIN/TECHNICAL','isolated test only')
    def scratch(g):
        obj=TechnicalLearner(p['learning'],seed=p['seed'],feature_names=FEATURE_NAMES,
            max_buffer_bytes=p['limits']['replay_bytes'],guard=g)
        obj.restore_snapshot(base);return obj
    ref=scratch(guard);ref.update_episode(replay)
    broken=scratch(guard)
    class IntentionalStop(Exception):pass
    def interrupt():
        guard()
        if broken.updates==1 and not broken.optimizer_step_inflight:raise IntentionalStop()
    broken.guard=interrupt
    try:broken.update_episode(replay)
    except IntentionalStop:pass
    else:raise AssertionError('technical interrupt missing')
    require(broken.updates==1 and broken.update_cursor is not None,'not at an actual update boundary')
    transport=pickle.loads(pickle.dumps(broken.snapshot(),protocol=5))
    resumed=scratch(guard);resumed.restore_snapshot(transport);resumed.update_episode(replay)
    require(same_state(ref.snapshot(),resumed.snapshot()),'update resume changed model/Adam/RNG/cursor')
    try:learner.update_episode(replay)
    except ValueError:pass
    else:raise AssertionError('production technical gate weakened')
    result=dict(status='PASS_ACTUAL_UPDATE_BOUNDARY_AND_DATA_ADMISSION',
        technical_optimizer_updates=ref.updates+resumed.updates,scientific_updates=0,
        fixture_actions=len(session.rows),fixture_control_opportunities=len(replay),
        interrupted_after=1,model_Adam_rng_cursor_exact=True,technical_weights_discarded=True,
        private_role_qualified=list(qualified),rule_reused_timely=rule['evaluation']['timely'],
        new_business_trajectories=0,training_episode_count_per_arm=2,evaluation_per_arm=1)
    atomic(OUT/'technical.json',result)


def prepare():
    OUT.mkdir(exist_ok=True)
    require(not (OUT/'protocol.json').exists(),'one prospective package, no replacement')
    from r20_6g_tsn.research.kj1_td_vq_execution_checks_v1 import source_files,DATA_BINDINGS
    previous=read(PRIOR/'review.json');c=read(CONFIG)
    files=[Path(__file__),OUT/'PLAN.md',ROOT/'THESIS_GOALS.md',METHOD,CONFIG,PRIOR/'review.json',
        PRIOR/'completion/results.json',PRIOR/'stateful_restore/results.json']+list(source_files())
    names=('kj1_td_vq_runner_v1','kj1_td_joint_learner_v1','kj1_td_vq_public_v1','kj1_td_vq_execution_checks_v1',
        'kj1_td_vq_pair_meter_v1','kj1_deterministic_recovery_core_v1','kj1_persistent_service_vq_v1',
        'kj1_control_td_v1','kj1_progress_journal_v1','kj1_durable_meter_v5','jf_r20_persistent_task_wrapper_v1',
        'standard_nr_kj1_performance_probe_v1')
    files.extend(ROOT/'r20_6g_tsn/research'/(n+'.py') for n in names)
    files.extend([ROOT/'r20_6g_tsn/tools/start_kj1_td_vq_pair_task.ps1',
        ROOT/'r20_6g_tsn/tests/test_kj1_td_vq_execution_v1.py'])
    # Bind the unchanged common scientific source identity inherited by the
    # registered rule; no old output files are overwritten.
    receipt=read(ROOT/'r20_6g_tsn/artifacts/kj1_stochastic_evaluation_v1_20261031/EVAL_RULE.projected.receipt.json')
    for name in receipt['payload']['comparison_contract']['original_common_input_identity']:
        if name.startswith('r20_6g_tsn/research/') and name.endswith('.py') or name.startswith('r20_6g_tsn/configs/'):
            files.append(ROOT/name)
    inputs={f.relative_to(ROOT).as_posix():sha(f) for f in files}
    p=dict(id=IDENTITY,authorization='user: continue execution after concrete24000s paired2TRAIN+1EVAL per-arm recommendation',
        new_wall_cap_seconds=24000,preflight_cap_seconds=180,closeout_seconds=180,
        inputs=inputs,learning=c['learning'],seed=c['seed'],data=DATA_BINDINGS,
        stages=[dict(arm=a,kind=k) for a,k in STAGES],
        limits=dict(replay_bytes=256*1024**2,aggregate_RSS_bytes=2*1024**3,output_bytes=4*1024**3,
                    selections=26676,DG=23712),
        checkpoint_wall_seconds=540,progress_seconds=1,stop_check_seconds=.1,poll_seconds=540,
        original_constraints=dict(UE=10000,bytes=20,generated=11500,source_ms=1000,endpoint_ms=1005,NOMA=False,P2=False),
        model_scope='existing ideal structure, not real deployment',training_authorized=True,
        prior=previous,old_balance_added=0,old_stops_preserved=True,
        unknown_thresholds=dict(rho=None,delta=None,epsilon=None),
        VQ_non_RL_included=False,claim_scope='finite VQ guidance increment inside matched improved learner only',
        new_data_or_hyperparameter_search=False,no_automatic_restart_or_extension=True)
    atomic(OUT/'protocol.json',p)
    status='FAILED';phase='preflight_tests'
    try:
        deadline=ENTER+180
        commands=[('tests',[sys.executable,'-m','unittest','r20_6g_tsn.tests.test_kj1_td_vq_execution_v1','-v']),
            ('technical',[sys.executable,'-m',MODULE,'technical',str(deadline)])]
        for phase,cmd in commands:
            with (OUT/(phase+'.stdout.log')).open('w') as out,(OUT/(phase+'.stderr.log')).open('w') as err:
                completed=subprocess.run(cmd,cwd=ROOT,stdout=out,stderr=err,
                    timeout=max(.01,deadline-time.perf_counter()),creationflags=subprocess.CREATE_NO_WINDOW)
            require(completed.returncode==0,phase+' failed; no business launch')
        check_inputs(p)
        spent=time.perf_counter()-ENTER
        atomic(OUT/'preflight_settlement.json',dict(status='PASS',new_recorded_seconds=spent,
            technical_optimizer_updates=read(OUT/'technical.json')['technical_optimizer_updates'],
            cap=180,within_cap=spent<=180))
        start=time.perf_counter();prelaunch=start-ENTER
        spec=dict(module=MODULE,args=['worker'],whole_new_cap_seconds=24000,
            prelaunch_new_seconds=prelaunch,wall_cap_seconds=24000-prelaunch,
            cooperative_grace_seconds=180,journal_interval_seconds=1,aggregate_RSS_bytes=2*1024**3,
            billing_entry_perf=start,billing_entry_utc_ns=time.time_ns(),
            inherited_lower=previous['cumulative_charge_lower_seconds']+prelaunch,
            inherited_occupancy=previous['cumulative_conservative_occupancy_seconds']+prelaunch,
            inherited_evidence=str(OUT/'protocol.json'),inherited_evidence_sha256=sha(OUT/'protocol.json'),
            source_sha256=sha(ROOT/'r20_6g_tsn/research/kj1_td_vq_pair_meter_v1.py'),
            parent_meter_source_sha256=sha(ROOT/'r20_6g_tsn/research/kj1_durable_meter_v5.py'),
            progress_journal_source_sha256=sha(ROOT/'r20_6g_tsn/research/kj1_progress_journal_v1.py'),
            launcher_sha256=sha(ROOT/'r20_6g_tsn/tools/start_kj1_td_vq_pair_task.ps1'),
            wrapper_sha256=sha(ROOT/'r20_6g_tsn/research/jf_r20_persistent_task_wrapper_v1.py'),
            workload=IDENTITY,business_endpoint_accesses=None)
        atomic(OUT/'spec.json',spec);atomic(OUT/'binding.json',dict(spec_sha256=sha(OUT/'spec.json')))
        from r20_6g_tsn.research.kj1_td_vq_pair_meter_v1 import validate_spec
        validate_spec(OUT,require_windowless=False)
        status='READY_FOR_PERSISTENT_EXECUTION'
        atomic(OUT/'admission.json',dict(status=status,protocol_sha256=sha(OUT/'protocol.json'),
            prelaunch_seconds=prelaunch,remaining_wall=spec['wall_cap_seconds'],new_total_cap=24000))
        print(json.dumps(read(OUT/'admission.json')),flush=True)
    except BaseException:
        atomic(OUT/'preflight_failure.json',dict(status=status,phase=phase,new_recorded_seconds=time.perf_counter()-ENTER,
            traceback=traceback.format_exc(),business_launched=False));raise


def checkpoint_receipt(folder,name='complete'):
    receipt=read(folder/(name+'.json'))
    require((folder/receipt['file']).resolve().parent==folder.resolve(),'checkpoint path escaped stage')
    require(sha(folder/receipt['file'])==receipt['sha256'],'checkpoint asset changed')
    return receipt


def output_bytes(folder):
    total=0
    for path in folder.rglob('*'):
        try:info=path.stat()
        except FileNotFoundError:continue  # Atomic meter temporary was renamed.
        if stat.S_ISREG(info.st_mode):total+=info.st_size
    return total


def pid_alive(pid):
    """Fail closed on inaccessible Windows processes; never signal a PID."""
    import ctypes
    from ctypes import wintypes
    if not isinstance(pid,int) or isinstance(pid,bool) or pid<=0:return False
    api=ctypes.WinDLL('kernel32',use_last_error=True)
    api.OpenProcess.argtypes=[wintypes.DWORD,wintypes.BOOL,wintypes.DWORD]
    api.OpenProcess.restype=wintypes.HANDLE
    api.GetExitCodeProcess.argtypes=[wintypes.HANDLE,ctypes.POINTER(wintypes.DWORD)]
    api.CloseHandle.argtypes=[wintypes.HANDLE]
    handle=api.OpenProcess(0x1000,False,pid)
    if not handle:return ctypes.get_last_error()!=87
    try:
        code=wintypes.DWORD()
        return not api.GetExitCodeProcess(handle,ctypes.byref(code)) or code.value==259
    finally:api.CloseHandle(handle)


def resume_admission(*,supervised=False):
    """Read-only gate for an explicitly registered, same-boot infrastructure loss.

    A final worker result, STOP, expired budget or missing full checkpoint is
    never converted into permission to retry. Public roots are not accepted.
    The two-second clock comparison is an engineering discontinuity guard;
    the immutable original monotonic AND UTC deadlines must still be open.
    """
    p=read(OUT/'protocol.json');spec=read(OUT/'spec.json');request=read(OUT/'resume_request.json')
    ph=sha(OUT/'protocol.json');sh=sha(OUT/'spec.json');rh=sha(OUT/'resume_request.json')
    require(request['reason']=='infrastructure_interruption','only explicit infrastructure recovery')
    require(request['protocol_sha256']==ph and request['spec_sha256']==sh,'resume protocol/spec identity')
    require(read(OUT/'binding.json')['spec_sha256']==sh and read(OUT/'admission.json')['protocol_sha256']==ph,'original admission changed')
    require(not (OUT/'results.json').exists() and not (OUT/'STOP_REQUEST.json').exists(),'final result or scientific stop cannot resume')
    attempt=request['attempt_id']
    require(isinstance(attempt,str) and attempt.startswith('resume_') and
        all(c.isalnum() or c in '_-' for c in attempt),'invalid resume attempt name')
    attempt_folder=OUT/attempt
    require(not (attempt_folder/'worker_started.json').exists(),'resume attempt already consumed')
    require(supervised or not attempt_folder.exists(),'resume output must be new')
    elapsed=time.perf_counter()-spec['billing_entry_perf']
    utc_elapsed=(time.time_ns()-spec['billing_entry_utc_ns'])/1e9
    require(min(elapsed,utc_elapsed)>=0 and abs(elapsed-utc_elapsed)<=2,'resume supports same boot without clock discontinuity only')
    require(max(elapsed,utc_elapsed)<spec['wall_cap_seconds']-p['closeout_seconds'],'original active deadline reached')
    previous=Path(request['prior_fees_file'])
    if not previous.is_absolute():previous=OUT/previous
    require(previous.resolve().is_relative_to(OUT.resolve()),'fees evidence outside original output')
    require(sha(previous)==request['prior_fees_sha256'],'prior fee evidence changed')
    fee=read(previous)
    require(fee['billing_entry_perf']==spec['billing_entry_perf'] and fee['whole_new_cap_seconds']==24000,'fee origin/cap mismatch')
    require(fee['sampled_perf']<=time.perf_counter() and fee['whole_new_spent_seconds']<24000,'fee chronology or cap')
    require(fee['whole_new_spent_seconds']<=spec['prelaunch_new_seconds']+elapsed+2,'fee cost exceeds inherited elapsed')
    require(not any(x in str(fee.get('reason','')) for x in ('LIMIT','COOPERATIVE','FORCED_TREE_STOP')),'prior hard/voluntary stop cannot resume')
    old_pids=[fee.get('target_pid'),fee.get('supervisor_pid')]
    for name in ('worker_started.json','attempt_started.json'):
        if (OUT/name).exists():old_pids.append(read(OUT/name).get('pid'))
    require(all(not pid_alive(pid) for pid in old_pids),'original worker or supervisor still live')
    for name,field in (('stages.json','stages_sha256'),('active_checkpoint.json','active_checkpoint_sha256')):
        actual=sha(OUT/name) if (OUT/name).exists() else None
        require(request[field]==actual,'resume asset manifest changed '+name)
    check_inputs(p)
    manifest=read(OUT/'stages.json') if (OUT/'stages.json').exists() else dict(completed={},next_index=0)
    completed={};outcomes={};arm_updates={'no_vq':0,'vq':0};missing=False
    for arm,stage in STAGES:
        key=arm+'_'+stage;folder=OUT/key;receipt_path=folder/'stage_receipt.json'
        if not receipt_path.exists():missing=True;continue
        require(not missing,'completed stages are not a prefix')
        receipt=read(receipt_path);result=read(folder/'results.json');cp=checkpoint_receipt(folder)
        require(receipt['complete'] and receipt['arm']==arm and receipt['stage']==stage and receipt['protocol_sha256']==ph,'stage receipt identity')
        require(receipt['result_sha256']==sha(folder/'results.json') and receipt['checkpoint_sha256']==cp['sha256'] and result['checkpoint']==cp,'completed stage assets changed')
        require(result['complete'] and result['arm']==arm and result['kind']==stage,'completed result identity')
        binding=cp['binding'];role='EVAL/0' if stage=='EVAL' else 'TRAIN/'+stage[-1]
        bound_stage='TRAIN'+stage[-1] if stage.startswith('UPDATE') else stage
        require(cp['completed_commit_boundary'] and cp['loop']['complete'] and
            binding['protocol_sha256']==ph and binding['arm']==arm and binding['stage']==bound_stage and
            binding['role']==role and binding['tape_sha256']==p['data'][role]['sha256'],
            'completed checkpoint contract mismatch')
        completed[key]=receipt;arm_updates[arm]=result['model_updates']
        if stage=='EVAL':outcomes[arm]=result
    require(manifest['next_index']==len(manifest['completed']),'stage manifest index')
    for key,receipt in manifest['completed'].items():require(completed.get(key)==receipt,'manifest lost a completed stage')
    # A stage receipt committed just before a crash may be ahead of stages.json;
    # adopt it rather than replaying a completed TRAIN or UPDATE.
    active=None
    if len(completed)<len(STAGES):
        arm,stage=STAGES[len(completed)];key=arm+'_'+stage;folder=OUT/key
        pointer=read(OUT/'active_checkpoint.json') if (OUT/'active_checkpoint.json').exists() else None
        if pointer and pointer['arm']==arm and pointer['stage']==stage:
            require(pointer['folder']==key,'active stage folder mismatch')
            cp=pointer['receipt'];name=Path(cp['file']).name
            require(name.endswith('.pkl.gz') and name==cp['file'],'active checkpoint must be full local asset')
            require(checkpoint_receipt(folder,name[:-7])==cp,'active checkpoint receipt changed')
            binding=cp['binding'];role='EVAL/0' if stage=='EVAL' else 'TRAIN/'+stage[-1]
            expected_stage='TRAIN'+stage[-1] if stage.startswith('UPDATE') else stage
            require(binding['protocol_sha256']==ph and binding['arm']==arm and binding['stage']==expected_stage and binding['role']==role,'active binding identity')
            require(binding['training_identity']==IDENTITY+'/'+arm and binding['namespace']==p['data'][role]['namespace'] and binding['tape_sha256']==p['data'][role]['sha256'],'active replay/tape identity')
            require(cp['completed_commit_boundary'] and cp['private_not_actor_input'],'full stable checkpoint required')
            if stage.startswith('UPDATE'):require(cp['loop']['complete'],'update requires complete TRAIN replay')
            active=pointer
        else:
            require(not folder.exists(),'interrupted stage lacks a bound full checkpoint; cannot restart it')
    if supervised:
        supervision=read(OUT/'resume_supervision.json')
        for field,value in (('request_sha256',rh),('spec_sha256',sh),('protocol_sha256',ph),
            ('original_deadline_perf',spec['billing_entry_perf']+spec['wall_cap_seconds']),('attempt_id',attempt),('active',True)):
            require(supervision.get(field)==value,'resume supervisor binding '+field)
        require(pid_alive(supervision['supervisor_pid']),'resume requires a live original-deadline supervisor')
        require(attempt_folder.is_dir(),'supervisor did not allocate attempt output')
    return dict(admitted=True,status='ADMITTED_SAME_DEADLINE_INFRASTRUCTURE_RESUME',attempt_id=attempt,
        request_sha256=rh,spec_sha256=sh,protocol_sha256=ph,
        original_deadline_perf=spec['billing_entry_perf']+spec['wall_cap_seconds'],
        completed_stages=list(completed),completed=completed,arm_updates=arm_updates,outcomes=outcomes,
        active=active,active_checkpoint_sha256=request['active_checkpoint_sha256'],
        prior_fees_file=str(previous),prior_fees_sha256=request['prior_fees_sha256'],
        prior_optimizer_updates=fee.get('optimizer_updates'))


def worker(*,resume=False):
    torch,K=configure()
    from r20_6g_tsn.research.kj1_rtg_recovery_support_v1 import TDRunner,FastSession as TDSession, import_train0
    from r20_6g_tsn.research.kj1_td_joint_learner_v1 import content_digest
    from r20_6g_tsn.research.kj1_td_vq_execution_checks_v1 import load_registered_tape,paired_summary
    from r20_6g_tsn.research.kj1_progress_journal_v1 import AppendProgress
    p=read(OUT/'protocol.json');spec=read(OUT/'spec.json')
    require(read(OUT/'admission.json')['protocol_sha256']==sha(OUT/'protocol.json'),'unadmitted inputs')
    require(sha(OUT/'spec.json')==read(OUT/'binding.json')['spec_sha256'],'spec binding')
    recovery=resume_admission(supervised=True) if resume else None
    attempt_folder=OUT/recovery['attempt_id'] if resume else OUT
    require(not (attempt_folder/'worker_started.json').exists(),'no automatic restart')
    with (attempt_folder/'worker_started.json').open('x',encoding='utf-8') as stream:
        json.dump(dict(pid=os.getpid(),started_utc_ns=time.time_ns(),explicit_resume=resume),stream)
    if resume:atomic(attempt_folder/'resume_admission.json',recovery)
    deadline=spec['billing_entry_perf']+spec['wall_cap_seconds']
    active_deadline=deadline-p['closeout_seconds']
    technical_updates=read(OUT/'technical.json')['technical_optimizer_updates']
    arm_updates={'no_vq':0,'vq':0};completed={};outcomes={};session=None;learner=None
    if recovery:
        arm_updates=recovery['arm_updates'];completed=recovery['completed'];outcomes=recovery['outcomes']
    retained_update_floor=technical_updates+sum(arm_updates.values())
    if recovery and recovery['active']:
        retained_update_floor=max(retained_update_floor,recovery['active']['total_optimizer_updates'])
    prior_update_count=recovery['prior_optimizer_updates'] if recovery else None
    discarded_updates=max(0,prior_update_count-retained_update_floor) if type(prior_update_count) is int else 0
    phase='VERIFY';arm=None;stage=None;closing=False;save_busy=False
    next_check=next_progress=next_snapshot=0.;slot=0
    stage_start=time.perf_counter();stage_updates_start=0
    progress=AppendProgress(attempt_folder/'progress.jsonl')

    def current_updates():
        values=dict(arm_updates)
        if learner is not None and arm is not None:values[arm]=max(values[arm],learner.updates)
        return max(retained_update_floor,technical_updates+sum(values.values()))+discarded_updates

    def fees():
        return dict(new_package_elapsed_seconds=spec['prelaunch_new_seconds']+time.perf_counter()-spec['billing_entry_perf'],
            original_new_cap_seconds=20000,old_balance_added=0,
            inherited_project_lower=p['prior']['cumulative_charge_lower_seconds'],
            inherited_project_upper=p['prior']['cumulative_conservative_occupancy_seconds'],
            authoritative_settlement=str((attempt_folder/'settlement.json').relative_to(OUT)),old_unknown_tails_preserved=True)

    def publish(force=False):
        nonlocal next_progress
        now=time.perf_counter()
        if not force and now<next_progress:return
        next_progress=now+1
        value=dict(phase=phase,arm=arm,stage=stage,elapsed_seconds=fees()['new_package_elapsed_seconds'],
            optimizer_updates=current_updates(),technical_optimizer_updates=technical_updates,
            scientific_optimizer_updates=current_updates()-technical_updates,
            retained_model_optimizer_updates=current_updates()-technical_updates-discarded_updates,
            discarded_optimizer_updates_lower_bound=discarded_updates,optimizer_update_count_exact=not resume,
            completed_stages=list(completed),tick=session.runner.runtime.tick if session else None,
            selections=session.loop['selection_attempts'] if session else None,
            replay_bytes=session.payload_bytes if session else None,closing=closing)
        progress.publish(value)

    def save(name):
        nonlocal save_busy
        require(session is not None and not save_busy,'missing session or nested save')
        save_busy=True
        try:
            folder=OUT/(arm+'_'+stage)
            # Keep every pre-interruption checkpoint file intact. The complete
            # alias is only a stage pointer; its old receipt is also preserved
            # in this attempt's resume_admission.json.
            physical_name=recovery['attempt_id']+'_'+name if resume else name
            receipt=session.save(folder,physical_name,accounting=fees())
            if resume and name=='complete':atomic(folder/'complete.json',receipt)
            atomic(OUT/'active_checkpoint.json',dict(arm=arm,stage=stage,
                folder=arm+'_'+stage,receipt=receipt,completed_stages=list(completed),
                total_optimizer_updates=current_updates(),automatic_resume_authorized=False))
            return receipt
        finally:save_busy=False

    def guard():
        nonlocal next_check,next_snapshot,slot
        now=time.perf_counter()
        if now>= (deadline-4 if closing else active_deadline):raise TimeoutError('WHOLE_PACKAGE_ACTIVITY_OR_CLOSEOUT_LIMIT')
        if save_busy:return
        if now<next_check:return
        next_check=now+.1
        if not closing and (OUT/'STOP_REQUEST.json').exists():raise TimeoutError('COOPERATIVE_STOP')
        publish()
        # UPDATE guards may occur inside a batch before step: old weights,
        # unchanged cursor and RNG reconstruct that same batch on recovery.
        if session is not None and now>=next_snapshot and session.runner.stable and not session.runner._critical and not learner.optimizer_step_inflight:
            save('rolling_'+str(slot));slot=1-slot;next_snapshot=time.perf_counter()+540

    try:
        check_inputs(p,guard);publish(True)
        rule=read(OUT/'rule_reuse.json')
        for arm,stage in STAGES:
            if arm+'_'+stage in completed:continue
            guard();phase=stage;stage_start=time.perf_counter();session=None;learner=None
            folder=OUT/(arm+'_'+stage)
            restored=recovery and recovery['active'] and recovery['active']['folder']==folder.name
            if not restored:folder.mkdir(exist_ok=False)
            updates=stage.startswith('UPDATE')
            learner=make_learner(p,guard,arm=arm,updates=updates)
            stage_updates_start=arm_updates[arm]
            if restored:
                receipt=recovery['active']['receipt']
                # Suppress periodic snapshots until the entire saved runner,
                # replay, learner/RNG and cursor have been restored together.
                next_snapshot=float('inf')
                session,_=TDSession.restore(folder,receipt,binding=receipt['binding'],learner=learner,guard=guard)
                require(not session.technical,'technical fixture cannot resume production')
                require(technical_updates+learner.updates+sum(v for a,v in arm_updates.items() if a!=arm)==recovery['active']['total_optimizer_updates'],'saved model update count mismatch')
            if updates:
                if not restored:
                    src=(ROOT/'r20_6g_tsn/artifacts/kj1_td_vq_pair_v1_20261031' if stage=='UPDATE0' else OUT)/(arm+'_TRAIN'+stage[-1]);receipt=checkpoint_receipt(src)
                    session,_=(import_train0(src,receipt,learner=learner,guard=guard,protocol=p) if stage=='UPDATE0' else TDSession.restore(src,receipt,binding=receipt['binding'],learner=learner,guard=guard))
                    if stage=='UPDATE0':
                        require(learner.updates==0 and not learner.started_replays,'TRAIN0 must be untouched initial behavior')
                        session.binding=dict(session.binding, protocol_sha256=sha(OUT/'protocol.json'), training_identity=IDENTITY+'/'+arm)
                require(session.loop['complete'] and not session.technical,'update needs complete registered train')
                replay=session.replay()
                next_snapshot=time.perf_counter()+540
                update_already_complete=learner.update_cursor is None and replay.identity in learner.started_replays
                if update_already_complete:
                    require(restored and learner.completed_episode_updates==int(stage[-1])+1,'unexpected completed update')
                    logs=read(folder/'update_log.json') if (folder/'update_log.json').exists() else None
                else:logs=learner.update_episode(replay)
                receipt=save('complete')
                result=dict(complete=True,kind=stage,arm=arm,seconds=time.perf_counter()-stage_start,
                    replay_identity=replay.identity,control_occasions=len(replay),
                    updates_this_stage=learner.updates-stage_updates_start,model_updates=learner.updates,
                    final_digest=learner.parameter_digest(),checkpoint=receipt,
                    scientific_training=True,endpoint_role=session.runner.role,
                    update_log_available=logs is not None)
                atomic(folder/'update_log.json',logs)
                del replay,logs
            else:
                previous=None if stage=='TRAIN0' else ('UPDATE0' if stage=='TRAIN1' else 'UPDATE1')
                if previous and (not restored or stage=='EVAL'):
                    src=OUT/(arm+'_'+previous);receipt=checkpoint_receipt(src)
                    bundle=K.load_checkpoint(src,receipt,receipt['binding'],guard)
                    if not restored:learner.restore_snapshot(bundle['session'])
                    else:eval_initial=bundle['session']
                    del bundle
                if stage=='EVAL':
                    learner.allow_updates=False;learner.freeze()
                    # This learner is a separate copy; original LAST snapshot
                    # and its RNG remain immutable on disk throughout EVAL.
                    if not restored:eval_initial=learner.snapshot()
                role='EVAL/0' if stage=='EVAL' else 'TRAIN/'+stage[-1]
                if restored:
                    runner=session.runner;binding=session.binding;q=p['data'][role]
                    require(runner.role==role and session.end_tick==K.C.CHARGED_END,'restored trajectory identity')
                else:
                    rows,q=load_registered_tape(role,guard=guard,for_training=stage!='EVAL')
                    runner=TDRunner(role=role,use_vq=arm=='vq',guard=guard)
                    runner.inject_sources(rows,guard)
                    binding=dict(protocol_sha256=sha(OUT/'protocol.json'),arm=arm,stage=stage,
                        role=role,namespace=q['namespace'],tape_sha256=q['sha256'],
                        training_identity=IDENTITY+'/'+arm,behavior_policy_digest=learner.parameter_digest())
                    session=TDSession(runner,learner,end_tick=K.C.CHARGED_END,binding=binding)
                next_snapshot=time.perf_counter()+540
                while not session.loop['complete']:
                    guard();require(session.loop['selection_attempts']<=p['limits']['selections'],'selection cap')
                    require(session.loop['grants']<=p['limits']['DG'],'DG cap')
                    step_result=session.step()
                    if step_result is not None:
                        for key,value in step_result[2].items():session.runner.timings['selection_'+key]+=value
                    guard()
                runner.costs['selections']=session.loop['selection_attempts']
                runner.costs['DG']=session.loop['grants']
                evaluation=runner.evaluate(guard)
                require(evaluation['generated']==11500,'full denominator')
                require(evaluation['timely']==runner.paid_timely,'private log/evaluator mismatch')
                require({c:x['timely'] for c,x in evaluation['classes'].items()}==
                    {c:runner.endpoint_counts[c] for c in K.C.CLASSES},'class reward accounting')
                if stage=='EVAL':
                    end_state=learner.snapshot()
                    for key in ('model','optimizer','updates','completed_episode_updates'):
                        require(same_state(eval_initial[key],end_state[key]),'EVAL modified learner '+key)
                receipt=save('complete')
                result=dict(complete=True,kind=stage,arm=arm,role=role,seconds=time.perf_counter()-stage_start,
                    tape_sha256=q['sha256'],evaluation=evaluation,
                    selections=session.loop['selection_attempts'],records=len(session.rows),
                    model_updates=learner.updates,behavior_digest=binding['behavior_policy_digest'],
                    final_digest=learner.parameter_digest(),checkpoint=receipt,
                    public_VQ_entries=len(runner.public.debt.entries),VQ_work=dict(runner.public.debt_cost),runner_timings=dict(runner.timings))
                atomic(folder/'private_endpoint_log.json',runner.endpoint_log)
                if stage=='EVAL':outcomes[arm]=result
            arm_updates[arm]=learner.updates
            atomic(folder/'results.json',result)
            complete_receipt=dict(arm=arm,stage=stage,complete=True,
                result_sha256=sha(folder/'results.json'),checkpoint_sha256=receipt['sha256'],
                protocol_sha256=sha(OUT/'protocol.json'),cost=fees())
            atomic(folder/'stage_receipt.json',complete_receipt)
            completed[arm+'_'+stage]=complete_receipt
            atomic(OUT/'stages.json',dict(completed=completed,next_index=len(completed),arm_updates=arm_updates,fees=fees()))
            publish(True)
            if output_bytes(OUT)>p['limits']['output_bytes']:
                raise RuntimeError('OUTPUT_CAP')
            session=None;learner=None;gc.collect()
        summary=paired_summary(outcomes['no_vq'],outcomes['vq'],rule)
        result=dict(status='COMPLETE_PAIRED_TD_VQ_DEV_E1',complete=True,paired=summary,
            completed_stages=list(completed),scientific_optimizer_updates=sum(arm_updates.values())+discarded_updates,
            technical_optimizer_updates=technical_updates,optimizer_updates=current_updates(),
            retained_model_optimizer_updates=sum(arm_updates.values()),
            discarded_optimizer_updates_lower_bound=discarded_updates,optimizer_update_count_exact=not resume,
            missing_interruption_tail_updates_unknown=resume,
            new_business_trajectories=6,old_rule_reruns=0,old_stops_preserved=True,
            no_tuning=True,NOMA=False,P2=False,fees=fees())
    except BaseException as error:
        closing=True;phase='STOP_SAVE'
        saved=None;save_error=None
        if session is not None and session.runner.stable and not session.runner._critical and not learner.optimizer_step_inflight:
            try:saved=save('stopped_complete_boundary')
            except BaseException:save_error=traceback.format_exc()
        result=dict(status='INCOMPLETE_PAIRED_TD_VQ_STOP',complete=False,reason=str(error),
            traceback=traceback.format_exc(),stage=stage,arm=arm,completed_stages=list(completed),
            optimizer_updates=current_updates(),scientific_optimizer_updates=current_updates()-technical_updates,
            retained_model_optimizer_updates=current_updates()-technical_updates-discarded_updates,
            discarded_optimizer_updates_lower_bound=discarded_updates,optimizer_update_count_exact=not resume,
            missing_interruption_tail_updates_unknown=resume,
            technical_optimizer_updates=technical_updates,saved_checkpoint=saved,save_error=save_error,
            last_tick=session.runner.runtime.tick if session else None,paired=None,fees=fees(),
            old_stops_preserved=True,no_automatic_retry=True,no_denominator_reduction=True)
    finally:
        phase='FINAL';publish(True);progress.close()
    atomic(OUT/'results.json',result)
    if resume:atomic(attempt_folder/'results.json',result)
    return 0 if result['complete'] else 1


if __name__=='__main__':
    if sys.argv[1]!='worker':raise SystemExit('only admitted worker; use rtg_prepare')
    sys.exit(worker())
