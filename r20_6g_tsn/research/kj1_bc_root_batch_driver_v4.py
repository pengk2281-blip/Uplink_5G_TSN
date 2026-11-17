"""One cold-batch engineering refinement; inherits original cumulative1200 cap."""
import time
ENTER=time.perf_counter()
import json,os,sys,traceback
from pathlib import Path
from r20_6g_tsn.research.kj1_durable_meter_v5 import read,atomic,sha
ROOT=Path(__file__).resolve().parents[2]
PARENT=ROOT/'r20_6g_tsn/artifacts/kj1_bc_rank_fix_v3_20261101'
OUT=PARENT/'engineering_batch_v4'
MODULE='r20_6g_tsn.research.kj1_bc_root_batch_driver_v4'
METER=ROOT/'r20_6g_tsn/research/kj1_bc_root_batch_meter_v4.py'
def require(test,message):
    if not test:raise ValueError(message)
def prepare():
    require(not (OUT/'protocol.json').exists(),'no replacement or retry')
    previous=read(PARENT/'protocol.json')
    for path,digest in previous['inputs'].items():require(sha(ROOT/path)==digest,'prior frozen dependency changed '+path)
    carry=json.loads((PARENT/'refinement_cost_carry.json').read_text('utf-8-sig'))
    files=[OUT/'PLAN.md',PARENT/'protocol.json',PARENT/'refinement_cost_carry.json',PARENT/'root_cache_validation.json']
    for path in previous['inputs']:files.append(ROOT/path)
    files+=list((ROOT/'r20_6g_tsn/research').glob('*.py'))
    files.append(ROOT/'r20_6g_tsn/tools/start_kj1_bc_root_batch_task_v4.ps1')
    protocol=dict(id='KJ1_ROOT_CACHE_BATCH_REFINEMENT_V4_20261101',
        inputs={p.relative_to(ROOT).as_posix():sha(p) for p in files},
        fixtures=previous['fixtures'],learning=previous['learning'],seed=previous['seed'],limits=previous['limits'],
        parent_identity=previous['id'],carry=carry,whole_cap_seconds=1200,subphase_cap_seconds=360,
        closeout_seconds=180,technical_steps_per_fixture=12,optimizer_updates=0,full_business_comparison=False,
        original_constraints=previous['original_constraints'],unknown_thresholds=previous['unknown_thresholds'])
    atomic(OUT/'protocol.json',protocol)
    frozen=OUT/'frozen_sources';frozen.mkdir()
    for name in ('kj1_bc_root_batch_driver_v4.py','kj1_bc_root_batch_meter_v4.py','kj1_bc_root_batch_cache_v4.py','kj1_bc_root_batch_cache_probe_v4.py'):
        (frozen/name).write_bytes((ROOT/'r20_6g_tsn/research'/name).read_bytes())
    start=time.perf_counter();prepare_seconds=start-ENTER
    pre=carry['cumulative_accounted_before_refinement_seconds']+prepare_seconds
    require(pre+360<=1200,'refinement exceeds original cumulative cap')
    spec=dict(module=MODULE,args=['worker'],whole_new_cap_seconds=1200,prelaunch_new_seconds=pre,
        wall_cap_seconds=360,cooperative_grace_seconds=180,journal_interval_seconds=1,
        aggregate_RSS_bytes=2*1024**3,billing_entry_perf=start,billing_entry_utc_ns=time.time_ns(),
        inherited_lower=carry['project_lower_before_refinement_seconds']+prepare_seconds,
        inherited_occupancy=carry['project_conservative_before_refinement_seconds']+prepare_seconds,
        inherited_evidence=str(OUT/'protocol.json'),inherited_evidence_sha256=sha(OUT/'protocol.json'),
        source_sha256=sha(METER),parent_meter_source_sha256=sha(ROOT/'r20_6g_tsn/research/kj1_durable_meter_v5.py'),
        progress_journal_source_sha256=sha(ROOT/'r20_6g_tsn/research/kj1_progress_journal_v1.py'))
    atomic(OUT/'spec.json',spec);atomic(OUT/'binding.json',dict(spec_sha256=sha(OUT/'spec.json')))
    from r20_6g_tsn.research.kj1_bc_root_batch_meter_v4 import validate_spec
    validate_spec(OUT)
    print(json.dumps(dict(ready=True,prior_and_prepare_seconds=pre,new_subphase_seconds=360,total_cap=1200)))
def worker():
    from r20_6g_tsn.research.kj1_progress_journal_v1 import AppendProgress
    p=read(OUT/'protocol.json');spec=read(OUT/'spec.json');journal=AppendProgress(OUT/'progress.jsonl')
    deadline=spec['billing_entry_perf']+spec['wall_cap_seconds']-180;last_io=0.
    def guard():
        nonlocal last_io
        now=time.perf_counter()
        if now>=deadline:raise TimeoutError('fixed engineering subphase active limit')
        if now-last_io>=.1:
            last_io=now
            if (OUT/'STOP_REQUEST.json').exists():raise TimeoutError('supervisor stop request')
    def publish(stage,**fields):journal.publish(dict(stage=stage,optimizer_updates=0,**fields))
    result={}
    try:
        atomic(OUT/'worker_started.json',dict(pid=os.getpid()))
        for path,digest in p['inputs'].items():guard();require(sha(ROOT/path)==digest,'changed input '+path)
        from r20_6g_tsn.research import kj1_td_vq_pair_v1 as P
        P.configure()
        from r20_6g_tsn.research import kj1_bc_root_batch_cache_probe_v4 as E
        result=E.run(p,OUT,guard,publish)
        result.update(status='COMPLETE_BOUNDED_ENGINEERING',full_business_comparison=False)
    except BaseException:
        result.update(status='INCOMPLETE_STOPPED',traceback=traceback.format_exc(),automatic_resume=False)
        atomic(OUT/'failure.json',result)
    finally:
        result.update(optimizer_updates=0,scientific_optimizer_updates=0,technical_optimizer_updates=0,
            PPO_updates=0,new_complete_business_trajectories=0,denominator_contract=11500,old_stops_preserved=True)
        atomic(OUT/'results.json',result);publish(result['status']);journal.close()
    return 0 if result['status']=='COMPLETE_BOUNDED_ENGINEERING' else 1
if __name__=='__main__':
    if sys.argv[1]=='prepare':prepare()
    elif sys.argv[1]=='worker':sys.exit(worker())
    else:raise SystemExit('no implicit execution or resume')
