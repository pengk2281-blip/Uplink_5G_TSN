"""One audited engineering recovery; exact frozen scientific worker, same cap."""
import time
ENTER=time.perf_counter()
import json,sys,ast
from pathlib import Path
from types import FunctionType
from r20_6g_tsn.research.kj1_durable_meter_v5 import read,atomic,sha
ROOT=Path(__file__).resolve().parents[2]
PARENT=ROOT/'r20_6g_tsn/artifacts/kj1_bc_root_alignment_v5_20261101'
OUT=PARENT/'engineering_recovery'
MODULE='r20_6g_tsn.research.kj1_bc_alignment_recovery_v5'
METER=ROOT/'r20_6g_tsn/research/kj1_bc_alignment_recovery_meter_v5.py'
DIAGNOSTIC=3.007093

def prepare():
    if (OUT/'protocol.json').exists():raise ValueError('no repeated recovery preparation')
    p=read(PARENT/'protocol.json');prior=read(PARENT/'settlement.json')
    if not prior['final'] or prior['target_return_code'] is None:raise ValueError('old process not settled')
    from r20_6g_tsn.research.kj1_bc_alignment_recovery_meter_v5 import process_alive,validate_spec
    if any(process_alive(prior[k]) for k in ('target_pid','supervisor_pid')):raise ValueError('old process remains')
    for path,digest in p['inputs'].items():
        if sha(ROOT/path)!=digest:raise ValueError('original scientific input changed '+path)
    for name in ('kj1_bc_alignment_recovery_v5.py','kj1_bc_alignment_recovery_meter_v5.py'):
        path=ROOT/'r20_6g_tsn/research'/name;ast.parse(path.read_text('utf-8'))
        p['inputs'][path.relative_to(ROOT).as_posix()]=sha(path)
    for path in (PARENT/'ENGINEERING_STOP.md',PARENT/'settlement.json',PARENT/'sharing_reproduction.json',PARENT/'sharing_closed_handle.json',ROOT/'r20_6g_tsn/tools/start_kj1_bc_alignment_recovery_v5.ps1'):
        p['inputs'][path.relative_to(ROOT).as_posix()]=sha(path)
    p.update(engineering_attempt=2,original_protocol_sha256=sha(PARENT/'protocol.json'),
        stopped_attempt_seconds=prior['whole_new_spent_seconds'],poststop_diagnostic_seconds=DIAGNOSTIC,
        live_monitor='append journals only; no open atomic-replacement destinations',
        scientific_worker_unchanged=True,automatic_retry=False)
    atomic(OUT/'protocol.json',p)
    start=time.perf_counter();prepare_seconds=start-ENTER
    pre=prior['whole_new_spent_seconds']+DIAGNOSTIC+prepare_seconds
    spec=dict(module=MODULE,args=['worker'],whole_new_cap_seconds=1800,prelaunch_new_seconds=pre,
        wall_cap_seconds=1800-pre,cooperative_grace_seconds=180,journal_interval_seconds=1,
        aggregate_RSS_bytes=2*1024**3,billing_entry_perf=start,billing_entry_utc_ns=time.time_ns(),
        inherited_lower=prior['cumulative_charge_lower_seconds']+DIAGNOSTIC+prepare_seconds,
        inherited_occupancy=prior['cumulative_conservative_occupancy_seconds']+DIAGNOSTIC+prepare_seconds,
        inherited_evidence=str(OUT/'protocol.json'),inherited_evidence_sha256=sha(OUT/'protocol.json'),
        source_sha256=sha(METER),parent_meter_source_sha256=sha(ROOT/'r20_6g_tsn/research/kj1_durable_meter_v5.py'),
        progress_journal_source_sha256=sha(ROOT/'r20_6g_tsn/research/kj1_progress_journal_v1.py'))
    atomic(OUT/'spec.json',spec);atomic(OUT/'binding.json',dict(spec_sha256=sha(OUT/'spec.json')))
    validate_spec(OUT)
    print(json.dumps(dict(ready=True,total_cap=1800,already_charged_seconds=pre,remaining_cap_seconds=1800-pre)))

def worker():
    from r20_6g_tsn.research import kj1_bc_alignment_probe_v5 as frozen
    env=dict(frozen.worker.__globals__);env['OUT']=OUT
    bound=FunctionType(frozen.worker.__code__,env,'worker',frozen.worker.__defaults__)
    return bound()

if __name__=='__main__':
    if sys.argv[1]=='prepare':prepare()
    elif sys.argv[1]=='worker':sys.exit(worker())
    else:raise SystemExit('no resume or implicit rerun')
