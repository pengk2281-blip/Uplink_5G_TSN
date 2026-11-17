"""Single environment-only repair of preflight, within the original budgets.

No change to frozen method, inputs, tests or business entry. The initial
permission failure and logs remain immutable. Not a business-resume command.
"""
import time
ENTER=time.perf_counter()
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback
from r20_6g_tsn.research import kj1_td_vq_pair_v1 as D


def main():
    out=D.OUT;root=D.ROOT;p=D.read(out/'protocol.json')
    failure=D.read(out/'preflight_failure.json')
    D.require(failure['phase']=='tests' and not failure['business_launched'],'only pre-business test setup failure')
    D.require(not (out/'spec.json').exists() and not (out/'attempt_started.json').exists(),'no restart of business')
    D.require('PermissionError' in (out/'tests.stderr.log').read_text(errors='replace'),'specific environment failure missing')
    D.check_inputs(p)
    folder=out/'environment_recovery';folder.mkdir(exist_ok=False)
    tmp=folder/'tmp';tmp.mkdir()
    D.require(tmp.resolve().is_relative_to(root.resolve()),'temporary files must remain inside workspace')
    previous_upper=1.3818608
    D.atomic(folder/'registration.json',dict(reason='sandbox default temporary directory denied writes',
        authorization='same accepted execution task; bounded environment-only repair before any business',
        frozen_protocol_sha256=D.sha(out/'protocol.json'),source_sha256=D.sha(Path(__file__)),
        preserved_failure_sha256=D.sha(out/'preflight_failure.json'),
        original_test_log_sha256=D.sha(out/'tests.stderr.log'),
        prior_recorded_seconds=failure['new_recorded_seconds'],prior_conservative_seconds=previous_upper,
        environment_changes=dict(TMP=str(tmp),TEMP=str(tmp)),
        original_preflight_cap_seconds=180,original_whole_cap_seconds=24000,
        scientific_or_test_source_changes=False,budget_increase_seconds=0,one_attempt_only=True))
    deadline=ENTER+180-previous_upper;phase='tests'
    try:
        env=dict(os.environ,TMP=str(tmp),TEMP=str(tmp),PYTHONUTF8='1')
        commands=[('tests',[sys.executable,'-m','unittest','r20_6g_tsn.tests.test_kj1_td_vq_execution_v1','-v']),
            ('technical',[sys.executable,'-m',D.MODULE,'technical',str(deadline)])]
        for phase,cmd in commands:
            with (folder/(phase+'.stdout.log')).open('w',encoding='utf-8') as stdout, (folder/(phase+'.stderr.log')).open('w',encoding='utf-8') as stderr:
                result=subprocess.run(cmd,cwd=root,env=env,stdout=stdout,stderr=stderr,
                    timeout=max(.01,deadline-time.perf_counter()),creationflags=subprocess.CREATE_NO_WINDOW)
            D.require(result.returncode==0,phase+' failed; no business launch or further retry')
        D.check_inputs(p)
        D.atomic(out/'preflight_settlement.json',dict(status='PASS_AFTER_ENVIRONMENT_ONLY_REPAIR',
            new_recorded_seconds=failure['new_recorded_seconds']+time.perf_counter()-ENTER,
            new_conservative_seconds=previous_upper+time.perf_counter()-ENTER,
            technical_optimizer_updates=D.read(out/'technical.json')['technical_optimizer_updates'],
            cap=180,within_cap=time.perf_counter()<=deadline,old_failure_preserved=True))
        start=time.perf_counter();prelaunch=previous_upper+start-ENTER;prior=p['prior']
        spec=dict(module=D.MODULE,args=['worker'],whole_new_cap_seconds=24000,
            prelaunch_new_seconds=prelaunch,wall_cap_seconds=24000-prelaunch,
            cooperative_grace_seconds=180,journal_interval_seconds=1,aggregate_RSS_bytes=2*1024**3,
            billing_entry_perf=start,billing_entry_utc_ns=time.time_ns(),
            inherited_lower=prior['cumulative_charge_lower_seconds']+prelaunch,
            inherited_occupancy=prior['cumulative_conservative_occupancy_seconds']+prelaunch,
            inherited_evidence=str(out/'protocol.json'),inherited_evidence_sha256=D.sha(out/'protocol.json'),
            source_sha256=D.sha(root/'r20_6g_tsn/research/kj1_td_vq_pair_meter_v1.py'),
            parent_meter_source_sha256=D.sha(root/'r20_6g_tsn/research/kj1_durable_meter_v5.py'),
            progress_journal_source_sha256=D.sha(root/'r20_6g_tsn/research/kj1_progress_journal_v1.py'),
            launcher_sha256=D.sha(root/'r20_6g_tsn/tools/start_kj1_td_vq_pair_task.ps1'),
            wrapper_sha256=D.sha(root/'r20_6g_tsn/research/jf_r20_persistent_task_wrapper_v1.py'),
            engineering_recovery_registration_sha256=D.sha(folder/'registration.json'),
            workload=D.IDENTITY,business_endpoint_accesses=None)
        D.atomic(out/'spec.json',spec);D.atomic(out/'binding.json',dict(spec_sha256=D.sha(out/'spec.json')))
        from r20_6g_tsn.research.kj1_td_vq_pair_meter_v1 import validate_spec
        validate_spec(out,require_windowless=False)
        D.atomic(out/'admission.json',dict(status='READY_FOR_PERSISTENT_EXECUTION',
            protocol_sha256=D.sha(out/'protocol.json'),prelaunch_seconds=prelaunch,
            remaining_wall=spec['wall_cap_seconds'],new_total_cap=24000,
            environment_recovery_registration_sha256=D.sha(folder/'registration.json')))
        print(json.dumps(D.read(out/'admission.json')),flush=True)
    except BaseException:
        D.atomic(folder/'failure.json',dict(phase=phase,new_conservative_seconds=previous_upper+time.perf_counter()-ENTER,
            business_launched=False,traceback=traceback.format_exc(),no_further_automatic_retry=True))
        raise


if __name__=='__main__':main()
