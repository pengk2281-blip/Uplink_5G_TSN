import os
import sys
import subprocess
import time
from datetime import datetime, timezone
from importlib.metadata import version
from .common import *


def freeze(tests):
    if OUT.exists():
        raise FileExistsError('Scientific attempt already started: no overwrite/retry')
    old=read(PREVIOUS/'entry.json');seal=read(PREVIOUS/'evidence_manifest.json')
    bindings={**old['bindings'],**seal['files']};external=dict(old['external'])
    files=list(Path(__file__).parent.glob('*.py'))+[CONFIG,PROTOCOL,PREVIOUS/'entry.json',PREVIOUS/'evidence_manifest.json',
        ROOT/'docs/MAINLINE_EVIDENCE_COMPLETION_NEXT_STEP_20261008.md',
        ROOT/'artifacts/mainline_feasibility_scale_audit_v1/audit.json',
        ROOT/'artifacts/mainline_feasibility_scale_audit_v1/evidence_manifest.json']
    for path in files:
        bindings[path.relative_to(REPO).as_posix()]=sha(path)
    # Bind the actually imported numeric/solver runtime, including HiGHS native core.
    for name,module in list(sys.modules.items()):
        path=getattr(module,'__file__',None)
        if path and name.startswith(('scipy','numpy')) and Path(path).is_file():
            external[str(Path(path).resolve())]=sha(Path(path))
    external[str(Path(sys.executable).resolve())]=sha(Path(sys.executable))
    assert not [p for p,h in bindings.items() if sha(REPO/p)!=h]
    assert not [p for p,h in external.items() if sha(Path(p))!=h]
    assert read(PREVIOUS/'review.json')['passed'] and read(PREVIOUS/'completion.json')['complete']
    write('entry.json',dict(bindings=bindings,external=external,config=read(CONFIG),
        utc=datetime.now(timezone.utc).isoformat(),user_authorization='按顺序推进',
        scientific_attempts=1,frozen_before_new_research_results=True,
        versions={k:version(k) for k in ('numpy','scipy')},
        historical_exceptions=old['historical_exceptions'],training_permission=False,original_G8=False))
    write('design_checks.json',tests)


def verify():
    check_bindings();m=read(OUT/'evidence_manifest.json')
    bad=[p for p,h in m['files'].items() if sha(REPO/p)!=h];assert not bad,bad
    assert read(OUT/'review.json')['passed'] and read(OUT/'completion.json')['sealed']
    print(dict(read_only=True,independent_review_passed=True,
        first_gate_passed=read(OUT/'completion.json')['first_gate_passed'],
        training_permission=False,original_G8=False,mismatches=[]))


def main():
    if '--verify' in sys.argv:
        verify();return
    if OUT.exists():
        raise FileExistsError('Do not restart this experiment')
    from .test_checks import checks
    tests=checks();freeze(tests);start=time.monotonic();config=read(CONFIG)
    results=[];expected=[];counts=dict(primal_LP_calls=0,dual_LP_calls=0,worker_processes=0)
    try:
        for variant in config['variants']:
            for seed in config['seeds']:
                for cp in config['checkpoints']:
                    cell=f'{variant}_seed{seed}_cp{cp}';expected.append(cell)
        for cell in expected:
            remaining=config['execution_seconds']-(time.monotonic()-start)
            if remaining<=1:
                break
            limit=min(config['seconds_per_cell'],remaining)
            command=[sys.executable,'-m','r20_6g_tsn.research.mainline_repair_feasibility_v1_1.worker',cell,
                     str(time.monotonic()+limit-.5)]
            flags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0
            counts['worker_processes']+=1;worker_start=time.monotonic()
            try:
                answer=subprocess.run(command,cwd=REPO,capture_output=True,text=True,encoding='utf-8',
                    timeout=limit,creationflags=flags,check=False)
                write(f'logs/{cell}.json',dict(returncode=answer.returncode,stdout=answer.stdout,stderr=answer.stderr,
                    wall_seconds=time.monotonic()-worker_start))
                path=OUT/f'cells/{cell}.json'
                if answer.returncode==0 and path.exists():
                    result=read(path);counts['primal_LP_calls']+=result['primal_LP_calls']
                    counts['dual_LP_calls']+=result['dual_LP_calls'];results.append(result)
                else:
                    write(f'blocked/{cell}.json',dict(cell=cell,reason='worker_error',complete=False,
                        classification='blocked_worker_error',seconds=time.monotonic()-worker_start,
                        no_retry=True,scientific_infeasibility_proved=False))
                print(answer.stdout.strip() or f'{cell}: blocked worker error',flush=True)
            except subprocess.TimeoutExpired as ex:
                def content(v):
                    return v.decode('utf-8',errors='replace') if isinstance(v,bytes) else (v or '')
                write(f'logs/{cell}.json',dict(hard_timeout=True,stdout=content(ex.stdout),stderr=content(ex.stderr),
                    wall_seconds=time.monotonic()-worker_start))
                write(f'blocked/{cell}.json',dict(cell=cell,reason='hard_timeout',complete=False,
                    classification='blocked_hard_timeout',no_retry=True,scientific_infeasibility_proved=False))
                print(cell,'blocked hard timeout; no retry',flush=True)
        assert counts['primal_LP_calls']<=config['maximum_primal_LP_calls']
        assert counts['dual_LP_calls']<=config['maximum_conditional_dual_LP_calls']
        assert sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file())<config['output_bytes_limit']
        check_bindings();complete=len(results)==config['expected_cells']
        states={}
        for r in results:
            states[r['classification']]=states.get(r['classification'],0)+1
        write('execution_complete.json',dict(complete=complete,cells_completed=len(results),expected_cells=18,
            pair_rows=sum(r['pairs'] for r in results),classifications=states,seconds=time.monotonic()-start,
            missing_cells=[c for c in expected if c not in {r['cell'] for r in results}],**counts,
            LP_call_counts_complete=complete,
            unresolved_worker_LP_counts=[c for c in expected if (OUT/f'blocked/{c}.json').exists()],
            new_policy_forwards=0,new_autograd_calls=0,environment_replays=0,exact_O_calls=0,
            optimizer_step_calls=0,Learner_update_calls=0,checkpoint_saves=0,certification_numeric_reads=0,
            preliminary_first_gate_passed=complete and all(r['classification']=='numerically_feasible_positive_rho' for r in results),
            second_gate_executed=False,training_permission=False,original_G8=False))
    except Exception as ex:
        write('execution_failure.json',dict(error=repr(ex),complete=False,seconds=time.monotonic()-start,
            stopped=True,no_retry=True,training_permission=False,original_G8=False))
        raise


if __name__=='__main__':
    main()
