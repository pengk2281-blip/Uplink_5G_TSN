import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from .common import *


def freeze(tests):
    assert not OUT.exists(), 'One attempt only; no overwrite or restart.'
    old = read(PREVIOUS / 'entry.json'); manifest = read(PREVIOUS / 'evidence_manifest.json')
    bound = {**old['bindings'], **manifest['files']}; external = dict(old['external'])
    own = list(Path(__file__).parent.glob('*.py')) + [CONFIG, PROTOCOL, PLAN,
        PREVIOUS / 'entry.json', PREVIOUS / 'evidence_manifest.json']
    for p in own: bound[p.relative_to(REPO).as_posix()] = sha(p)
    for name, module in list(sys.modules.items()):
        p = getattr(module, '__file__', None)
        if p and name.startswith('numpy') and Path(p).is_file(): external[str(Path(p).resolve())] = sha(Path(p))
    external[str(Path(sys.executable).resolve())] = sha(Path(sys.executable))
    assert not [p for p, h in bound.items() if sha(REPO / p) != h]
    assert not [p for p, h in external.items() if sha(Path(p)) != h]
    assert read(PREVIOUS / 'decision.json')['next_action'] == 'stop_at_first_gate_no_further_scaling_or_solver_retry'
    write('entry.json', dict(bindings=bound, external=external, config=read(CONFIG),
        utc=datetime.now(timezone.utc).isoformat(), user_authorization='按建议执行',
        frozen_before_sample_gradient_execution=True, scientific_attempts=1,
        historical_exceptions=old['historical_exceptions'], repair_reopened=False,
        training_permission=False, original_G8=False, G8_claims_closure=True))
    write('design_checks.json', tests)


def verify():
    bindings(); m = read(OUT / 'evidence_manifest.json')
    bad = [p for p, h in m['files'].items() if sha(REPO / p) != h]; assert not bad, bad
    assert read(OUT / 'completion.json')['sealed'] and read(OUT / 'review.json')['passed']
    print(dict(read_only=True, mismatches=[], local_diagnosis_closed=True,
               repair_reopened=False, training_permission=False, original_G8=False))


def main():
    if '--verify' in sys.argv: verify(); return
    assert not OUT.exists(), 'Do not retry this audit.'
    from .test_checks import checks
    freeze(checks()); start = time.monotonic(); c = read(CONFIG); results = []; expected = []
    for variant in c['variants']:
        for seed in c['seeds']: expected.append(f'{variant}_seed{seed}_cp0')
    try:
        for cell in expected:
            remaining = c['execution_seconds'] - (time.monotonic() - start)
            assert remaining > 1., 'Global time limit exhausted'
            limit = min(c['seconds_per_cell'], remaining)
            flags = subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0
            command = [sys.executable, '-m', 'r20_6g_tsn.research.mainline_sample_guidance_v1.worker',
                       cell, str(time.monotonic() + limit - .5)]
            begun = time.monotonic()
            try:
                a = subprocess.run(command, cwd=REPO, capture_output=True, text=True, encoding='utf-8',
                                   timeout=limit, creationflags=flags)
            except subprocess.TimeoutExpired:
                write(f'logs/{cell}.json', dict(hard_timeout=True, no_retry=True,
                      seconds=time.monotonic()-begun)); raise
            write(f'logs/{cell}.json', dict(returncode=a.returncode, stdout=a.stdout, stderr=a.stderr,
                  seconds=time.monotonic()-begun))
            assert a.returncode == 0, (cell, a.stderr)
            result = read(OUT / f'cells/{cell}.json'); results.append(result)
            assert sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file()) < c['output_bytes_limit']
            print(a.stdout.strip(), flush=True)
        bindings()
        assert len(results) == 9 and sum(r['pairs'] for r in results) == 26964
        assert sum(r['sample_occurrences'] for r in results) == 2304
        assert sum(r['analytic_teacher_states'] for r in results) == c['expected_analytic_teacher_states']
        assert sum(r['analytic_own_states'] for r in results) == c['expected_analytic_own_states']
        assert sum(r['analytic_candidate_embeddings'] for r in results) == c['expected_analytic_candidate_embeddings']
        write('execution_complete.json', dict(complete=True, cells_completed=9, pair_rows=26964,
            sample_occurrences=2304, contribution_entries=26964*256,
            analytic_teacher_states=23040, analytic_own_states=768, analytic_candidate_embeddings=214272,
            seconds=time.monotonic()-start, policy_module_calls=0, autograd_calls=0, solver_calls=0,
            environment_replays=0, exact_O_calls=0, optimizer_step_calls=0, parameter_updates=0,
            checkpoint_saves=0, certification_semantic_reads=0, scientific_attempts=1, retries=0,
            repair_reopened=False, training_permission=False, original_G8=False))
    except Exception as ex:
        write('execution_failure.json', dict(error=repr(ex), cells_completed=len(results),
            remaining_cells=expected[len(results):], stopped=True, no_retry=True,
            seconds=time.monotonic()-start, training_permission=False, original_G8=False))
        raise


if __name__ == '__main__': main()
