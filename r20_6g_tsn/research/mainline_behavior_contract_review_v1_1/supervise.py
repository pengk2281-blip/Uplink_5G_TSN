import argparse
import os
from pathlib import Path
import subprocess
import sys
from time import monotonic
from .common import ROOT, OLD, OUT, CONFIG, PROTO, read, sha, write, checked_bindings


def bounded(argv, seconds, logname):
    out = OUT / (logname + '.out.log')
    err = OUT / (logname + '.err.log')
    out.parent.mkdir(parents=True, exist_ok=True)
    begin = monotonic()
    timed_out = False
    with out.open('xb') as stdout, err.open('xb') as stderr:
        options = dict(cwd=str(ROOT), stdout=stdout, stderr=stderr)
        if os.name == 'nt':
            options['creationflags'] = subprocess.CREATE_NO_WINDOW
        process = subprocess.Popen(argv, **options)
        try:
            code = process.wait(timeout=max(.001, seconds - (monotonic() - begin)))
        except subprocess.TimeoutExpired:
            timed_out = True
            process.kill()
            code = process.wait(timeout=5)
    return dict(seconds=monotonic() - begin, timed_out=timed_out, exit_code=code,
                budget_seconds=seconds, killed_process_only_if_own_timeout=True,
                stdout=out.relative_to(ROOT).as_posix(), stderr=err.relative_to(ROOT).as_posix())


def preflight():
    begin = monotonic()
    from ..mainline_behavior_contract_review_20261008.checks import main as cases
    from ..mainline_behavior_contract_review_20261008.prepared_reader import fixture_checks
    report = dict(metric_semantics=cases(), cached_inputs=fixture_checks())
    # The only real test child sleeps, and has no project/data/policy imports.
    q = bounded([sys.executable, '-c', 'import time; time.sleep(5)'], .2, 'design_timeout')
    assert q['timed_out'] and q['exit_code'] != 0
    assert q['seconds'] < read(CONFIG)['design_check_seconds']
    report.update(hard_timeout=q, actual_design_children=1, no_scientific_children=True, seconds=monotonic() - begin)
    assert report['seconds'] < read(CONFIG)['design_check_seconds']
    write('design_checks.json', report)


def main(phase):
    cfg = read(CONFIG)
    if phase == 'execute':
        preparation_start = monotonic()
        if (OUT / 'entry.json').exists():
            raise FileExistsError('preserve the single continuation attempt')
        parent = OLD / 'delivery_manifest.json'
        bindings = dict(read(parent)['bindings'])
        bindings[parent.relative_to(ROOT).as_posix()] = sha(parent)
        files = [CONFIG, PROTO, *Path(__file__).parent.glob('*.py')]
        bindings.update({p.relative_to(ROOT).as_posix(): sha(p) for p in files})
        checked_bindings(bindings, monotonic() + cfg['execution_seconds'])
        write('entry.json', dict(config=cfg, bindings=bindings, old_failure_preserved=True,
                                 inherited_cell_sha={p.relative_to(ROOT).as_posix(): sha(p) for folder in ('cells', 'states') for p in (OLD / folder).glob('*')},
                                 training_permission=False, authorized_bounded_continuation=True))
        preparation_seconds = monotonic() - preparation_start
        preflight()
        remaining = cfg['execution_seconds'] - preparation_seconds
        assert remaining > 0
        result = bounded([sys.executable, '-m', 'r20_6g_tsn.research.mainline_behavior_contract_review_v1_1.run'], remaining, 'execution')
        result.update(preparation_seconds=preparation_seconds, cumulative_execution_seconds=preparation_seconds + result['seconds'],
                      registered_execution_budget=cfg['execution_seconds'], design_checks_separately_timed=True)
        assert result['timed_out'] or result['cumulative_execution_seconds'] <= cfg['execution_seconds']
    else:
        prior = read(OUT / 'execution_supervision.json')
        assert not prior['timed_out'] and prior['exit_code'] == 0
        assert not (OUT / 'review_supervision.json').exists()
        result = bounded([sys.executable, '-m', 'r20_6g_tsn.research.mainline_behavior_contract_review_v1_1.review'], cfg['review_seconds'], 'review')
    write(('execution' if phase == 'execute' else 'review') + '_supervision.json', result)
    print(phase, result, flush=True)
    if result['timed_out'] or result['exit_code'] != 0:
        raise SystemExit(1)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('phase', choices=['execute', 'review']); main(p.parse_args().phase)
