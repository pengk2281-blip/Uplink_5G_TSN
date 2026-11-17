"""Data-free timeout preparation; no real audit or learner is launched."""
from time import monotonic
import os
import subprocess


def check_deadline(deadline, clock=monotonic):
    if clock() >= deadline:
        raise TimeoutError('fixed audit deadline reached')


def bounded_child(argv, seconds, runner=subprocess.run):
    # Future integration must use a separate, pre-bound entry. No retry here.
    options = dict(timeout=seconds, check=True, capture_output=True, text=True)
    if os.name == 'nt':
        options['creationflags'] = subprocess.CREATE_NO_WINDOW
    return runner(argv, **options)


def fixture_checks():
    check_deadline(2., clock=lambda: 1.)
    stopped = False
    try:
        check_deadline(2., clock=lambda: 2.)
    except TimeoutError:
        stopped = True
    assert stopped
    calls = []

    def fake_child(argv, **options):
        calls.append((argv, options))
        raise subprocess.TimeoutExpired(argv, options['timeout'])

    try:
        bounded_child(['fixture-only'], 1., runner=fake_child)
    except subprocess.TimeoutExpired:
        pass
    assert len(calls) == 1 and calls[0][1]['timeout'] == 1.
    return dict(passed=True, checks=3, actual_child_processes=0, automatic_retry=False,
                integration_status='prepared timeout helpers; failed original run not modified or relaunched')
