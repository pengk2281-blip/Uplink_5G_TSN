"""Preparation fix only: cache each compressed input once; no audit rerun."""
import numpy as np


NAMES = ('dx', 'dm', 'dt', 'dw')


def cached_inputs(archive):
    values = {name: archive[name] for name in NAMES}
    for value in values.values():
        value.setflags(write=False)
    return values


def fixture_checks():
    class CountedArchive:
        def __init__(self):
            self.calls = {k: 0 for k in NAMES}
            self.arrays = dict(dx=np.zeros((3, 9, 27)), dm=np.ones((3, 9), bool),
                               dt=np.arange(3), dw=np.ones(3))

        def __getitem__(self, key):
            self.calls[key] += 1
            return self.arrays[key].copy()

    archive = CountedArchive()
    cached = cached_inputs(archive)
    for i in range(3):
        assert np.array_equal(cached['dx'][i], archive.arrays['dx'][i])
        assert np.array_equal(cached['dm'][i], archive.arrays['dm'][i])
        assert cached['dt'][i] == archive.arrays['dt'][i] and cached['dw'][i] == archive.arrays['dw'][i]
    assert all(n == 1 for n in archive.calls.values())
    assert all(not a.flags.writeable for a in cached.values())
    return dict(passed=True, compressed_array_fetches=archive.calls,
                actual_archived_arrays_read=0, actual_audit_rerun=False,
                integration_status='helper prepared; frozen failed run.py remains unchanged')
