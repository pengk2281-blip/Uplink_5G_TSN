"""Single-stat output accounting, tolerant only of vanished pathnames.

This remains the original sampled directory-size check, not an atomic snapshot
or a claim about instantaneous cross-process storage. Live .tmp files count.
"""
import os
from pathlib import Path
import stat


def output_size_bytes(folder):
    total = 0
    for path in folder.rglob('*'):
        try:
            info = path.stat()
        except FileNotFoundError:
            # A concurrent atomic rename removed this enumerated pathname.
            continue
        if stat.S_ISREG(info.st_mode):
            total += info.st_size
    return total


class _ListedFolder:
    def __init__(self, paths):
        self.paths = paths

    def rglob(self, pattern):
        assert pattern == '*'
        return iter(self.paths)


class _RenameBeforeStat:
    """Real os.replace at a controlled point; no timing-dependent stress loop."""
    def __init__(self, temporary, target):
        self.temporary, self.target = temporary, target
        self.stat_calls = self.is_file_calls = 0

    def is_file(self):
        self.is_file_calls += 1
        return self.temporary.is_file()

    def stat(self):
        self.stat_calls += 1
        os.replace(self.temporary, self.target)
        return self.temporary.stat()


class _Fault:
    def __init__(self, error):
        self.error = error
        self.calls = 0

    def stat(self):
        self.calls += 1
        raise self.error


class _Once:
    def __init__(self, path):
        self.path, self.calls = path, 0

    def stat(self):
        self.calls += 1
        return self.path.stat()

    def is_file(self):
        raise AssertionError('pre-check reintroduced the race')


def validate_scan(folder, guard):
    """Bounded filesystem fixture only; no business, model, or trajectory."""
    guard()
    folder = Path(folder)
    folder.mkdir(exist_ok=False)
    stable = folder/'stable'
    stable.mkdir()
    (stable/'nested').mkdir()
    (stable/'a.bin').write_bytes(b'a'*7)
    (stable/'live.json.tmp').write_bytes(b'b'*13)
    (stable/'nested'/'b.bin').write_bytes(b'c'*11)
    legacy = sum(f.stat().st_size for f in stable.rglob('*') if f.is_file())
    current = output_size_bytes(stable)
    assert legacy == current == 31
    assert not (current > 31) and current > 30  # Original strict > cap comparison.
    counted = [_Once(stable/'a.bin'), _Once(stable/'nested')]
    assert output_size_bytes(_ListedFolder(counted)) == 7
    assert [x.calls for x in counted] == [1, 1]

    races = []
    for mode in ('legacy', 'single_stat'):
        guard()
        case = folder/mode
        case.mkdir()
        temporary, target = case/'fees_latest.json.tmp', case/'fees_latest.json'
        target.write_bytes(b'old')
        temporary.write_bytes(b'replacement')
        path = _RenameBeforeStat(temporary, target)
        listed = _ListedFolder([path, target])
        if mode == 'legacy':
            try:
                sum(f.stat().st_size for f in listed.rglob('*') if f.is_file())
            except FileNotFoundError:
                failed = True
            else:
                failed = False
            assert failed and path.is_file_calls == path.stat_calls == 1
            value = None
        else:
            value = output_size_bytes(listed)
            assert value == len(b'replacement') and path.stat_calls == 1 and path.is_file_calls == 0
        assert target.read_bytes() == b'replacement' and not temporary.exists()
        races.append(dict(mode=mode,real_atomic_replace=True,stat_calls=path.stat_calls,
                          is_file_calls=path.is_file_calls,result_bytes=value,
                          expected_legacy_FileNotFound=(mode == 'legacy')))

    vanished = _Fault(FileNotFoundError('enumerated path vanished'))
    assert output_size_bytes(_ListedFolder([vanished])) == 0 and vanished.calls == 1
    propagated = []
    for error in (PermissionError('denied'), OSError(5, 'IO failure')):
        fault = _Fault(error)
        try:
            output_size_bytes(_ListedFolder([fault]))
        except OSError as observed:
            assert observed is error and fault.calls == 1
            propagated.append(type(error).__name__)
        else:
            raise AssertionError('non-FileNotFound exception swallowed')
    guard()
    return dict(status='PASS',stable_legacy_and_new_bytes=31,live_tmp_counted=True,
        regular_files_only=True,one_stat_per_path=True,strict_greater_than_cap_preserved=True,
        controlled_interleavings=races,vanished_path_only_ignored=True,
        nonmissing_errors_propagated=propagated,business_trajectories=0,model_loaded=False,
        timing_scope='controlled real rename; no throughput measurement or stress-run claim')
