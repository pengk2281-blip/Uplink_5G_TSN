"""Versioned, explicit test-only successors. Historical receipts stay byte exact."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WORKSPACE = ROOT / 'r20_6g_tsn'
PACK = WORKSPACE / 'artifacts/stage7'
ALLOWED = ('tests/test_parameter_contract.py', 'verification/fdrs_semantics.py')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n', encoding='utf-8', newline='\n')


def snapshot():
    target = PACK/'entry/manifest.json'
    if target.exists():
        raise ValueError('entry snapshot already exists; never overwrite')
    status = json.loads((WORKSPACE/'docs/execution_20260930/stage_status.json').read_text(encoding='utf-8'))
    paths = set(ALLOWED)
    receipts = {}
    for gate in ('G1', 'G2', 'G3', 'G4', 'G5', 'G6'):
        record = status['gates'][gate]
        path = WORKSPACE/record['evidence_path']
        receipt = json.loads(path.read_text(encoding='utf-8'))
        paths.add(record['evidence_path'])
        paths.update(receipt['input_hashes'])
        receipts[gate] = dict(record)
    # Include optional numerical runtimes and everything bound by G6 entry.
    prior = json.loads((WORKSPACE/'artifacts/stage6/entry/manifest.json').read_text(encoding='utf-8'))
    paths.update(prior['protected_inputs'])
    files = {}
    for relative in sorted(paths):
        source = WORKSPACE/relative
        destination = PACK/'entry/files'/relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(source.read_bytes())
        files[relative] = {'sha256': sha(source), 'snapshot_path': 'files/'+relative}
    write(target, {'gates': receipts, 'files': files, 'stage_status': status,
                   'allowed_current_test_successors': list(ALLOWED)})


def successor_binding(relative, original_hash):
    """Accept only a declared test successor AND preserve its exact predecessor."""
    record_path = PACK/'test_fixture_revision.json'
    if relative not in ALLOWED or not record_path.exists():
        return False
    try:
        record = json.loads(record_path.read_text(encoding='utf-8'))['files'][relative]
        archived = PACK/'entry/files'/relative
        return (record['old_sha256'] == original_hash == sha(archived)
                and record['new_sha256'] == sha(WORKSPACE/relative))
    except (KeyError, OSError, ValueError):
        return False


def record_revision():
    manifest = json.loads((PACK/'entry/manifest.json').read_text(encoding='utf-8'))
    write(PACK/'test_fixture_revision.json', {
        'id': 'G7-EXPLICIT-FIXTURE-v1',
        'authorization': 'Stage7 request explicitly requires test fixture isolation and ordinary discovery.',
        'scope': 'Two test/evidence files only; no model, policy, reward, weights or production gate rule changed.',
        'files': {p: {'old_sha256': manifest['files'][p]['sha256'],
                      'new_sha256': sha(WORKSPACE/p)} for p in ALLOWED},
        'historical_receipts_overwritten': False,
        'interpretation': 'prior integrity distinguishes exact bytes from explicitly certified current test successors'})


def protection_review():
    manifest = json.loads((PACK/'entry/manifest.json').read_text(encoding='utf-8'))
    raw = {p: sha(WORKSPACE/p) == r['sha256'] for p, r in manifest['files'].items()}
    archives = {p: sha(PACK/'entry'/r['snapshot_path']) == r['sha256'] for p, r in manifest['files'].items()}
    valid = {p: unchanged or successor_binding(p, manifest['files'][p]['sha256']) for p, unchanged in raw.items()}
    return {'passed': all(valid.values()) and all(archives.values()),
            'current_exact_bytes': raw, 'historical_exact_bytes': archives,
            'accepted_current_versions': valid, 'changed_live_files': [p for p, ok in raw.items() if not ok]}


def recertify():
    """Successor input bindings, not an assertion that old byte hashes changed."""
    review = protection_review()
    if not review['passed']:
        raise ValueError('unexpected protected input modification')
    manifest = json.loads((PACK/'entry/manifest.json').read_text(encoding='utf-8'))
    status = json.loads((WORKSPACE/'docs/execution_20260930/stage_status.json').read_text(encoding='utf-8'))
    for gate, old in manifest['gates'].items():
        original = WORKSPACE/old['evidence_path']
        receipt = json.loads(original.read_text(encoding='utf-8'))
        changed = [p for p, h in receipt['input_hashes'].items() if sha(WORKSPACE/p) != h]
        if not changed:
            continue
        if any(not successor_binding(p, receipt['input_hashes'][p]) for p in changed):
            raise ValueError('non-test change to '+gate)
        receipt['input_hashes'].update({p: sha(WORKSPACE/p) for p in changed})
        receipt['input_hashes']['artifacts/stage7/test_fixture_revision.json'] = sha(PACK/'test_fixture_revision.json')
        receipt['input_hashes']['verification/stage7_integrity.py'] = sha(Path(__file__))
        receipt['test_fixture_successor'] = {'original_receipt': old, 'changed_inputs': changed,
            'reason': 'Same negative assertion with explicit stages argument; historical bytes preserved.',
            'regression_evidence': 'artifacts/stage7/G7_review.json (separate current-suite certification)'}
        target = PACK/'recertification'/(gate+'_review.json')
        write(target, receipt)
        status['gates'][gate].update(status='passed', evidence_path=target.relative_to(WORKSPACE).as_posix(), evidence_sha256=sha(target))
    write(WORKSPACE/'docs/execution_20260930/stage_status.json', status)


if __name__ == '__main__':
    import sys
    {'snapshot': snapshot, 'record': record_revision, 'recertify': recertify}[sys.argv[1]]()
