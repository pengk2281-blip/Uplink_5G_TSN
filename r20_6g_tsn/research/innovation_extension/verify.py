"""Validate provenance and scope, without certifying scientific originality."""
import hashlib
import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
OUT = REPO / 'r20_6g_tsn/artifacts/innovation_extension_feasibility_v1'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify():
    manifest = read(OUT / 'evidence_manifest.json')
    bindings = {**manifest['files'], **manifest['source_bindings']}
    missing = [name for name in bindings if not (REPO / name).is_file()]
    changed = [name for name, digest in bindings.items()
               if (REPO / name).is_file() and sha(REPO / name) != digest]
    assert not missing and not changed, (missing, changed)
    contract = read(OUT / 'candidate_contracts.json')
    assert contract['original_G8'] is False
    assert contract['G8_claims_closure'] is True
    assert contract['three_independent_original_innovations_certified'] is False
    assert not any(contract['permissions'].values())
    assert not any(contract['execution_counts'].values())
    assert not any(contract['prior_benefits'].values())
    assert contract['future_execution_authorized_by_this_contract'] is False
    assert contract['priority'] == [c['id'] for c in contract['candidates']]
    for candidate in contract['candidates']:
        assert not candidate['originality_verified']
        assert not candidate['RL_incremental_value_verified']
        assert candidate['required_evidence'] and candidate['stop_if']
        assert (REPO / candidate['document']).is_file()
    broken = []
    links = 0
    for name in manifest['files']:
        path = REPO / name
        if path.suffix != '.md':
            continue
        for target in re.findall(r'\]\(([^)]+)\)', path.read_text(encoding='utf-8')):
            if target.startswith(('https://', 'http://')):
                continue
            target = target.split('#', 1)[0]
            links += 1
            if target and not (path.parent / target).resolve().is_file():
                broken.append((name, target))
    assert not broken, broken
    review = read(OUT / 'review.json')
    assert review['design_complete'] and not review['scientific_innovation_certified']
    print(json.dumps(dict(read_only=True, design_bindings_verified=True,
                         local_links_verified=links, bound_files=len(bindings),
                         original_G8=False, three_innovations_certified=False,
                         execution_counts=contract['execution_counts'], mismatches=[]),
                     ensure_ascii=False))


if __name__ == '__main__':
    verify()
