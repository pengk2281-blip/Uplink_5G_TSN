from datetime import datetime, timezone
from pathlib import Path
from ..stage8c4n.common import ROOT, REPO, TRACES, read, canonical, sha
from ..stage8c4n.common import integrity as old_integrity

OUT=ROOT/'artifacts/stage8_final_rl'
PRE=ROOT/'artifacts/stage8c4n'
CONFIG=ROOT/'configs/stage8_final_rl.json'

def write(name, data):
    p=OUT/name;p.parent.mkdir(parents=True,exist_ok=True)
    p.write_bytes(canonical(data)+b'\n')

def integrity():
    e=read(OUT/'entry.json')
    bindings={**e['protected'],**e['protocol_bindings']}
    receipt=OUT/'pre_execution_clarification/receipt.json'
    if receipt.exists():
        amendment=read(receipt);assert amendment['before_probe_results'] and amendment['numeric_thresholds_unchanged']
        for path,row in amendment['source_bindings'].items():
            assert bindings[path]==row['original_sha']
            assert sha(REPO/row['original_snapshot'])==row['original_sha']
            bindings[path]=row['repaired_sha']
    reporting=OUT/'engineering_reporting_repair/receipt.json'
    if reporting.exists():
        repair=read(reporting);assert repair['reporting_only'] and repair['numeric_evidence_unchanged'] and repair['policy_updates']==0
        for path,row in repair['source_bindings'].items():
            assert path not in e['protected'] and bindings[path]==row['original_sha']
            assert sha(REPO/row['original_snapshot'])==row['original_sha']
            bindings[path]=row['repaired_sha']
        for path,h in repair['numeric_bindings'].items():assert sha(REPO/path)==h
    return [p for p,h in bindings.items() if sha(REPO/p)!=h]

def freeze():
    if (OUT/'entry.json').exists():raise FileExistsError('already frozen')
    assert not old_integrity(), 'historical protected sources changed'
    old=read(PRE/'evidence_manifest.json')
    mismatch=[dict(path=p,expected=h,current=sha(REPO/p)) for p,h in {**old['files'],**old['source_bindings']}.items() if sha(REPO/p)!=h]
    assert [q['path'] for q in mismatch]==['r20_6g_tsn/artifacts/stage8c4n/N2_tests.json']
    assert read(PRE/'N2_tests.json')['passed'] and read(PRE/'review.json')['evidence_complete']
    protected=dict(read(PRE/'entry.json')['protected'])
    for p in PRE.rglob('*'):
        if p.is_file() and '__pycache__' not in p.parts:protected[p.relative_to(REPO).as_posix()]=sha(p)
    protected.update({p:sha(REPO/p) for p in old['source_bindings']})
    paths=list(Path(__file__).parent.glob('*.py'))+[CONFIG,ROOT/'docs/STAGE8_FINAL_RL_PROTOCOL.md']
    write('entry.json',dict(id='STAGE8-FINAL-RL-FROZEN-v1',utc=datetime.now(timezone.utc).isoformat(),
        config=read(CONFIG),protected=protected,protocol_bindings={p.relative_to(REPO).as_posix():sha(p) for p in paths},
        prior_seal_mismatches=mismatch,prior_tests_content_passed=True,prior_tests_original_bytes_recoverable=False,
        policy_updates=0,held_out_semantic_access=False,V3_created=False,Stage8C5_allowed=False,G8=False))
    print('Frozen final audit',len(protected),'protected files; prior mismatch disclosed',flush=True)

if __name__=='__main__':freeze()
