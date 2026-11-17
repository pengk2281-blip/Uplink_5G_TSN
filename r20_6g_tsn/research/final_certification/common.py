from datetime import datetime,timezone
from pathlib import Path
from ..stage8c4.common import ROOT,REPO,read,canonical,sha,encode,public_scenario

OUT=ROOT/'artifacts/final_certification'
CONFIG=ROOT/'configs/final_certification.json'
TRACES=ROOT/'artifacts/stage8c3c/certification_traces.json'
GATED=ROOT/'artifacts/stage8_gated'

def write(name,data):
    p=OUT/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(canonical(data)+b'\n')
def integrity():
    e=read(OUT/'entry.json');return [p for p,h in {**e['protected'],**e['source_bindings']}.items() if sha(REPO/p)!=h]
def freeze():
    if (OUT/'entry.json').exists():raise FileExistsError('certification already frozen')
    from ..stage8_gated.common import integrity as old_integrity
    assert not old_integrity()
    stop=read(GATED/'decision.json');review=read(GATED/'review.json');sealed=read(GATED/'evidence_manifest.json')
    assert not stop['training_admitted'] and stop['stop_new_RL_routes'] and review['evidence_complete']
    assert all(sha(REPO/p)==h for p,h in {**sealed['files'],**sealed['source_bindings']}.items())
    protected=dict(read(GATED/'entry.json')['protected']);protected.update(sealed['files']);protected.update(sealed['source_bindings'])
    protected[TRACES.relative_to(REPO).as_posix()]=sha(TRACES) # bytes only, no semantic parse before freeze
    sources=list(Path(__file__).parent.glob('*.py'))+[CONFIG,ROOT/'docs/FINAL_CERTIFICATION_PROTOCOL.md']
    write('entry.json',dict(id=read(CONFIG)['id'],utc=datetime.now(timezone.utc).isoformat(),
        config=read(CONFIG),protected=protected,source_bindings={p.relative_to(REPO).as_posix():sha(p) for p in sources},
        held_out_semantic_reads_before_freeze=0,policy_updates=0,G8=False,
        prior_Gated_manifest_sha=sha(GATED/'evidence_manifest.json'),conditional_user_authorization=True))
    print('Final certification separately frozen; held-out content not loaded',flush=True)
