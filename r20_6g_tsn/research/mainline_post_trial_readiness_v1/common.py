import hashlib
import json
from pathlib import Path

REPO=Path(__file__).resolve().parents[3]
ROOT=REPO/'r20_6g_tsn'
OUT=ROOT/'artifacts/mainline_post_trial_readiness_v1'
TRIAL=ROOT/'artifacts/mainline_static_guidance_trial_v1'
PROTOCOL=ROOT/'docs/MAINLINE_POST_TRIAL_READINESS_V1_PROTOCOL.md'


def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))


def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()


def source(name):
    options=[p for p in (ROOT/name,REPO/name) if p.is_file()]
    assert len(options)==1,(name,options)
    return options[0]


def write(name,v):
    p=OUT/name;p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x',encoding='utf-8') as f:
        json.dump(v,f,ensure_ascii=False,indent=2,sort_keys=True,allow_nan=False);f.write('\n')


def check_bindings():
    e=read(OUT/'entry.json')
    bad=[p for p,h in e['bindings'].items() if sha(REPO/p)!=h]
    bad.extend(p for p,h in e['external'].items() if sha(p)!=h)
    assert not bad,bad


def audit_sources():
    cm=read(ROOT/'artifacts/innovation_behavior_risk/contribution_matrix.json')
    names={p for row in cm for p in row['evidence']}
    names.update(['artifacts/innovation_behavior_risk/contribution_matrix.json',
        'artifacts/g8_claims_adjudication/decision.json',
        'artifacts/mainline_boundary_attribution_v1/completion.json',
        'artifacts/mainline_sample_guidance_v1/summary.json','artifacts/mainline_sample_guidance_v1/decision.json',
        'artifacts/mainline_repair_feasibility_v1/decision.json','artifacts/mainline_repair_feasibility_v1_1/decision.json',
        'artifacts/stage8c4n/analysis.json','artifacts/stage8c4n/review.json','artifacts/stage8_final_rl/decision.json',
        'docs/G8_FORMAL_ADJUDICATION.md','docs/RESEARCH_MAINLINE_ALIGNMENT_20261007.md',
        'docs/MAINLINE_REAL_UPDATE_ATTRIBUTION.md','docs/MAINLINE_EXISTING_METHOD_EVIDENCE.md',
        'docs/MAINLINE_AFTER_STATIC_GUIDANCE_NOGO_20261008.md','docs/MAINLINE_STATIC_GUIDANCE_TRIAL_V1_PROTOCOL.md',
        'configs/stage8c4n.json'])
    paths=[source(n) for n in sorted(names)]
    paths.extend(sorted(TRIAL.rglob('*.json')))
    paths.append(TRIAL/'RESULTS.md')
    return sorted(set(paths))
