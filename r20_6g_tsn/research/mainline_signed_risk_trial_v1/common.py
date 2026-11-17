from pathlib import Path
from ..mainline_signed_risk_adapter_v1.common import ROOT,BASE,read,sha,verify,write_at,save_at,deadline,seal,manifest,settings,cells,OUT as ADAPTER,RUN
PLAN=BASE/'configs/mainline_signed_risk_trial_v1.json'
PROTO=BASE/'docs/MAINLINE_SIGNED_RISK_TRIAL_V1_PROTOCOL.md'
PREP=BASE/'artifacts/mainline_signed_risk_trial_entrance_v1'

def configuration():
    cfg=read(PLAN);c=settings()
    for key in ('solver_seconds','cell_seconds','execution_seconds_including_preparation','review_seconds','worker_memory_bytes','output_bytes',
                'max_parameter_evaluations','max_jacobian_evaluations','maxiter','ftol','scientific_attempts','automatic_retries'):
        if cfg[key]!=c[key]:raise ValueError('original budget changed: '+key)
    if cfg['expected_cells']!=len(cells()) or cfg['states']!=7680 or cfg['parameters']!=2305:raise ValueError('original scope changed')
    return cfg

def freeze():
    if PREP.exists() or RUN.exists():raise FileExistsError('one registration; no overwrite/resume')
    configuration();p=ROOT/read(PLAN)['parent'];m=read(p);verify(m['bindings'],m['external'])
    if read(ADAPTER/'decision.json')['status']!='SIGNED_RISK_ADAPTER_PREFLIGHT_PASSED_RESEARCH_NOT_REGISTERED':raise PermissionError('parent not passed')
    files=[PLAN,PROTO,p,*sorted(Path(__file__).parent.glob('*.py'))]
    entry=dict(bindings={**m['bindings'],**{p.relative_to(ROOT).as_posix():sha(p) for p in files}},external=m['external'],
               scientific_settings=settings(),stage='SYNTHETIC_PREFLIGHT_ONLY')
    write_at(PREP,'entry.json',entry);return entry

def entry():
    from ..mainline_signed_risk_adapter_v1 import bridge
    e=read(RUN/'entry.json');configuration();bridge.admission(RUN,cells()[0],e,False)
    if e['entrance_preflight_hash']!=sha(PREP/'delivery_manifest.json'):raise ValueError('entrance preflight changed')
    if read(PREP/'decision.json')['status']!='SIGNED_RISK_FINITE_ENTRANCE_PREFLIGHT_PASSED':raise PermissionError('entrance not passed')
    return e
