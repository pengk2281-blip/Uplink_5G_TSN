"""G4: deterministic simulator replay, regression suite and frozen input checks.

python -m r20_6g_tsn.verification.validate_stage4 --write-evidence
This grants G4 only; it does not run or certify a baseline/learning interface.
"""
import argparse
from datetime import date
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from ..check_migration import assess_readiness, load_stage_status, verified_gate
from .stage4_cases import run_cases

WORKSPACE=Path(__file__).resolve().parents[1]
ROOT=WORKSPACE.parent
ARTIFACTS=WORKSPACE/'artifacts/stage4'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, data):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write-evidence',action='store_true')
    args=parser.parse_args(argv)
    ARTIFACTS.mkdir(parents=True,exist_ok=True)
    snapshot=json.loads((ARTIFACTS/'entry_snapshot.json').read_text(encoding='utf-8'))
    stages=load_stage_status()
    prerequisites={f'G{i}':verified_gate(i,stages) for i in range(1,4)}
    frozen={p:sha(WORKSPACE/p)==h for p,h in snapshot['frozen_input_hashes'].items()
            if p not in {'docs/MIGRATION_PROGRESS.md','docs/DOCS_EXECUTION_INDEX.md'}}
    legacy={p:sha(ROOT/p)==h for p,h in snapshot['legacy_source_hashes'].items()}
    blockers=[]
    cases=None
    if all(prerequisites.values()) and all(frozen.values()) and all(legacy.values()):
        try:
            cases=run_cases()
        except Exception as exc:
            blockers.append('deterministic replay error: '+type(exc).__name__+': '+str(exc))
    else:
        blockers.append('G1/G2/G3 or frozen/original inputs are no longer current')
    environment=os.environ.copy();environment['PYTHONUTF8']='1'
    test=subprocess.run([sys.executable,'-m','unittest','discover','-s',str(WORKSPACE/'tests'),'-v'],
                        cwd=ROOT,text=True,encoding='utf-8',capture_output=True,env=environment)
    log_name='G4_tests.txt' if args.write_evidence else 'G4_last_tests.log'
    log=test.stdout+test.stderr
    (ARTIFACTS/log_name).write_text(log,encoding='utf-8',newline='\n')
    count_match=re.search(r'Ran (\d+) tests?',log)
    count=int(count_match.group(1)) if count_match else 0
    # Check after tests too: a test cannot silently alter the accepted baseline.
    frozen={p:sha(WORKSPACE/p)==snapshot['frozen_input_hashes'][p] for p in frozen}
    legacy={p:sha(ROOT/p)==h for p,h in snapshot['legacy_source_hashes'].items()}
    ready=assess_readiness()
    for label,okay in [('tests',test.returncode==0 and count>snapshot['existing_test_count']),
                       ('frozen inputs',all(frozen.values())),('original ten sources',all(legacy.values())),
                       ('current source/schema checks',not ready['errors']),
                       ('G1/G2/G3',all(ready['verified_gates'][g] for g in prerequisites))]:
        if not okay:
            blockers.append(label+' failed')
    if cases is not None:
        blockers.extend(c['name'] for c in cases['checks'] if not c['passed'])
    result={'gate':'G4','date':date.today().isoformat(),'passed':not blockers and cases is not None and cases['passed'],
            'prerequisites':prerequisites,'groups':cases['groups'] if cases else [],
            'deterministic_case_count':len(cases['cases']) if cases else 0,
            'deterministic_check_count':len(cases['checks']) if cases else 0,
            'all_tick_differences_zero':all(c['tick_difference'] in (None,0) for c in cases['checks']) if cases else False,
            'tests':{'passed':test.returncode==0,'returncode':test.returncode,'count':count,
                     'new_count':count-snapshot['existing_test_count'],'log':'artifacts/stage4/'+log_name},
            'frozen_G2_G3_inputs_unchanged':frozen,'legacy_source_integrity':legacy,
            'blockers':blockers,'stage5_started':False,'baseline_RL_virtual_queue_modified':False,
            'scope':'Single cell; explicit deterministic outcomes; single-hop CQF; fixed admission; no stochastic experiments',
            'remaining_model_risks':['zero deadline margin for retry','uncalibrated iid p=0.1',
                                     'perfect synchronization/no background scope','no full NR control/IEEE implementation']}
    if args.write_evidence:
        if cases is not None:
            for name,case in cases['cases'].items():
                write(ARTIFACTS/'traces'/f'{name}.json',case)
            write(ARTIFACTS/'case_comparison.json',{k:v for k,v in cases.items() if k!='cases'})
        paths={'configs/study_profile.json','configs/source_registry.json','artifacts/stage4/entry_snapshot.json',
               'artifacts/stage4/G4_tests.txt','docs/STAGE4_EVENT_KERNEL.md',
               'docs/execution_20260930/G2_review.json','artifacts/stage3/G3_review.json',
               'artifacts/stage3/independent_calculations.json','docs/STAGE3_MANUAL_VERIFICATION.md',
               'docs/EVENT_CONTRACT.md','docs/MODEL_BOUNDARY.md','docs/R16到Rel20_分阶段执行计划_20260930.md',
               'verification/stage4_cases.py','verification/validate_stage4.py','check_migration.py',
               'parameters.py','g2_models.py','validate_g2_readiness.py'}
        for directory in ['model','evaluation','tests']:
            paths.update(str(p.relative_to(WORKSPACE)).replace('\\','/') for p in (WORKSPACE/directory).rglob('*.py'))
        if cases is not None:
            paths.add('artifacts/stage4/case_comparison.json')
            paths.update('artifacts/stage4/traces/'+name+'.json' for name in cases['cases'])
        result['input_hashes']={p:sha(WORKSPACE/p) for p in sorted(paths)}
        write(ARTIFACTS/'G4_review.json',result)
        stages['date']=result['date']
        stages['gates']['G4']={'status':'passed' if result['passed'] else 'blocked',
                             'evidence_path':'artifacts/stage4/G4_review.json','evidence_sha256':sha(ARTIFACTS/'G4_review.json')}
        write(WORKSPACE/'docs/execution_20260930/stage_status.json',stages)
    print(json.dumps({k:v for k,v in result.items() if k not in ['input_hashes','frozen_G2_G3_inputs_unchanged','legacy_source_integrity']},ensure_ascii=False,indent=2))
    return 0 if result['passed'] else 2


if __name__=='__main__':
    sys.exit(main())
