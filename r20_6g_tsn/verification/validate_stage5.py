"""G5-PAPER-v2 audit: preserve G1-G4; never accept named placeholders.

python -m r20_6g_tsn.verification.validate_stage5 --write-evidence
Author-semantic certification remains a separate, unchanged audit.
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
from ..check_migration import assess_readiness, load_stage_status
from ..experiments.run_baselines import POLICIES
from .stage5_cases import run_cases
from .stage5_core_cases import run_cases as core_cases
from .validate_fdrs_fidelity import assess_fidelity
from .g5_paper_readiness import assess_paper_readiness, RULE

WORKSPACE=Path(__file__).resolve().parents[1]
ROOT=WORKSPACE.parent
ARTIFACTS=WORKSPACE/'artifacts/stage5'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def write(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')


def source_integrity():
    manifest=json.loads((WORKSPACE/'baselines/source_manifest.json').read_text(encoding='utf-8'))
    return {s['source_id']:sha(Path(s['path']) if s.get('absolute_path') else ROOT/s['path'])==s['sha256']
            for s in manifest['sources']}


def preserved(snapshot):
    return ({p:sha(WORKSPACE/p)==h for p,h in snapshot['protected_inputs'].items()},
            {p:sha(ROOT/p)==h for p,h in snapshot['legacy_source_hashes'].items()})


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write-evidence',action='store_true')
    args=parser.parse_args(argv)
    snapshot=json.loads((ARTIFACTS/'entry_snapshot.json').read_text(encoding='utf-8'))
    before,legacy_before=preserved(snapshot)
    blockers=[]
    cases=None
    core=None
    if all(before.values()) and all(legacy_before.values()):
        try:
            cases=run_cases()
            core=core_cases()
        except Exception as exc:
            blockers.append('baseline replay error: '+type(exc).__name__+': '+str(exc))
    else:
        blockers.append('prior certified input or original R16 source changed')
    env=os.environ.copy();env['PYTHONUTF8']='1'
    test=subprocess.run([sys.executable,'-m','unittest','discover','-s',str(WORKSPACE/'tests'),'-v'],
                        cwd=ROOT,text=True,encoding='utf-8',capture_output=True,env=env)
    log=test.stdout+test.stderr
    match=re.search(r'Ran (\d+) tests?',log)
    count=int(match.group(1)) if match else 0
    after,legacy_after=preserved(snapshot)
    sources=source_integrity()
    ready=assess_readiness()
    inventory=json.loads((WORKSPACE/'baselines/inventory.json').read_text(encoding='utf-8'))
    fidelity=json.loads((ARTIFACTS/'core_fidelity/fidelity_review.json').read_text(encoding='utf-8'))
    fidelity_evidence=assess_fidelity()
    training=json.loads((ARTIFACTS/'core_fidelity/training/summary.json').read_text(encoding='utf-8'))
    training_code_integrity={p:sha(ROOT/p)==h for p,h in training['code_hashes'].items()}
    # Explicit, user-authorized research design revision: declared paper-level
    # readiness does not turn unresolved author semantics into verified fidelity.
    paper=None
    try:
        paper=assess_paper_readiness()
    except Exception as exc:
        blockers.append('paper-level acceptance error: '+type(exc).__name__+': '+str(exc))
    core_complete=bool(paper and paper['passed']) and bool(core and core['passed'])
    tests_ok=test.returncode==0 and count>snapshot['existing_tests']
    technical_ok=(cases is not None and cases['passed'] and tests_ok and all(after.values())
                  and all(legacy_after.values()) and all(sources.values()) and not ready['errors']
                  and core is not None and core['passed'] and all(training_code_integrity.values())
                  and fidelity_evidence['evidence_checks_passed']
                  and all(ready['verified_gates'][f'G{i}'] for i in range(1,5)))
    if not technical_ok:
        blockers.append('technical validation failed; inspect checks/tests/integrity fields')
    if not core_complete:
        if paper:
            blockers.extend(k for k,v in paper['checks'].items() if not v)
        blockers.append('versioned paper-level core policy acceptance failed')
    result={'gate':'G5','date':date.today().isoformat(),'passed':technical_ok and core_complete,
            'acceptance_rule_id':RULE,'research_design_revision_applied':True,
            'revision_record':'docs/G5_ACCEPTANCE_REVISION.md',
            'author_fidelity_certified':fidelity_evidence['certified'],
            'official_implementation':False,
            'accepted_limitations':fidelity_evidence['semantic_blockers'],
            'deterministic_baseline_readiness':technical_ok,
            'prerequisites':{f'G{i}':ready['verified_gates'][f'G{i}'] for i in range(1,5)},
            'criteria':{'shared_scheduler_FIFO_EDF':bool(cases and cases['passed']),
                        'paper_level_core_literature_policy':core_complete,
                        'causal_information_and_shared_trace':bool(cases and cases['passed']),
                        'all_generated_packet_denominator':bool(cases and cases['passed']),
                        'source_conditions_traceable':all(sources.values()),
                        'prior_certificates_unchanged':all(after.values()),
                        'fidelity_evidence_pack_integrity':fidelity_evidence['evidence_checks_passed'],
                        'original_ten_sources_unchanged':all(legacy_after.values()),'all_tests':tests_ok},
            'baseline_family_count':len(inventory['baselines']),'active_policy_count':len(POLICIES),
            'executable_core_interpretations':['FDRS_A','FDRS_B'],
            'core_control_readiness':bool(core and core['passed']),
            'core_case_summary':{k:v for k,v in core.items() if k not in ('checks','scenarios')} if core else None,
            'fidelity_review':fidelity,'training_code_integrity':training_code_integrity,
            'fidelity_evidence':fidelity_evidence,
            'paper_level_acceptance':paper,
            'tests':{'passed':test.returncode==0,'returncode':test.returncode,'count':count,
                     'new_count':count-snapshot['existing_tests'],
                     'since_core_implementation_entry_count':count-json.loads((ARTIFACTS/'core_fidelity/entry_snapshot.json').read_text(encoding='utf-8'))['prior_tests'],
                     'current_turn_new_count':count-json.loads((ARTIFACTS/'g5_definition_revision/entry/manifest.json').read_text(encoding='utf-8'))['prior_tests'],
                     'since_fidelity_semantics_entry_count':count-json.loads((ARTIFACTS/'fidelity_semantics/entry/manifest.json').read_text(encoding='utf-8'))['prior_test_count'],
                     'log':'artifacts/stage5/G5_tests.txt'},
            'case_summary':{k:v for k,v in cases.items() if k!='checks'} if cases else None,
            'protected_G1_G4_inputs':after,'legacy_source_integrity':legacy_after,'source_integrity':sources,
            'blockers':blockers,'stage6_gate_prerequisites_satisfied':technical_ok and core_complete,
            'stage6_allowed':False,'stage6_start_authorized_this_round':False,
            'RL_trained':True,'baseline_learning_trained':True,'own_RL_trained':False,
            'baseline_retrained_this_round':False,'algorithm_changed_this_round':False,
            'stage6_entered':False,'virtual_queue_added':False,
            'scope':'G5-PAPER-v2 conditional paper-level comparator readiness; author fidelity remains uncertified; Stage6 not entered'}
    if args.write_evidence:
        if paper:
            write(ARTIFACTS/'g5_definition_revision/paper_baseline_review.json',paper)
        (ARTIFACTS/'G5_tests.txt').write_text(log,encoding='utf-8',newline='\n')
        if cases:
            write(ARTIFACTS/'case_comparison.json',cases)
        if core:
            write(ARTIFACTS/'core_fidelity/core_cases.json',core)
        paths={'configs/study_profile.json','configs/source_registry.json','artifacts/stage5/entry_snapshot.json',
               'artifacts/stage5/G5_tests.txt','artifacts/stage5/case_comparison.json',
               'docs/STAGE5_BASELINE_REVIEW.md','verification/stage5_cases.py','verification/validate_stage5.py',
               'artifacts/stage4/G4_review.json'}
        for directory in ['baselines','adapters','scenarios','experiments']:
            paths.update(str(p.relative_to(WORKSPACE)).replace('\\','/')
                         for p in (WORKSPACE/directory).rglob('*') if p.is_file() and p.suffix in ('.py','.json'))
        paths.update(str(p.relative_to(WORKSPACE)).replace('\\','/') for p in (WORKSPACE/'tests').glob('test_stage5*.py'))
        paths.update(str(p.relative_to(WORKSPACE)).replace('\\','/')
                     for p in (ARTIFACTS/'replays').glob('*.json'))
        paths.add('docs/STAGE5_BASELINE_FIDELITY.md')
        paths.add('verification/stage5_core_cases.py')
        paths.update({'docs/FDRS_FIDELITY_EVIDENCE.md','docs/FDRS_REPRODUCIBILITY_LIMITATION.md',
                      'docs/MIGRATION_PROGRESS.md','docs/DOCS_EXECUTION_INDEX.md',
                      'verification/fdrs_semantics.py','verification/validate_fdrs_fidelity.py',
                      'artifacts/stage5/fidelity_semantics/entry/manifest.json'})
        paths.update({'configs/g5_acceptance_v2.json','configs/g5_paper_baseline_declaration.json',
                      'docs/G5_ACCEPTANCE_REVISION.md','verification/g5_paper_readiness.py',
                      'artifacts/stage5/g5_definition_revision/entry/manifest.json',
                      'artifacts/stage5/g5_definition_revision/paper_baseline_review.json'})
        paths.update(str(p.relative_to(WORKSPACE)).replace('\\','/')
                     for p in (ARTIFACTS/'fidelity_semantics').glob('*') if p.is_file())
        paths.update(str(p.relative_to(WORKSPACE)).replace('\\','/') for p in (ARTIFACTS/'core_fidelity').rglob('*')
                     if p.is_file() and p.suffix in ('.json','.txt','.pt','.md'))
        result['input_hashes']={p:sha(WORKSPACE/p) for p in sorted(paths)}
        write(ARTIFACTS/'G5_review.json',result)
        stages=load_stage_status()
        stages['date']=result['date']
        stages['gates']['G5']={'status':'passed' if result['passed'] else 'blocked',
                             'evidence_path':'artifacts/stage5/G5_review.json',
                             'evidence_sha256':sha(ARTIFACTS/'G5_review.json')}
        write(WORKSPACE/'docs/execution_20260930/stage_status.json',stages)
    print(json.dumps({k:v for k,v in result.items() if k not in
                     ('input_hashes','protected_G1_G4_inputs','legacy_source_integrity','source_integrity')},
                     ensure_ascii=False,indent=2))
    return 0 if result['passed'] else 2


if __name__=='__main__':
    sys.exit(main())
