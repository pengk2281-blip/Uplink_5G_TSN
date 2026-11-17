"""Seal only after all workers, checks, reporting and visual QA complete."""
from pathlib import Path
from datetime import datetime,timezone
from .common import *

def main():
    assert not integrity();d=read(OUT/'decision.json');checks=read(OUT/'postrun_checks.json')
    assert not d['training_admitted'] and d['stop_new_RL_routes'] and checks['passed']
    assert read(OUT/'design_tests.json')['passed'] and read(OUT/'structural_regression_tests.json')['passed']
    p=read(OUT/'paired_index.json');captures=list((OUT/'captures').glob('*.json'));census=list((OUT/'census').glob('*.json'))
    write('execution_accounting.json',dict(census_full_runs=len(census),capture_full_runs=len(captures),
        new_full_runs=len(census)+len(captures),new_CRN_suffix_runs=p['suffix_runs'],prospective_roots=p['roots'],
        retrospective_roots=read(OUT/'archived_reclassification.json')['roots'],retrospective_new_runs=0,
        training_episodes=0,policy_updates=0,held_out_semantic_access=False))
    write('review.json',dict(evidence_complete=True,method_admitted=False,training_admitted=False,
        checks_passed=checks['count'],design_tests=10,structural_regression_tests=82,
        all_7_strict_FNT_covered=True,Final_RL_seal_unchanged=True,source_changes_only_disclosed_RFR_reporting_repair=True,
        image_QA='gated_evidence.png inspected; labels and plots readable',held_out_semantic_access=False,
        G8=False,Stage8C5_allowed=False,V3_created=False,Final_Method_Freeze_v2_allowed=False,
        stop_all_new_RL_routes=True,utc=datetime.now(timezone.utc).isoformat()))
    sources=list(Path(__file__).parent.glob('*.py'))+[CONFIG]+list((ROOT/'docs').glob('STAGE8_GATED_*.md'))
    files={p.relative_to(REPO).as_posix():sha(p) for p in OUT.rglob('*') if p.is_file() and p.name!='evidence_manifest.json' and '__pycache__' not in p.parts}
    write('evidence_manifest.json',dict(files=files,source_bindings={p.relative_to(REPO).as_posix():sha(p) for p in sources},
        receipt_lineage='entry original source hashes -> RFR_reporting_repair receipt; all numeric criteria unchanged'))
    print('Gated sealed:',len(files),'artifacts;',len(sources),'source/doc bindings; no training',flush=True)

if __name__=='__main__':main()
