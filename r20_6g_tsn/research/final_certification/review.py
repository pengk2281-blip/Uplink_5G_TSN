from datetime import datetime,timezone
from pathlib import Path
from .common import *

def main():
    assert not integrity();r=read(OUT/'analysis.json');assert r['evidence_checks_passed']
    old=read(GATED/'evidence_manifest.json');assert sha(GATED/'evidence_manifest.json')==read(OUT/'entry.json')['prior_Gated_manifest_sha']
    assert all(sha(REPO/p)==h for p,h in {**old['files'],**old['source_bindings']}.items())
    status=dict(G1=True,G2=True,G3=True,G4=True,G5=True,G6=True,G7=True,G8=False,
        Stage8C_Gated='No-Go',Final_RL_prior_NoGo_preserved=True,training_admitted=False,
        Conditional_RL_Necessity=False,Stage8C5_allowed=False,V3_created=False,Final_Method_Freeze_v2_allowed=False,
        algorithm_search_closed=True,all_new_RL_routes_stopped=True,
        Gated_held_out_semantic_access=False,final_held_out_certification_executed=True,
        held_out_used_for_development=False,held_out_no_longer_unseen=True,
        original_G8_certification_protocol_completed=False,new_G8_definition_adopted=False,
        policy_updates=0,research_execution_completed=True,independent_RL_method_value_certified=False,
        prior_4N_seal_mismatch_disclosed=True,utc=datetime.now(timezone.utc).isoformat())
    write('final_status.json',status)
    write('review.json',dict(evidence_complete=True,numeric_checks=len(r['checks']),checks_passed=r['evidence_checks_passed'],
        Gated_seal_unchanged=True,runs=66,policy_updates=0,G8=False,all_algorithm_search_stopped=True,
        scope='separately preregistered terminal held-out evaluation; no original G8 success claim',utc=status['utc']))
    sources=list(Path(__file__).parent.glob('*.py'))+[CONFIG,ROOT/'docs/FINAL_CERTIFICATION_PROTOCOL.md',
        ROOT/'docs/FINAL_CERTIFICATION_RESULTS.md',ROOT/'docs/FINAL_RESEARCH_CLOSURE.md']
    files={p.relative_to(REPO).as_posix():sha(p) for p in OUT.rglob('*') if p.is_file() and p.name!='evidence_manifest.json' and '__pycache__' not in p.parts}
    write('evidence_manifest.json',dict(files=files,source_bindings={p.relative_to(REPO).as_posix():sha(p) for p in sources},
        held_out_semantic_access=True,policy_updates=0,G8=False))
    print('Final certification sealed:',len(files),'artifacts;',len(sources),'sources/docs; G8=false',flush=True)

if __name__=='__main__':main()
