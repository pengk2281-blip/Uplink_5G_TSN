"""Check bounded coverage, unchanged frozen inputs and final output seal."""
import re
from datetime import datetime,timezone
from .common import *

def main():
    bad=integrity();d=read(OUT/'decision.json');c=read(CONFIG);s=read(OUT/'N1_scalability.json')
    n=read(OUT/'N3_coordination.json');t=read(OUT/'tests.json');old=read(PRE/'review.json')
    comp=read(OUT/'compression.json');g=read(OUT/'N2_generalization.json')
    report=(ROOT/'docs/STAGE8_FINAL_RL_RESULTS.md').read_text(encoding='utf-8')
    checks=dict(unchanged_inputs=not bad,tests=t['passed'],scale_seven_cells=len(s['rows'])==7,
        scale_complete=s['runs']==91 and all(len(r['students'])==12 for r in s['rows']),
        full_FLUSH=all(q['full_FLUSH'] for r in s['rows'] for q in r['students']),
        no_student_online_O=all(q['online_O_calls']==0 for r in s['rows'] for q in r['students']),
        frozen_candidate_limits=all(r['max_candidates']<=8 and r['max_public_packets']<=16 for r in s['rows']),
        no_updates=d['policy_updates']==0,no_gate_upgrade=not d['G8'] and not d['Stage8C5_allowed'] and not d['V3_created'],
        no_held_out=not d['held_out_semantic_access'],old_G1_G7=all(old['gates'][f'G{i}'] for i in range(1,8)),
        all_31_answers=[int(x) for x in re.findall(r'^### (\d+)\.',report,re.M)]==list(range(1,32)),
        route_decision_consistent=d['Conditional_RL_Necessity']==any(d['routes'].values()),
        N3_bound=len(n['pairs'])<=12 and n['suffix_runs']==8*len(n['pairs'])<=96,
        natural_pair_identity=len({(p['config'],p['key']) for p in n['pairs']})==len(n['pairs']),
        CRN_prefixes=all(q['prefix_preserved'] for p in n['pairs'] for state in p['states'] for q in state['branches']),
        compression_nested=all(1<=r['census']['reasonable_slots']<=r['census']['dominance_slots']<=r['census']['H_slots']<=r['census']['raw_slots'] for r in comp['rows']),
        teacher_config_no_redesign=g['frozen_rule_redesigns']==0,
        prior_mismatch_disclosed=read(OUT/'entry.json')['prior_seal_mismatches'][0]['path'].endswith('N2_tests.json') and '旧哈希' in report)
    result=dict(utc=datetime.now(timezone.utc).isoformat(),evidence_complete=all(checks.values()),checks=checks,
        changed_frozen_inputs=bad,routes=d['routes'],Conditional_RL_Necessity=d['Conditional_RL_Necessity'],
        gates=old['gates'],G8=False,Stage8C5_allowed=False,V3_created=False,held_out_semantic_access=False,
        policy_updates=0,new_tests=t['tests'],fresh_structural_regressions=t['fresh_regression_tests'],
        full_test_inventory_claim=False,stop_new_RL_necessity_routes=True,prior_4N_seal_consistency=False,
        prior_seal_mismatch_preserved=True)
    write('review.json',result)
    paths=[p for p in OUT.rglob('*') if p.is_file() and p.name!='evidence_manifest.json']
    sources=list(Path(__file__).parent.glob('*.py'))+[CONFIG]+list((ROOT/'docs').glob('STAGE8_FINAL_RL*.md'))+[ROOT/'docs/RL_PROBLEM_SUITABILITY.md']
    write('evidence_manifest.json',dict(files={p.relative_to(REPO).as_posix():sha(p) for p in paths},source_bindings={p.relative_to(REPO).as_posix():sha(p) for p in sources}))
    print(result,flush=True)
    if not result['evidence_complete']:raise SystemExit(2)

if __name__=='__main__':main()
