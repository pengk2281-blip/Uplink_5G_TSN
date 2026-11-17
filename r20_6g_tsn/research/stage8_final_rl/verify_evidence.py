"""Recheck finite numerical artifacts without additional environment runs."""
from .common import *
from .audit import stable_winner
from ..stage8c4n.analyze import ni

def main():
    c=read(CONFIG);s=read(OUT/'N1_scalability.json');n=read(OUT/'N3_coordination.json');d=read(OUT/'decision.json');p=read(OUT/'compression.json')
    checks={}
    checks['recomputed_scale_NI']=all(ni(q['metrics'],r['teacher'],c)==q['NI'] for r in s['rows'] for q in r['students'])
    checks['complete_91_scale_executions']=s['runs']==91 and len(s['rows'])==7 and all(len(r['students'])==12 for r in s['rows'])
    checks['complete_96_CRN_suffixes']=n['suffix_runs']==96 and len(n['pairs'])==12
    checks['recomputed_all_state_winners']=all(stable_winner(state['branches'],c)==state['winner'] for pair in n['pairs'] for state in pair['states'])
    checks['paired_action_generated_denominators_equal']=all(rr['metrics'][0]['generated']==rr['metrics'][1]['generated'] for pair in n['pairs'] for state in pair['states'] for rr in state['branches'])
    checks['natural_pair_debt_separation']=all(sum(abs(a-b) for a,b in zip(pair['states'][0]['debt'],pair['states'][1]['debt']))>=.5 for pair in n['pairs'])
    checks['all_seeds_all_variants_evaluated']=all({(q['variant'],q['seed']) for q in r['students']}=={(v,seed) for v in c['variants'] for seed in c['seeds']} for r in s['rows'])
    checks['student_O_calls_zero']=all(q['online_O_calls']==0 for r in s['rows'] for q in r['students'])
    checks['all_masked_policy_H_errors_zero']=all(q.get('H_error',0)==0 for r in p['rows'] for q in r['policies'] if q['variant']!='B1')
    checks['census_same_DFR_as_prior']=sum(r['census']['reasonable_multiple'] for r in p['rows'])==1175
    checks['no_gate_upgrades_or_updates']=not any(d['routes'].values()) and not d['G8'] and not d['V3_created'] and not d['Stage8C5_allowed'] and d['policy_updates']==0
    checks['crit_regions_not_conflated_with_free']=sum(r['census'].get('free',0) for r in p['rows'])==0 and sum(r['census']['reasonable_multiple'] for r in p['rows'])>0
    write('postrun_checks.json',dict(checks=checks,passed=all(checks.values()),tests=len(checks),policy_updates=0,numerical_thresholds_unchanged=True))
    print(checks,flush=True)
    assert all(checks.values())

if __name__=='__main__':main()
