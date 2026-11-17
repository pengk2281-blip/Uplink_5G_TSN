"""Post-run evidence arithmetic and custody checks; no new scientific criteria."""
from fractions import Fraction as F
from .common import *
from .analyze import classify

def main():
    c=read(CONFIG);f=read(OUT/'freedom.json');p=read(OUT/'prospective_analysis.json');d=read(OUT/'decision.json')
    ss=configurations();rows=[read(OUT/'census'/f"{s['id']}_r{t}.json") for s in ss for t in c['census_CRN']]
    selection=read(OUT/'root_selection.json');pairs=[read(q) for q in sorted((OUT/'pairs').glob('*.json'))]
    strict={r['scenario'] for r in read(OLD/'fnt_definition_review.json')['rows'] if r['strict_SLA_FNT']}
    checks=dict(frozen_sources_unchanged=not integrity(),complete_16_by_3_census=len(rows)==48,
        all_7_strict_FNT_covered=len(strict)==7 and strict<={s['id'] for s in ss},
        full_122880_census=sum(r['counts']['decisions'] for r in rows)==122880,
        all_endpoint_action_event_restored=all(r['endpoint_restoration'] for r in rows),
        ratios_recomputed=F(f['HFR'])==F(sum(r['counts']['H_multi'] for r in rows),122880) and F(f['SFR'])==F(sum(r['counts']['ND_multi'] for r in rows),122880),
        no_hard_mask_expansion=all(all(not k or h for k,h in zip(q['mask'],q['hard'])) for r in rows for q in r['rows'] if q['ND']>1),
        all_singletons_have_at_least_one_action=all(q['ND']>=1 for r in rows for q in r['rows']),
        labels_match_selected_roots={(r['scenario'],r['tick']) for r in pairs}=={(sid,t) for sid,ticks in selection['by_config'].items() for t in ticks},
        every_free_action_three_CRN=all({(b['tape'],b['action']) for b in r['branches'] if b['action'] in r['allowed']}=={(t,a) for t in (0,1,2) for a in r['allowed']} for r in pairs),
        prefix_and_original_restored=all(r['prefix_preserved'] and r['original_CRN0_restored'] for r in pairs),
        identical_generated_denominators=all(len({b['metrics']['generated'] for b in r['branches']})==1 for r in pairs),
        finite_labels_recomputed=canonical([classify(r,c) for r in pairs])==canonical(p['rows']),
        original_core_failure_not_hidden=not read(OUT/'core_C1.json')['C1_all_retained_actions_safe'] and not d['gates']['C1_safety'],
        population_RFR_not_fabricated=all(v['exact_population_RFR'] is None for v in p['regional'].values()),
        retrospective_separate=read(OUT/'retrospective_analysis.json')['retrospective'],
        no_training_or_gate_upgrade=d['policy_updates']==0 and not d['Gated_RL_trained'] and not d['training_admitted'] and not d['Stage8C5_allowed'] and not d['G8'] and not d['V3_created'])
    write('postrun_checks.json',dict(checks=checks,passed=all(checks.values()),count=len(checks),policy_updates=0))
    print(checks,flush=True);assert all(checks.values())

if __name__=='__main__':main()
