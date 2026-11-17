"""Association/causal boundaries explicitly separated; no online final exposure."""
from collections import Counter
from fractions import Fraction as F
from .common import *

def main():
    counts=Counter();rows=[]
    for s in strict_configs():
        for t in range(3):
            audit=read(OUT/'audits'/f"{s['id']}_P2_r{t}.json");local=Counter()
            for r in audit:
                if r['legal']<2:continue
                local['multi']+=1;co=r['CC']['cohort'];features=r['features'];ff={v['action']:v for v in features};chosen=ff[r['action']]
                local['joint_pure_recoverable']+=bool(r['CC']['joint_pure_recoverable_actions'])
                local['Y_nonzero']+=any(v['Y'] is not None and F(v['Y'])>0 for v in co)
                local['Y_differentiates_P2']+=len({F(v['PCI']['Y_score']) for v in features})>1
                local['P2_changes_vs_P0']+=r['menu']['P0']!=r['action'];local['P2_changes_vs_margin']+=r['menu']['margin']!=r['action']
                local['P1_differs_P2']+=r['menu']['P1']!=r['action']
                if s['activation']!='continuous' and any(v['flow']=='B2' for v in features):
                    local['short_competition']+=1;local['short_chosen']+=chosen['flow']=='B2'
                    sh=next(v for v in features if v['flow']=='B2')
                    local['short_safe_in_competition']+=sh['margin'] is not None and F(sh['margin'])>=0
                    local['boundary_candidate']+=any(v['boundary_crossing'] for v in features)
                    local['short_not_mechanically_selected']+=chosen['flow']!='B2'
            counts.update(local);rows.append(dict(scenario=s['id'],tape=t,counts=dict(local)))
    write('mechanism_audit.json',dict(rows=rows,counts=dict(counts),counts_are_natural_policy_associations=True,
        root_causal_results_separate='paired_summary.json',final_session_info_online=False,
        explanation='mean-cohort recoverability is not final-session feasibility; Y-nonzero is not action sensitivity',
        no_guidance_modification=True))
    print('4L mechanism audit',dict(counts),flush=True)
if __name__=='__main__':main()
