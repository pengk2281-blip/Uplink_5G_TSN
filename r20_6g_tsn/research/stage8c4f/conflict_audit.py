"""Expand conflict union labels only; do not replace preregistered main stratum."""
from statistics import mean
from .common import *

def main():
    d=read(OUT/'dataset.json');c=read(OUT/'comparison.json')
    teacher=read(ROOT/'artifacts/stage8c_guidance/opportunity_evidence.json')['enumeration']
    selected=next(r for r in c['results'] if r['target']=='O1' and r['model']==c['selected_architecture'])
    result={}
    for corpus in ('development','teacher'):
        events={r['id']:r for r in selected['corpora'][corpus]['events']};rows=[]
        for r in d[corpus]:
            s=r['features'];idle=s['action_ids'].index('idle');external=False
            for a in r['legal']:
                own=s['action_flow'][a]
                if own<0:continue
                if any(j!=own and any(abs(x-y)>1e-8 for x,y in zip(r['target'][a][j],r['target'][idle][j])) for j in range(len(s['flows']))):external=True
            dp_diff=False
            if corpus=='teacher':
                legacy=teacher[int(r['id'].split('/')[-1])]['rules']['Z_plus_H']
                dp_diff=not legacy['H_oracle_optimal_member']
            union=r['strata']['conflict_union'] or external or dp_diff
            rows.append(dict(id=r['id'],nontrivial=r['strata']['nontrivial'],externality=external,
                same_H_DP_differs_no_O=dp_diff,expanded_conflict_union=union,correct=events[r['id']]['correct']))
        union=[r for r in rows if r['expanded_conflict_union']];ext=[r for r in rows if r['externality']]
        result[corpus]=dict(rows=rows,expanded_conflict_union=len(union),
            expanded_union_top1=mean(r['correct'] for r in union) if union else None,
            externality_states=len(ext),externality_top1=mean(r['correct'] for r in ext) if ext else None,
            same_H_DP_diff_count=sum(r['same_H_DP_differs_no_O'] for r in rows),
            limitation='Externality may exist while current debt-weighted G ties; union accuracy must not replace harder nonzero-G accuracy. DP labels are offline references only.')
    write('conflict_set_audit.json',dict(results=result,models_refitted=0,main_gate_strata_unchanged=True))
    print('Expanded conflict-set audit:',[(k,v['expanded_conflict_union'],v['externality_states']) for k,v in result.items()],flush=True)

if __name__=='__main__':main()
