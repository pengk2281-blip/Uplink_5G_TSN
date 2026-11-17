"""Post hoc exact trajectory comparison; does not rerun or select methods."""
from collections import Counter
from pathlib import Path
from .run import OUT as SOURCE,trace
from .finalize import OUT as PARENT
from ..g8_three_arm_mvp_v1.core import BASE,ROOT,read,write,sha
from ..g8_three_arm_mvp_v1.run import seal,verify

OUT=BASE/'artifacts/g8_load_drift_equivalence_v1'


def main():
    assert not OUT.exists() and read(PARENT/'decision.json')['completed']
    frozen={p.relative_to(ROOT).as_posix():sha(p) for p in (PARENT/'delivery_manifest.json',Path(__file__))}
    expected=read(SOURCE/'delivery_manifest.json')['bindings']
    for method in ('history','recent','oracle'):
        for i in range(40):
            p=SOURCE/'runs'/method/f'tape{i}.json';k=p.relative_to(ROOT).as_posix()
            assert sha(p)==expected[k];frozen[k]=expected[k]
    write(OUT/'entry.json',dict(bindings=frozen,posthoc_explanatory_only=True,new_executions=0,G8_original=False))
    rows=[];totals=Counter()
    try:
        for i in range(40):
            a,b,h=(trace(method,i) for method in ('recent','oracle','history'))
            row=dict(index=i,metrics_equal=a['metrics']==b['metrics'],packet_outcomes_equal=a['packet_outcomes']==b['packet_outcomes'],
                     decode_sequences_equal=a['actual_decodes']==b['actual_decodes'],
                     action_differences=sum(x['action']!=y['action'] for x,y in zip(a['actions'],b['actions'])),
                     action_differences_from_history=sum(x['action']!=y['action'] for x,y in zip(a['actions'],h['actions'])))
            assert row['metrics_equal'] and row['packet_outcomes_equal'] and row['decode_sequences_equal'] and row['action_differences']==0
            totals['recent_oracle_equal_coordinates']+=1;totals['equal_decisions']+=128
            totals['changed_coordinates_vs_history']+=row['action_differences_from_history']>0
            totals['decision_differences_vs_history']+=row['action_differences_from_history'];rows.append(row)
        write(OUT/'exact_equivalence.json',dict(completed=True,summary=dict(totals),rows=rows,
              scope='finite policy/model/development trajectories; not a global optimality claim',new_executions=0,G8_original=False))
    finally:seal(OUT,frozen)
    verify(read(OUT/'delivery_manifest.json')['bindings']);print(dict(totals),flush=True)


if __name__=='__main__':main()
