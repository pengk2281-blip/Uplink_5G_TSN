import sys
import time
from datetime import datetime, timezone
from .common import *


def freeze():
    if OUT.exists():
        raise FileExistsError('New audit directory already exists; no overwrite or repeat')
    formal=read(ROOT/'artifacts/g8_claims_adjudication/evidence_manifest.json')
    parent=read(PARENT/'entry.json')
    bindings={**formal['files'],**formal['source_and_input_bindings'],**parent['bindings'],
              **read(PARENT/'evidence_manifest.json')['files']}
    ext={**formal['external_runtime_bindings'],**parent['external']}
    paths=list(Path(__file__).parent.glob('*.py'))+[CONFIG,PROTOCOL,
        ROOT/'docs/MAINLINE_NEXT_STEP_PLAN_20261007.md',
        ROOT/'artifacts/g8_claims_adjudication/evidence_manifest.json',PARENT/'entry.json',
        PARENT/'evidence_manifest.json',ROOT/'artifacts/innovation_behavior_risk/evidence_manifest.json',
        ROOT/'artifacts/mainline_boundary_findings_v1/findings.json',
        ROOT/'artifacts/mainline_boundary_findings_v1/evidence_manifest.json',
        ROOT/'docs/MAINLINE_SORTING_AUDIT_ENGINEERING_REPAIR.md',
        ROOT/'artifacts/mainline_sorting_audit_v1/entry.json',
        ROOT/'artifacts/mainline_sorting_audit_v1/design_checks.json',
        ROOT/'artifacts/mainline_sorting_audit_v1/execution_failure.json']
    paths += list((ROOT/'research/mainline_sorting_audit').glob('*.py'))
    for p in paths:
        bindings[p.relative_to(REPO).as_posix()]=sha(p)
    assert not [p for p,h in bindings.items() if sha(REPO/p)!=h]
    assert not [p for p,h in ext.items() if sha(Path(p))!=h]
    assert read(PARENT/'review.json')['passed']
    write('entry.json',dict(config=read(CONFIG),bindings=bindings,external=ext,
        utc=datetime.now(timezone.utc).isoformat(),posthoc=True,frozen_before_new_metrics=True,
        historical_exceptions=read(ROOT/'artifacts/innovation_behavior_risk/entry.json')['historical_exceptions'],
        training_permission=False,original_G8=False))


def verify():
    check_bindings()
    e=read(OUT/'evidence_manifest.json')
    assert not [p for p,h in e['files'].items() if sha(REPO/p)!=h]
    assert read(OUT/'review.json')['passed'] and read(OUT/'completion.json')['complete']
    print(dict(read_only=True,independent_review_passed=True,cells=18,state_rows=138240,
               new_policy_forwards=0,optimizer_step_calls=0,original_G8=False,mismatches=[]))


def main():
    if '--verify' in sys.argv:
        verify();return
    freeze();config=read(CONFIG)
    previous=read(ROOT/'artifacts/mainline_sorting_audit_v1/execution_failure.json')['seconds']
    start=time.monotonic()-previous
    try:
        from .test_metrics import checks
        write('design_checks.json',checks())
        c,data,state=inputs()
        input_rows=[]
        for i,s in enumerate(state):
            input_rows.append(dict(global_index=i,**s['meta'],features=s['demo']['features'],
                weight=s['demo']['weight'],flowids=s['flowids'],exact_debt=s['score']['debt'],
                delta_X=s['score']['delta_X'],delta_U=s['score']['delta_U'],
                original_E2_root=s['root'] is not None,
                original_E2_core=s['is_core']))
        write_rows('inputs.jsonl.gz',input_rows)
        summaries=[]
        expected_x=np.zeros((7680,9,27),dtype=np.float64)
        expected_p=np.zeros((7680,9),dtype=bool);expected_m=expected_p.copy()
        for i,s in enumerate(state):
            n=len(s['demo']['features']);expected_x[i,:n]=s['demo']['features']
            expected_p[i,:n]=True;expected_m[i,:n]=s['demo']['mask']
        for variant in c['variants']:
            for seed in c['seeds']:
                for cp in c['checkpoints']:
                    assert time.monotonic()-start<c['execution_seconds'],'Execution budget exhausted'
                    cell=f'{variant}_seed{seed}_cp{cp}'
                    old=read(PARENT/f'cells/{cell}.json')
                    with np.load(PARENT/f'bundles/{cell}.npz',allow_pickle=False) as a:
                        assert np.array_equal(expected_x,a['dx']) and np.array_equal(expected_p,a['dp'])
                        assert np.array_equal(expected_m,a['dm'])
                        assert a['dt'].tolist()==[s['meta']['target'] for s in state]
                        assert a['dw'].tolist()==[s['demo']['weight'] for s in state]
                        rows=[row_metrics(cell,i,b,z,s,c) for i,(b,z,s) in enumerate(
                            zip(a['logits_before'],a['logits_after'],state))]
                    assert old_counts(rows,[s['meta'] for s in state])==old['behavior']
                    write_rows(f'rows/{cell}.jsonl.gz',rows)
                    summary=dict(cell=cell,variant=variant,seed=seed,checkpoint=cp,
                        original_update=old['original_update'],groups=aggregate(rows),
                        unchanged_source_behavior=True,
                        first_order_changes=old['first_order_changes'],
                        source_finite_objective_before=old['finite_objective_before'],
                        source_finite_objective_after=old['finite_objective_after'])
                    write(f'cells/{cell}.json',summary);summaries.append(summary)
                    print(cell,'worse',summary['groups']['all']['counts']['regret_increase'],
                          'CE',summary['groups']['all']['mean_CE_delta'],flush=True)
        assert len(summaries)==c['expected_cells']
        assert time.monotonic()-start<c['execution_seconds']
        check_bindings()
        write('execution_complete.json',dict(complete=True,cells=len(summaries),state_rows=138240,
            source_states=7680,seconds=time.monotonic()-start,new_policy_forwards=0,new_gradients=0,
            environment_replays=0,exact_O_calls=0,optimizer_step_calls=0,checkpoint_saves=0,
            certification_numeric_reads=0,training_permission=False,original_G8=False,
            raw_source_inputs_bound=True,precise_debt_and_O_taken_from_existing_seal=True))
    except Exception as ex:
        write('execution_failure.json',dict(complete=False,error=repr(ex),seconds=time.monotonic()-start,
                                            stopped=True,training_permission=False,original_G8=False))
        raise


if __name__=='__main__':
    main()
