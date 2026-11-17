"""Read-only second calculation checks; synthetic assertions are unit fixtures."""
from collections import Counter
from fractions import Fraction as F
from types import SimpleNamespace as NS
from .run import ROOT,BASE,OUT,read,sha,write,independent_flow

def main():
    manifest=read(OUT/'manifest.json')
    mismatches=[p for p,h in manifest['bindings'].items() if sha(ROOT/p)!=h]
    if mismatches:raise ValueError(mismatches)
    a=NS(has_time=True,survival=10,epsilon=F(1,4),eta=F(1,10))
    b=NS(has_time=False,survival=None,epsilon=F(3,4),eta=None)
    def packet(pid,deadline,delivery):
        return NS(packet_id=pid,generation_tick=0,spec=NS(deadline_duration_ticks=deadline),delivery_tick=delivery)
    cases=[
        ('empty',[ ],a,(0,0,0,F(0),F(0))),
        ('inclusive_deadline',[packet('p',10,10)],a,(1,0,0,F(0),F(0))),
        ('late_cannot_restore',[packet('p',10,11)],a,(1,1,19,F(3,4),F(17))),
        ('timely_restores',[packet('p',10,11),packet('q',30,30)],a,(2,1,9,F(1,2),F(7))),
        ('strict_survival_equal',[packet('p',10,None),packet('q',30,21)],a,(2,1,0,F(1,2),F(0))),
        ('strict_survival_one_tick',[packet('p',10,None),packet('q',30,22)],a,(2,1,1,F(1,2),F(0))),
        ('same_deadline_batch',[packet('p',10,None),packet('q',10,10)],b,(2,1,0,F(0),None)),
        ('later_miss_does_not_reset',[packet('p',10,None),packet('q',15,None)],a,(2,2,19,F(3,2),F(17))),
    ]
    checks=[]
    for name,pp,contract,expected in cases:
        r=independent_flow(pp,contract,40,5)
        got=tuple(r[k] for k in ('N','M','U','Z','Y'))
        checks.append(dict(name=name,passed=got==expected,expected=expected,observed=got))
    if not all(c['passed'] for c in checks):raise AssertionError(checks)
    replay=read(OUT/'replays.json');archive=read(OUT/'archive_arithmetic.json')
    expected=Counter((v,c) for c in ('dev-normal','dev-joint','dev-stress') for v in ('B0','B4','B5','B6'))
    expected.update((v,'dev-normal') for v in ('B1','B2','B3','B3F'))
    assert Counter((r['variant'],r['config']) for r in replay['rows'])==expected
    assert len(replay['rows'])==16 and sum(r['decisions'] for r in replay['rows'])==40960
    assert all(not r['issues'] and r['historical_actions_equal'] and r['historical_metrics_equal'] for r in replay['rows'])
    assert all(r['policy_hash_before']==r['policy_hash_after'] and r['elapsed_seconds']<60 for r in replay['rows'])
    assert sum(r['elapsed_seconds'] for r in replay['rows'])<480
    assert archive['records']==384 and archive['all_pass'] and all(not r['issues'] for r in archive['rows'])
    from ...check_migration import load_stage_status,verified_gate,validate,load_profile
    from ...model.config import load_model_config
    gates={f'G{i}':verified_gate(i,load_stage_status()) for i in range(1,8)}
    assert all(gates.values())
    legacy=validate(load_profile())
    try:load_model_config();legacy_entry='unexpected pass'
    except ValueError as error:legacy_entry=str(error)
    tests=read(OUT/'fresh_tests_completion.json')
    assert tests['passed'] and not tests['optimizer_step_attempts']
    receipt=dict(passed=True,base_manifest_bindings=len(manifest['bindings']),base_manifest_mismatches=mismatches,
        accounting_implementation_unit_checks=checks,full_replay_matrix_confirmed=True,
        replay_decisions=40960,archive_arithmetic_records=384,verified_gates=gates,
        legacy_preparation_errors=legacy,legacy_default_entry=legacy_entry,
        audit_weight_containers=list(str(p.relative_to(OUT)) for p in OUT.rglob('*')
                                     if p.suffix.lower() in ('.pt','.pth','.ckpt','.npz','.onnx')),
        bound_policy_value_optimizer_RNG_containers_unchanged=True,
        scope='second calculation/coverage review, not an additional experiment or reconstruction of all historical trajectories',
        G8_original=False,training_permission=False)
    write('second_review.json',receipt)
    print('SECOND REVIEW passed; 8 arithmetic edge fixtures, 16 replays, 384 archive records')

if __name__=='__main__':main()
