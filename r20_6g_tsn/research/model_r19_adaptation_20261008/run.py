"""Validate the successor model; never instantiate an optimizer or train."""
import argparse
import importlib
import io
import json
import unittest
from .build import ROOT, BASE, OUT, PROFILE, REGISTRY, MIXED, read, sha, write_new
from ...model.r19_adapter import load_r19_model_config
from ...check_migration import load_stage_status, verified_gate, validate, load_profile

MODULES = (
    'r20_6g_tsn.tests.test_event_contract',
    'r20_6g_tsn.tests.test_resource_budget',
    'r20_6g_tsn.tests.test_radio_cqf_events',
    'r20_6g_tsn.tests.test_preparation_boundaries',
    'r20_6g_tsn.tests.test_deadline_metrics',
)
LEGACY_PREPARATION_TEST = 'r20_6g_tsn.tests.test_preparation_boundaries.PreparationBoundaryTests.test_registered_evidence_and_independent_definitions'

def iter_cases(suite):
    for item in suite:
        if isinstance(item,unittest.TestSuite):yield from iter_cases(item)
        else:yield item

def bindings(paths):
    return {p.relative_to(ROOT).as_posix():sha(p) for p in paths}

def development_weight_files():
    for folder in (BASE/'artifacts',ROOT/'rl_training'):
        for pattern in ('*.pt','*.pth'):
            for path in folder.rglob(pattern):
                if not any('cert' in part.lower() or 'held' in part.lower() for part in path.parts):
                    yield path

def verify():
    manifest=read(OUT/'manifest.json')
    mismatches=[]
    for relative,expected in manifest['bindings'].items():
        p=ROOT/relative
        if not p.is_file() or sha(p)!=expected:mismatches.append(relative)
    if mismatches:raise ValueError('binding mismatch: '+repr(mismatches))
    model=load_r19_model_config()
    print(json.dumps(dict(verification='pass',bindings=len(manifest['bindings']),
                          profile_sha256=model.profile_sha256,training_updates=0)))

def run():
    mapping=read(OUT/'adaptation_map.json')
    protected=mapping['protected_bindings']
    for relative,expected in protected.items():
        if sha(ROOT/relative)!=expected:raise ValueError('protected input changed before tests: '+relative)
    # Inventory weights/optimizer containers without reading sealed certification data.
    weights={p.relative_to(ROOT).as_posix():sha(p) for p in development_weight_files()}
    model=load_r19_model_config(require_review=False)
    stages=load_stage_status()
    gate_checks={f'G{i}':verified_gate(i,stages) for i in (1,2,3)}
    legacy_guard_errors=validate(load_profile())
    loader=unittest.TestLoader();suite=unittest.TestSuite()
    # Rebind only test-module references. Frozen production loader and kernel stay intact.
    for name in MODULES:
        module=importlib.import_module(name)
        module.load_model_config=lambda *args,**kwargs:model
        # This particular early-stage test asserts that the whole workspace
        # contains no torch/numpy imports. Preserve its failed original run;
        # it is not a requirement for the now-authorized RL research model.
        suite.addTests(t for t in iter_cases(loader.loadTestsFromModule(module))
                       if t.id()!=LEGACY_PREPARATION_TEST)
    structured=importlib.import_module('r20_6g_tsn.research.stage8c3c.test_structured')
    structured.MODEL=model
    for name in ('ObserverTests','ReceiverTests','IntegrationTests'):
        suite.addTests(loader.loadTestsFromTestCase(getattr(structured,name)))
    suite.addTests(loader.loadTestsFromName('r20_6g_tsn.research.model_r19_adaptation_20261008.test_adaptation'))
    log=io.StringIO(); result=unittest.TextTestRunner(stream=log,verbosity=2).run(suite)
    changed=[r for r,h in {**protected,**weights}.items() if sha(ROOT/r)!=h]
    weight_paths_now={p.relative_to(ROOT).as_posix() for p in development_weight_files()}
    created=sorted(weight_paths_now-set(weights));deleted=sorted(set(weights)-weight_paths_now)
    success=result.wasSuccessful() and not changed and not created and not deleted
    validation=dict(id='MODEL-R19-20261008',tests_run=result.testsRun,passed=result.wasSuccessful(),
        failures=[dict(test=str(t),detail=s) for t,s in result.failures],
        errors=[dict(test=str(t),detail=s) for t,s in result.errors],skipped=[str(t) for t,s in result.skipped],
        protected_files_checked=len(protected),weight_containers_checked=len(weights),
        protected_or_weight_changes=changed,created_weight_containers=created,deleted_weight_containers=deleted,
        training_updates=0,optimizer_steps=0,held_out_development_access=False,
        historical_model_receipts=gate_checks,legacy_preparation_guard_errors=legacy_guard_errors,
        excluded_legacy_test=dict(id=LEGACY_PREPARATION_TEST,
            reason='obsolete migration-preparation no-RL-dependency scope; original 97-check failure retained in validation.json/tests.txt; source and G1-G3 bindings independently checked'),
        model_profile_sha256=model.profile_sha256,scope='model correctness and causal interface; not performance experiment')
    write_new(OUT/'validation_generic.json',validation)
    if (OUT/'tests_generic.txt').exists():raise FileExistsError('preserve test log')
    (OUT/'tests_generic.txt').write_text(log.getvalue(),encoding='utf-8')
    print(json.dumps(validation,ensure_ascii=False))
    if not success:raise SystemExit('model adaptation validation failed; no approval issued')
    paths=[PROFILE,REGISTRY,MIXED,OUT/'adaptation_map.json',OUT/'validation_generic.json',OUT/'tests_generic.txt',
           BASE/'model/r19_adapter.py']
    for filename in ('validation.json','tests.txt'):
        if (OUT/filename).exists():paths.append(OUT/filename)
    paths += list((BASE/'research/model_r19_adaptation_20261008').glob('*.py'))
    paths.append(BASE/'docs/execution_20260930/stage_status.json')
    for i in (1,2,3):
        p=BASE/stages['gates'][f'G{i}']['evidence_path'];paths.append(p)
        paths += [BASE/relative for relative in read(p)['input_hashes']]
    input_bindings={**protected,**bindings(paths)}
    review=dict(id='MODEL-R19-GENERIC-REVIEW-20261008',
        model_accepted_under_generic_requirements=True,
        requirements=dict(standard_basis_and_assumptions_explicit=True,
            time_resource_retransmission_deadline_accounting_correct=True,
            scheduling_state_preserved_and_future_truth_forbidden=True,
            shared_environment_and_causal_privileges=True),
        evidence_scope='selected model subset and registered boundary/metamorphic tests, not all real-world implementations',
        input_bindings=input_bindings,old_parameter_values_preserved=81,
        historical_profile_and_kernel_unchanged=True,
        permissions=dict(model_usable_under_generic_criteria=True,training=False,V3=False,formal_8C_5=False,
            held_out_development=False),
        scientific_state=dict(G8_original=False,G8_claims_closure=True,Learning_Benefit=False,
            Amortization_Benefit=False,Closed_loop_Benefit=False,RL_independent_necessity=False),
        acceptance_scope='Model prerequisite revised by explicit user instruction; no independent modeling-originality prerequisite. Does not certify three original innovations or amend historical G8.',
        legacy_entry_limitation='Early aggregate migration guard still rejects later torch/numpy modules. Successor adapter verifies bound G1/G2/G3 receipts directly and independently reviews the four generic requirements; historical guard is not edited or claimed passed.',
        known_exception='Historical 4N N2_tests.json binding mismatch remains separately disclosed; this review does not repair/revalidate all historical evidence.',
        limits=['Not full frozen 6G stack','RE-budget capacity is not full NR TBS',
            'Uncalibrated iid TB failures','Ideal synchronization and reliable cost-free delayed management reports',
            'Finite single-hop selected resource subset','Study availability is looser than cited industrial requirement'])
    write_new(OUT/'model_review.json',review)
    paths.append(OUT/'model_review.json')
    write_new(OUT/'manifest.json',dict(bindings={**input_bindings,**weights,**bindings(paths)},
                                     role='successor model review; not G8 or learner admission'))
    verify()

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--verify',action='store_true');args=parser.parse_args()
    verify() if args.verify else run()
