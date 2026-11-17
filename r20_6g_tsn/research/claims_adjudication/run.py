import sys
import json
from copy import deepcopy
from pathlib import Path
from datetime import datetime,timezone
from r20_6g_tsn.research.innovation_behavior.common import ROOT,REPO,read,sha,mismatches

OUT=ROOT/'artifacts/g8_claims_adjudication'
E6=ROOT/'artifacts/innovation_behavior_risk'
CONFIG=ROOT/'configs/g8_claims_closure_v1.json'
DOC=ROOT/'docs/G8_FORMAL_ADJUDICATION.md'
ORIGINAL=ROOT/'artifacts/stage8/G8_review.json'

def write(name,obj):
    p=OUT/name;p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x',encoding='utf-8') as f:
        json.dump(obj,f,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False);f.write('\n')

def assess(c,package,claims,blockers,review,diagnostic,completion,original,live):
    selected={r['id']:r for r in claims}
    criteria={
        'original_G8_failed_preserved':original['passed'] is False and c['original_G8_must_remain_false'],
        'explicit_version_and_adoption_scope':c['id']=='G8-CLAIMS-CLOSURE-v1' and bool(c['adoption_authorization']),
        'G1_G7_valid':all(live['gates'].values()) and live['stage7_bindings_verified'],
        'review_package_complete':package['status']=='ready_for_formal_review' and package['evidence_pipeline_passed'] and not blockers['submission_blockers'],
        'full_independent_E6_review':review['passed'] and completion['complete'] and completion['baseline_units']==9 and completion['probe_units']==54 and completion['probe_state_rows']==414720 and completion['teacher_replays']==3,
        'accepted_claims_within_evidence':set(c['accepted_claim_ids'])=={'M1','V1','V2','V3','V4','R1','R4'} and all(selected[i]['status'] in c['accepted_statuses'] for i in c['accepted_claim_ids']),
        'unsupported_goals_explicitly_not_certified':set(c['not_certified_claim_ids'])=={'M2','M3','V5','V6','R2','R3','N1'} and len(blockers['original_innovation_blockers'])==3 and not package['original_innovation_passed'],
        'prior_benefits_and_No_Go_preserved':package['original_No_Go_preserved'] and all(diagnostic[k] is False for k in ('learning_benefit','amortization_benefit','closed_loop_benefit','RL_independent_necessity')),
        'historical_exception_disclosed_not_repaired':len(blockers['historical_exceptions'])==1 and blockers['historical_exceptions'][0]['path']==c['known_history_exception'] and blockers['historical_exceptions'][0]['repaired'] is False and blockers['historical_exceptions'][0]['excluded_as_sole_scientific_source'],
        'no_G8_or_execution_unlock':all(c[k] is False for k in ('G8_global_flag','training_permission','V3','Stage8C5')) and package['G8'] is False and package['training_permission'] is False,
        'zero_new_execution_authority':all(c[k]==0 for k in ('new_experiments','new_training','held_out_semantic_reads')) and all(completion[k]==0 for k in ('policy_updates','persistent_updates','held_out_semantic_reads','perturbed_checkpoints_saved')),
    }
    return dict(passed=all(criteria.values()),criteria=criteria)

def tests(c,inputs):
    assert assess(c,**inputs)['passed']
    cases=[]
    def reject(name,container,key,value):
        cc=deepcopy(c);ii=deepcopy(inputs)
        if container=='config':cc[key]=value
        else:ii[container][key]=value
        assert not assess(cc,**ii)['passed'],name
        cases.append(name)
    reject('original_failure_cannot_be_reclassified','original','passed',True)
    reject('no_training_unlock','config','training_permission',True)
    reject('no_V3_unlock','config','V3',True)
    reject('no_Stage8C5_unlock','config','Stage8C5',True)
    reject('no_bare_G8_promotion','config','G8_global_flag',True)
    reject('no_unverified_E6_acceptance','review','passed',False)
    reject('no_incomplete_probes','completion','probe_units',53)
    reject('no_RL_gain_by_claim_revision','diagnostic','learning_benefit',True)
    reject('no_original_innovation_pass_by_closure','package','original_innovation_passed',True)
    reject('no_unknown_information_certified','config','accepted_claim_ids',c['accepted_claim_ids']+['M2'])
    reject('no_remaining_submission_blocker','blockers','submission_blockers',['unknown_integrity'])
    reject('no_new_experiment_authority','config','new_experiments',1)
    return dict(passed=True,cases=cases,positive_case='claim_scoped_closure_only')

def live_status():
    from r20_6g_tsn.check_migration import load_stage_status,verified_gate
    from r20_6g_tsn.verification.stage7_readiness import verified_stage7
    status=load_stage_status()
    return dict(gates={'G'+str(i):verified_gate(i,status) for i in range(1,8)},stage7_bindings_verified=verified_stage7())

def inputs():
    return dict(package=read(E6/'G8_review_package.json'),claims=read(E6/'contribution_matrix.json'),
        blockers=read(E6/'blockers.json'),review=read(E6/'review.json'),diagnostic=read(E6/'diagnostic_conclusion.json'),
        completion=read(E6/'completion.json'),original=read(ORIGINAL),live=live_status())

def seal_inputs():
    e=read(E6/'evidence_manifest.json');b={**e['files'],**e['source_and_input_bindings']};ext=e['external_runtime_bindings']
    assert not mismatches(b,ext)
    paths=list(Path(__file__).parent.glob('*.py'))+[CONFIG,DOC,ORIGINAL,E6/'evidence_manifest.json',
        ROOT/'docs/execution_20260930/stage_status.json',ROOT/'artifacts/stage7/G7_review.json']
    status=read(ROOT/'docs/execution_20260930/stage_status.json')
    for gate in ('G1','G2','G3','G4','G5','G6','G7'):
        receipt=ROOT/status['gates'][gate]['evidence_path'];paths.append(receipt)
        for name in read(receipt).get('input_hashes',{}):
            p=ROOT/name
            if not p.exists():p=REPO/name
            assert p.is_file(),str(p)
            paths.append(p)
    b.update({p.relative_to(REPO).as_posix():sha(p) for p in paths})
    return b,ext

def verify():
    e=read(OUT/'evidence_manifest.json');bad=mismatches({**e['files'],**e['source_and_input_bindings']},e['external_runtime_bindings']);assert not bad,bad
    c=read(CONFIG);ii=inputs();expected=assess(c,**ii);decision=read(OUT/'decision.json')
    assert expected['passed'] and decision['criteria']==expected['criteria']
    assert decision['G8_original'] is False and decision['G8'] is False and decision['G8_claims_closure'] is True
    assert decision['adoption_status']=='adopted' and decision['original_receipt_sha256']==sha(ORIGINAL)
    assert decision['permissions']==dict(training=False,V3=False,Stage8C5=False,new_RL_search=False,held_out_development=False)
    print(dict(read_only=True,claim_scoped_closure_passed=True,original_G8=False,
        workspace_bindings=len(e['files'])+len(e['source_and_input_bindings']),external_bindings=len(e['external_runtime_bindings']),mismatches=[]))

def main():
    if '--verify' in sys.argv:verify();return
    b,ext=seal_inputs();c=read(CONFIG);ii=inputs();result=assess(c,**ii)
    assert result['passed'],result
    write('entry.json',dict(id=c['id'],utc=datetime.now(timezone.utc).isoformat(),bindings=b,external_runtime_bindings=ext,
        authorization=c['adoption_authorization'],existing_artifacts_will_not_be_modified=True))
    write('design_tests.json',tests(c,ii));write('live_G1_G7_verification.json',ii['live'])
    decision=dict(id=c['id'],decision='accepted_claim_scoped_research_closure',adoption_status='adopted',
        utc=datetime.now(timezone.utc).isoformat(),passed=True,criteria=result['criteria'],
        G1_G7=True,G8=False,G8_original=False,G8_claims_closure=True,
        original_innovation_verified=False,three_independent_original_innovations_certified=False,
        original_receipt_path=ORIGINAL.relative_to(REPO).as_posix(),original_receipt_sha256=sha(ORIGINAL),
        accepted_claims=[r for r in ii['claims'] if r['id'] in c['accepted_claim_ids']],
        not_certified_claims=[r for r in ii['claims'] if r['id'] in c['not_certified_claim_ids']],
        original_scientific_blockers=ii['blockers']['original_innovation_blockers'],
        historical_exceptions=ii['blockers']['historical_exceptions'],
        permissions=dict(training=False,V3=False,Stage8C5=False,new_RL_search=False,held_out_development=False),
        title_retained=True,title_scope='结构指导机制及其有效性边界研究，不预设稳定优越性',
        current_scope_review_pending=False,old_E6_pending_status_is_historical=True,
        learning_benefit=False,amortization_benefit=False,closed_loop_benefit=False,RL_independent_necessity=False)
    write('decision.json',decision)
    write('review.json',dict(passed=True,criteria_recomputed=assess(c,**inputs())==result,
        original_receipt_unchanged=sha(ORIGINAL)==decision['original_receipt_sha256'],
        prior_seal_mismatches=mismatches(b,ext),historical_failure_not_reversed=True,original_G8=False))
    assert not mismatches(b,ext)
    write('completion.json',dict(complete=True,formal_scope_adoption=True,new_experiments=0,new_training=0,
        held_out_semantic_reads=0,original_receipts_modified=0,original_G8=False,claim_scoped_closure=True))
    files={p.relative_to(REPO).as_posix():sha(p) for p in OUT.rglob('*') if p.is_file()}
    write('evidence_manifest.json',dict(files=files,source_and_input_bindings=b,external_runtime_bindings=ext,
        original_G8=False,claim_scoped_closure_passed=True))
    verify()

if __name__=='__main__':main()
