"""Seal the successor report separately; do not rewrite the execution manifest."""
import argparse
from .run import ROOT,OUT,read,sha,write

def main(verify=False):
    if verify:
        m=read(OUT/'delivery_manifest.json')
        bad=[p for p,h in m['bindings'].items() if not (ROOT/p).is_file() or sha(ROOT/p)!=h]
        if bad:raise ValueError(bad)
        d=read(OUT/'decision.json')
        print(dict(read_only=True,bindings=len(m['bindings']),mismatches=0,
                   model_trust_in_registered_scope=d['trustworthy_for_registered_VQ_guided_RL_experiments'],
                   G8_original=False,training_permission=False));return
    initial=read(OUT/'manifest.json')
    assert not [p for p,h in initial['bindings'].items() if sha(ROOT/p)!=h]
    review=read(OUT/'second_review.json');assert review['passed']
    assert not review['audit_weight_containers']
    write('review_execution_notes.json',dict(
        first_execution='188/194 pass, six temporary-directory PermissionError, followed by missing teacher variant KeyError before any replay; original logs and code preserved',
        completion='same tests, same inputs and budget; audit-local temporary directory and B0 teacher reader correction only',
        second_review_first_execution='KeyError source_files: audit passed study profile to legacy migration validator; no output created',
        second_review_correction='use legacy load_profile() and its list return type; original audit code preserved',
        model_or_learning_code_modified=False,training_updates=0))
    write('code_review.json',dict(
        standard_basis='six bound R19 sources and explicit selected component conditions; R20 background, IEEE CQF and research assumptions are distinct',
        actual_path=['model/event_engine.py','adapters/scheduler_adapter.py','structured_rl/receiver.py',
                     'structured_rl/observer.py','structured_rl/transitions.py','research/stage8c4h/runtime.py',
                     'research/stage8c4n/runtime.py','research/stage8c4n/structure.py','rl_training/stage8c4n_learning.py'],
        reviewed=['integer clocks and event ordering','physical legality/resource validation',
                  'feedback then retransmission preparation','CQF and inclusive application deadline',
                  'reported VQ and private receiver separation','late versus undelivered accounting',
                  'immutable public state and O probability branches','same environment versus deliberate feature/mask ablations',
                  'labels after causal outcomes and student label-free forward','historical profile versus explicit R19 injection'],
        remaining_limits=['N=0 aggregate metric ZeroDivisionError outside current registered traces',
                          'obsolete global dependency guard and old default entry refusal',
                          'R19 migration opt-in, old Stage5 trace remains profile bound',
                          'known historical 4N N2_tests binding mismatch',
                          'partial observation and lossy learned feature pooling',
                          'uncalibrated failure/feedback/report assumptions and finite O scope'],
        passed_for='registered single-cell single-hop finite mixed-flow development experiments only',
        does_not_certify=['full 6G protocol stack','all historical evidence','universal Markov sufficiency',
                         'physical deployment reliability','RL benefit','three original innovations','G8 success']))
    report=ROOT/'docs/reports/MODEL_TRUST_FULL_AUDIT_20261008.md'
    paths=[p for p in OUT.rglob('*') if p.is_file()]
    paths+=list((ROOT/'r20_6g_tsn/research/model_trust_audit_20261008').glob('*.py'))+[report]
    bindings={**initial['bindings'],**{p.relative_to(ROOT).as_posix():sha(p) for p in paths}}
    write('delivery_manifest.json',dict(bindings=bindings,
        mutable_navigation_excluded='CURRENT_DELIVERY.md',
        retains_execution_manifest=True,G8_original=False,training_permission=False))
    print('DELIVERY SEALED',len(bindings),'bindings')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--verify',action='store_true');main(p.parse_args().verify)
