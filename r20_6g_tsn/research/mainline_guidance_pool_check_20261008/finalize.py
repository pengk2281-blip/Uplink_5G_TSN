import argparse
from collections import Counter
from .run import ROOT,BASE,OUT,CONFIG,read,sha,write
from ..mainline_sample_guidance_v1.common import bound_inputs

def main(verify=False):
    if verify:
        m=read(OUT/'delivery_manifest.json')
        bad=[p for p,h in m['bindings'].items() if not (ROOT/p).is_file() or sha(ROOT/p)!=h]
        assert not bad,bad
        d=read(OUT/'decision.json')
        print(dict(read_only=True,mismatches=0,bindings=len(m['bindings']),decision=d['status'],
            repair_implemented=d['repair_implemented'],training_permission=False,G8_original=False));return
    manifest=read(OUT/'review_manifest.json');assert not [p for p,h in manifest['bindings'].items() if sha(ROOT/p)!=h]
    assert read(OUT/'review.json')['passed']
    # Reconcile direct runtime dependency bindings with their pre-existing seals.
    parent=BASE/'artifacts/mainline_post_trial_readiness_v1/entry.json';historic=read(parent)
    missing=[p for p,h in historic['bindings'].items() if sha(ROOT/p)!=h];assert not missing,missing
    inp,data,pairs,index=bound_inputs();excluded=Counter();states=0;nonidle=[]
    for i,m in enumerate(inp):
        rejected=[a for a,ok in zip(m['actions'],m['mask']) if not ok]
        if rejected:states+=1
        for a in rejected:
            excluded['idle' if a=='idle' else 'packet']+=1
            if a!='idle':nonidle.append(dict(global_index=i,action=a))
    summary=read(OUT/'summary.json');cfg=read(CONFIG)
    assert sum(r['counts']['changed'] for r in summary['rows'])==0
    write('causal_scope.json',dict(
        excluded_present_states=states,excluded_present_actions=dict(excluded),excluded_packets=nonidle,
        all_candidate_action_changes=0,all_candidate_G_regret_increases=0,all_candidate_error_corrections=0,
        checkpoint3_protected_margin_declines=sum(r['margin_violations'] for r in summary['rows'] if r['cell'].endswith('cp3')),
        interpretation='in these 7680 records, removal affects idle context only, not VQ features of an excluded packet; do not infer debt contamination by H-vetoed flows',
        bounds=['margin decline is not a currently changed action or closed-loop harm',
                'no exact alias conflict is not sufficient-state proof',
                'checkpoint0 zero readout compatibility is not positive learning evidence',
                'no new gradient or finite parameter update was executed; effect under fresh training is unknown'],
        historical_source_reconciliation=dict(
            parent=parent.relative_to(ROOT).as_posix(),parent_sha=sha(parent),
            original_pairs_sha=historic['bindings']['r20_6g_tsn/artifacts/innovation_guard_feasibility/pairs.json'],
            actual_pairs_sha=sha(BASE/'artifacts/innovation_guard_feasibility/pairs.json'),
            missing_explicit_direct_pair_binding_in_new_entry=True,
            retained_preexisting_binding_verified=True,
            note='new execution entry omitted direct pairs path; its original pre-existing sealed hash was verified in final review, not recreated from current bytes'),
        output_bytes=sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file()),
        max_output_bytes=cfg['output_bytes']))
    report=ROOT/'docs/reports/VQ_GUIDANCE_EFFECT_CHAIN_20261008.md';assert report.is_file()
    files=[p for p in OUT.rglob('*') if p.is_file()]+list(__import__('pathlib').Path(__file__).parent.glob('*.py'))+[report]
    bindings={**historic['bindings'],**manifest['bindings'],parent.relative_to(ROOT).as_posix():sha(parent),
              **{p.relative_to(ROOT).as_posix():sha(p) for p in files}}
    assert sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file())<cfg['output_bytes']
    write('delivery_manifest.json',dict(bindings=bindings,mutable_navigation_excluded='CURRENT_DELIVERY.md',
        original_history_unchanged=True,conditional_repair_requirement_not_satisfied=True))
    print('DELIVERY SEALED',len(bindings),'bindings; excluded',dict(excluded))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--verify',action='store_true');main(p.parse_args().verify)
