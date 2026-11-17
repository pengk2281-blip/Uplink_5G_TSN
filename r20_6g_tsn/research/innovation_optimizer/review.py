import sys
from itertools import product
from .common import *


def verify_seal():
    e=read(OUT/'evidence_manifest.json');b={**e['files'],**e['source_and_input_bindings']}
    bad=[p for p,h in b.items() if sha(REPO/p)!=h]+[p for p,h in e['external_runtime_bindings'].items() if sha(Path(p))!=h]
    assert not bad,bad
    print(dict(read_only=True,workspace_bindings=len(b),external_bindings=len(e['external_runtime_bindings']),mismatches=bad))


def main():
    if '--verify' in sys.argv:verify_seal();return
    import torch
    from .run import evaluate
    from r20_6g_tsn.research.innovation_gradient.review import near
    c=read(CONFIG);torch.set_num_threads(c['threads']);tol=c['numeric_identity_tolerance']
    assert read(OUT/'design_tests.json')['passed'] and not integrity()
    data=torch.load(OLD/'teacher_data.pt',map_location='cpu',weights_only=False)
    roots,choices=load_roots(read(ROOT/'configs/innovation_gradient_audit.json'))
    a=read(OUT/'analysis.json');seen=set()
    for q in a['cells']:
        key=q['variant'],q['seed'];assert key not in seen;seen.add(key)
        full=read(OUT/f'cells/{key[0]}_seed{key[1]}.json')
        assert full['sampler']['checkpoint_rng_bytes_verified']==[3,6] and full['sampler']['optimizer_steps_accounted']==240
        assert full['summary']['errors']==72 and full['summary']['controls']==2
        assert full['original_last_configuration']=='prospective-v2/dev-stress'
        assert full['memory_hash_before']==full['memory_hash_after']
        assert full['original_reward_used']==(key[0]=='B4') and not full['own_trajectory_gradients_recovered'] and not full['PPO_gradient_recovered']
        for r in full['rows']:
            if r['target']==r['selected']:assert r['margin']==0 and all(d==0 for d in r['directions'].values())
        near(summary(full['rows'],c),full['summary'],tol)
        slim={k:v for k,v in full.items() if k not in ('rows','last_static_gradient','last_Adam_vector','hypothetical_next_static_Adam_vector')}
        near(slim,q,tol);near(full,evaluate(*key,data,roots,choices,c),tol)
        print('reviewed',*key,flush=True)
    assert seen==set(product(c['variants'],c['seeds']))
    done=read(OUT/'completion.json');assert done['complete'] and done['root_cells']==666 and done['G8'] is False
    assert all(done[k]==0 for k in ('policy_updates','environment_steps','held_out_reads')) and not integrity()
    write('review.json',dict(passed=True,checks=['all_9_models_and_666_projections_recomputed','sampler_bytes_match_checkpoints3_and6',
        'E3_plain_CE_directions_restored','last_static_component_original_coefficients','original_CPU_Adam_settings_and_formula',
        'correct_controls_and_summaries','unrecoverable_full_gradients_disclosed','full_memory_and_input_hashes_unchanged',
        'zero_research_updates_environment_and_certification_reads'],input_mismatches=[]))
    files={p.relative_to(REPO).as_posix():sha(p) for p in OUT.rglob('*') if p.is_file()};entry=read(OUT/'entry.json')
    write('evidence_manifest.json',dict(files=files,source_and_input_bindings=entry['bindings'],external_runtime_bindings=entry['external_runtime_bindings'],diagnostic_only=True,G8=False))
    verify_seal()


if __name__=='__main__':main()
