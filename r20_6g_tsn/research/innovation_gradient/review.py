"""Recompute all frozen derivatives and seal the diagnostic evidence."""
import sys
from itertools import product
from .common import *


def verify_seal():
    e=read(OUT/'evidence_manifest.json');b={**e['files'],**e['source_and_input_bindings']}
    bad=[p for p,h in b.items() if sha(REPO/p)!=h]
    assert not bad,bad
    print(dict(read_only=True,bindings=len(b),mismatches=bad))


def near(a,b,tol):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:near(a[k],b[k],tol)
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b):near(x,y,tol)
    elif isinstance(a,float):assert abs(a-b)<=tol,(a,b)
    else:assert a==b,(a,b)


def main():
    if '--verify' in sys.argv:verify_seal();return
    from rl_training.stage8c4n_learning import torch
    from .run import evaluate
    c=read(CONFIG);torch.set_num_threads(c['threads']);tol=c['numeric_identity_tolerance']
    assert read(OUT/'design_tests.json')['passed']
    assert not integrity()
    data=torch.load(REPO/c['dataset'],map_location='cpu',weights_only=False);roots,choices=load_roots(c)
    e1=read(ROOT/'artifacts/innovation_readiness_diagnostic/checkpoint_diagnosis.json')
    old={(q['variant'],q['seed'],q['checkpoint']):q for q in e1}
    a=read(OUT/'analysis.json');assert len(a['cells'])==9
    seen=set()
    for q in a['cells']:
        key=q['variant'],q['seed'];assert key not in seen;seen.add(key)
        full=read(OUT/f'cells/{key[0]}_seed{key[1]}.json')
        near(q,{k:v for k,v in full.items() if k not in ('rows','global_gradient','configuration_gradients')},tol)
        assert abs(full['global_gradient_norm']-old[key+(c['checkpoint'],)]['teacher_CE_gradient_norm'])<=tol
        assert full['summary']['errors']==72 and full['summary']['correct_controls']==2
        for row in full['rows']:
            assert abs(row['global_direction']-sum(row['configuration_directions'].values())/3)<=tol
            if row['selected']==row['target']:
                assert row['margin']==row['margin_gradient_norm']==row['global_direction']==row['self_direction']==0
            else:assert row['margin']<=0 and row['own_global_cosine'] is not None
        near(full['summary'],aggregate(full['rows'],c),tol)
        recomputed=evaluate(*key,data,roots,choices,c)
        near(full,recomputed,tol)
        print('reviewed',*key,flush=True)
    assert seen==set(product(c['variants'],c['seeds']))
    d=read(OUT/'completion.json')
    assert d['complete'] and d['cells']==9 and d['root_cells']==666 and d['teacher_rows']==7680
    assert all(d[k]==0 for k in ('policy_updates','environment_steps','held_out_reads'))
    assert d['G8'] is False and d['memory_hashes_unchanged'] and not integrity()
    write('review.json',dict(passed=True,checks=['preregistered_all_9_final_models_and_74_roots','E2_inputs_choices_probabilities_restored',
        'all_666_derivatives_recomputed','E1_static_gradient_norm_restored','configuration_and_direction_decomposition',
        'correct_zero_margin_controls','class_CE_gradient_identity','all_summaries_recomputed','full_memory_and_input_hashes_unchanged',
        'zero_updates_environment_and_certification_reads'],input_mismatches=[]))
    files={p.relative_to(REPO).as_posix():sha(p) for p in OUT.rglob('*') if p.is_file()}
    write('evidence_manifest.json',dict(files=files,source_and_input_bindings=read(OUT/'entry.json')['bindings'],diagnostic_only=True,G8=False))
    verify_seal()


if __name__=='__main__':main()
