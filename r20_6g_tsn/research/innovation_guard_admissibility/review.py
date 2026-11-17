import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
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
    import numpy as np
    from rl_training.stage8c4n_learning import torch,Learner,phash
    from r20_6g_tsn.research.innovation_gradient.review import near
    from .run import logits
    c=read(CONFIG);torch.set_num_threads(1);a=read(OUT/'analysis.json');assert read(OUT/'design_tests.json')['passed'] and not integrity()
    data=torch.load(ROOT/'artifacts/stage8c4n/teacher_data.pt',map_location='cpu',weights_only=False);pairs=read(E5/'pairs.json')
    for r in a['early_unique_cells']:
        v,seed,k=r['variant'],r['seed'],r['checkpoint'];log=read(OUT/f'logs/{v}_seed{seed}_checkpoint{k}.json')
        if not r['computed']:
            assert log['timed_out'] or log['returncode']!=0;continue
        assert log['returncode']==0 and not log['timed_out']
        cp=Learner.load(ROOT/f'artifacts/stage8c4n/{v}/seed{seed}/checkpoint{k}.pt');before=memory_hash(cp,torch)
        m,norms=matrix(cp.policy,pairs,data,torch);u,n,kind=early_direction(cp,k,data,c);s=np.load(OUT/f'early/{v}_seed{seed}_checkpoint{k}.npz')
        assert np.max(np.abs(u-s['raw_unit']))<=c['identity_tolerance'] and abs(n-r['raw_direction_norm'])<=c['identity_tolerance']
        near(quality(m,u,s['projected'],s['dual'],c),r['quality'],c['identity_tolerance'])
        assert int((m@s['projected']>c['positive_pair_direction_tolerance']).sum())==r['positive_protected_pairs']
        assert r['early_pass']==(r['quality']['candidate_pass'] and r['positive_protected_pairs']>0)
        assert before==memory_hash(cp,torch)==r['memory_hash_before']==r['memory_hash_after']
        print('reviewed early',v,seed,k,flush=True)
    aliases=read(OUT/'initial_aliases.json')
    for seed in c['seeds']:
        for v in c['variants']:assert phash(Learner.load(ROOT/f'artifacts/stage8c4n/{v}/seed{seed}/checkpoint0.pt').policy)==aliases['policy_hashes'][str(seed)][v]
    assert len(a['early_unique_cells'])==12 and len(a['early_nominal_cells'])==18
    for r in a['early_nominal_cells']:
        source=next(x for x in a['early_unique_cells'] if (x['variant'],x['seed'],x['checkpoint'])==(r['representative'],r['seed'],r['checkpoint']))
        assert r['early_pass']==source['early_pass']
    offsets={sid:j*2560 for j,sid in enumerate(data['perconfig'])};idx=np.array([offsets[p['representative']['config']]+p['representative']['record_index'] for p in pairs])
    t=np.array([p['target'] for p in pairs]);j=np.array([p['competitor'] for p in pairs]);seen=set()
    for r in a['finite_cells']:
        v,seed=r['variant'],r['seed'];seen.add((v,seed));cp=Learner.load(ROOT/f'artifacts/stage8c4n/{v}/seed{seed}/checkpoint6.pt');before=memory_hash(cp,torch)
        base_logits=logits(cp.policy,data,None,c);baseline=base_logits[idx,t]-base_logits[idx,j]
        s=np.load(OUT/f'finite/{v}_seed{seed}.npz');assert np.max(np.abs(baseline-s['baseline']))<=c['identity_tolerance']
        e=np.load(E5/f'cells/{v}_seed{seed}.npz');fixed=np.load(S1/f'cells/{v}_seed{seed}.npz')
        raw=np.array(read(ROOT/f'artifacts/innovation_optimizer_audit/cells/{v}_seed{seed}.json')['last_Adam_vector']);scale=float(np.linalg.norm(raw))
        for q in r['records']:
            name=q['direction'];alpha=q['multiplier'];delta=fixed['projected']*scale if name=='projected' else raw
            params={};offset=0
            for key,p in cp.policy.named_parameters():
                n=p.numel();params[key]=p.detach().clone()+alpha*torch.tensor(delta[offset:offset+n].reshape(p.shape),dtype=torch.float64);offset+=n
            z=logits(cp.policy,data,params,c);margin=z[idx,t]-z[idx,j];key=f'{name}_{alpha}'
            linear=alpha*e['jacobian_norms']*(e['A']@delta)
            assert np.max(np.abs(margin-s[key]))<=c['identity_tolerance'] and np.max(np.abs(linear-s[key+'_linear']))<=c['identity_tolerance']
            near(margin_changes(baseline,margin,linear,pairs,c),{k:v for k,v in q.items() if k not in ('direction','multiplier')},c['identity_tolerance'])
        assert before==memory_hash(cp,torch)==r['memory_hash_before']==r['memory_hash_after']
        print('reviewed finite',v,seed,flush=True)
    assert seen==set(product(c['variants'],c['seeds']))
    assert a['early_gate']==all(r['early_pass'] for r in a['early_nominal_cells']) and a['finite_gate']==all(r['finite_pass'] for r in a['finite_cells'])
    assert a['necessary_conditions_pass']==(a['early_gate'] and a['finite_gate']) and not a['training_permission'] and a['G8'] is False
    done=read(OUT/'completion.json');assert done['complete'] and done['functional_parameter_probes']==54
    assert all(done[k]==0 for k in ('policy_optimizer_updates','persistent_parameter_updates','environment_steps','held_out_reads')) and not integrity()
    write('review.json',dict(passed=True,checks=['all_early_directions_Jacobians_KKT_recomputed','initial_shared_policy_aliases_verified',
        'all_54_functional_finite_probes_recomputed','step_scales_and_first_order_units_verified','all_margin_decreases_and_config_counts_recomputed',
        'all_gates_recomputed','model_memory_and_inputs_unchanged','zero_training_environment_and_certification'],input_mismatches=[]))
    e=read(OUT/'entry.json');files={p.relative_to(REPO).as_posix():sha(p) for p in OUT.rglob('*') if p.is_file()}
    write('evidence_manifest.json',dict(files=files,source_and_input_bindings=e['bindings'],external_runtime_bindings=e['external_runtime_bindings'],
        training_permission=False,G8=False,diagnostic_only=True))
    verify_seal()


if __name__=='__main__':main()
