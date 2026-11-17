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
    from rl_training.stage8c4n_learning import torch,Learner
    from r20_6g_tsn.research.innovation_gradient.review import near
    c=read(CONFIG);torch.set_num_threads(1);data=torch.load(ROOT/'artifacts/stage8c4n/teacher_data.pt',map_location='cpu',weights_only=False)
    assert read(OUT/'design_tests.json')['passed'] and not integrity()
    scores={sid:read(OUT/f'scores/{sid.split("/")[-1]}.json') for sid in c['train_configs']}
    for rows in scores.values():
        for r in rows:
            gs=[]
            for dx,du in zip(r['delta_X'],r['delta_U']):
                g=sum((F(v['Z'])*F(x)-(F(v['Y'])*F(y)/v['period']**2 if v['Y'] is not None else 0) for v,x,y in zip(r['debt'],dx,du)),F(0))
                gs.append(str(g))
            assert gs==r['guidance']
    pairs=read(OUT/'pairs.json');assert pairs==make_pairs(scores,data,c)
    analysis=read(OUT/'analysis.json');seen=set()
    for r in analysis['cells']:
        key=r['variant'],r['seed'];assert key not in seen;seen.add(key)
        cp=Learner.load(ROOT/f'artifacts/stage8c4n/{key[0]}/seed{key[1]}/checkpoint6.pt');before=memory_hash(cp,torch)
        a,norms=matrix(cp.policy,pairs,data,torch);saved=np.load(OUT/f'cells/{key[0]}_seed{key[1]}.npz')
        assert np.max(np.abs(a-saved['A']))<=1e-10 and np.max(np.abs(np.array(norms)-saved['jacobian_norms']))<=1e-10
        raw=np.array(read(E4/f'cells/{key[0]}_seed{key[1]}.json')['last_Adam_vector'])
        assert np.max(np.abs(raw/np.linalg.norm(raw)-saved['raw_unit']))<=1e-10
        near(quality(a,saved['raw_unit'],saved['projected'],saved['dual'],c),r['quality'],1e-10)
        assert before==memory_hash(cp,torch)==r['memory_hash_before']==r['memory_hash_after']
        print('reviewed',*key,flush=True)
    assert seen==set(product(c['variants'],c['seeds']))
    assert analysis['all_nine_candidate_feasibility_pass']==all(r['quality']['candidate_pass'] for r in analysis['cells'])
    restore=read(OUT/'restorations.json');assert len(restore)==3 and all(r['full_inputs_actions_events_endpoint_restored'] and r['full_FLUSH'] for r in restore)
    done=read(OUT/'completion.json');assert done['complete'] and done['teacher_decisions']==7680 and done['G8'] is False
    assert all(done[k]==0 for k in ('policy_updates','learned_policy_replays','new_random_tapes','held_out_reads')) and not integrity()
    write('review.json',dict(passed=True,checks=['all_training_states_restored','all_VQ_O_guidance_recomputed','all_protected_pairs_and_exact_dedup_recomputed',
        'all_nine_full_parameter_Jacobians_recomputed','sealed_E4_raw_direction_restored','dual_KKT_and_gate_recomputed',
        'all_model_memories_unchanged','zero_training_new_tapes_and_certification'],input_mismatches=[]))
    files={p.relative_to(REPO).as_posix():sha(p) for p in OUT.rglob('*') if p.is_file()};e=read(OUT/'entry.json')
    write('evidence_manifest.json',dict(files=files,source_and_input_bindings=e['bindings'],external_runtime_bindings=e['external_runtime_bindings'],
        diagnostic_only=True,G8=False,training_permission=False))
    verify_seal()


if __name__=='__main__':main()
