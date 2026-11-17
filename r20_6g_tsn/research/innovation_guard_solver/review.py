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
    from r20_6g_tsn.research.innovation_gradient.review import near
    c=read(CONFIG);a=read(OUT/'analysis.json');assert read(OUT/'design_tests.json')['passed'] and not integrity()
    seen=set()
    for r in a['cells']:
        key=r['variant'],r['seed'];assert key not in seen;seen.add(key)
        log=read(OUT/f'logs/{key[0]}_seed{key[1]}.json')
        if r['computed']:
            assert log['returncode']==0 and not log['timed_out']
            inp=PARENT/f'cells/{key[0]}_seed{key[1]}.npz';s=np.load(inp);o=np.load(OUT/f'cells/{key[0]}_seed{key[1]}.npz')
            assert sha(inp)==r['input_sha_before']==r['input_sha_after']
            q=quality(s['A'],s['raw_unit'],o['projected'],o['dual'],c);obj=objectives(s['A'],s['raw_unit'],o['projected'],o['dual'])
            near(q,r['quality'],c['identity_tolerance']);near(obj,r['objectives'],c['identity_tolerance'])
            assert abs(r['scipy_residual_norm']-obj['projected_norm'])<=c['identity_tolerance'] and obj['gap_identity_residual']<=c['identity_tolerance']
            assert r['maxiter']==8988 and r['parameter_count']==2305 and r['original_pair_count']==2996
            assert np.isfinite(o['projected']).all() and np.isfinite(o['dual']).all()
        else:assert log['timed_out'] or log['returncode']!=0
    assert seen==set(product(c['variants'],c['seeds']))
    assert a['all_nine_candidate_feasibility_pass']==all(r['computed'] and r['quality']['candidate_pass'] for r in a['cells'])
    assert a['G8'] is False and a['training_permission'] is False and a['original_E5_N1_failure_preserved']
    done=read(OUT/'completion.json');assert done['complete'] and done['solver_attempts']==9
    assert all(done[k]==0 for k in ('policy_updates','environment_steps','teacher_replays','held_out_reads')) and not integrity()
    write('review.json',dict(passed=True,checks=['same_parent_input_hashes_and_gate','all_nine_single_attempt_logs','all_primal_dual_KKT_recomputed',
        'NNLS_residual_and_equivalence_gap_identity','failure_timeout_accounting','all_cells_gate_recomputed',
        'no_policy_updates_environment_replays_certification','original_parent_failure_and_evidence_unchanged'],input_mismatches=[]))
    e=read(OUT/'entry.json');files={p.relative_to(REPO).as_posix():sha(p) for p in OUT.rglob('*') if p.is_file()}
    write('evidence_manifest.json',dict(files=files,source_and_input_bindings=e['bindings'],external_runtime_bindings=e['external_runtime_bindings'],
        engineering_only=True,G8=False,training_permission=False))
    verify_seal()


if __name__=='__main__':main()
