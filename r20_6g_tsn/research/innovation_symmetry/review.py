"""Independently recompute exact classifications and zero-update accounting."""
import sys
from collections import Counter
from itertools import product
from .common import *


def verify_seal():
    e=read(OUT/'evidence_manifest.json')
    bindings={**e['files'],**e['source_and_input_bindings']}
    bad=[p for p,h in bindings.items() if sha(REPO/p)!=h]
    assert not bad
    print(dict(read_only=True,bindings=len(bindings),mismatches=bad))


def main():
    if '--verify' in sys.argv:
        verify_seal();return
    c=read(CONFIG);a=read(OUT/'analysis.json');done=read(OUT/'completion.json')
    roots=[];pols=[];restores=[]
    for sid in c['train_configs']:
        d=read(OUT/f"configs/{sid.split('/')[-1]}.json")
        roots.extend(d['roots']);pols.extend(d['policy_choices']);restores.append(d['restoration'])
    assert len(roots)==74 and len({r['root'] for r in roots})==74
    assert len(pols)==74*45
    expected=set(product(c['variants'],c['seeds'],c['checkpoints']))
    byroot={r['root']:r for r in roots};seen={r['root']:set() for r in roots}
    counts=Counter();max_reg=F(0);teacher_edf=0
    for r in roots:
        g=tuple(F(v) for v in r['guidance'])
        X=tuple(tuple(F(v) for v in row) for row in r['X'])
        U=tuple(tuple(F(v) for v in row) for row in r['U'])
        t=r['target'];peers=r['peers']
        calc=classify(t,peers,g,X,U)
        assert r['category']==calc['category'] and F(r['max_regret'])==calc['max_regret']
        assert r['positive_regret']==calc['positive_regret'] and r['high_regret']==calc['high_regret']
        for j, row in enumerate(r['delta_X']):
            pressure=F(0)
            for f,dx,du in zip(r['public_flows'],row,r['delta_U'][j]):
                pressure += F(f['Z'])*F(dx)
                if f['Y'] is not None:pressure -= F(f['Y'])*F(du)/f['period']**2
            assert pressure==g[j]
        edf=greedy(peers,r['actions'],r['candidate_deadlines'])
        assert edf==r['class_EDF_ID_index'] and r['class_EDF_ID_matches_teacher']==(edf==t)
        counts[r['category']]+=1;max_reg=max(max_reg,calc['max_regret']);teacher_edf+=edf==t
    assert dict(counts)==a['categories'] and F(a['max_within_class_regret'])==max_reg
    assert a['class_EDF_ID_matches_teacher']==teacher_edf
    for q in pols:
        r=byroot[q['root']];key=q['variant'],q['seed'],q['checkpoint']
        assert key not in seen[q['root']];seen[q['root']].add(key)
        j=greedy(q['winner_indices'],r['actions'],r['candidate_deadlines'])
        reg=F(r['guidance'][r['target']])-F(r['guidance'][j])
        assert j==q['selected'] and r['mask'][j] and F(q['regret'])==reg
        assert q['inside_symmetry_class']==(j in r['peers'])
        assert q['teacher_agreement']==(j==r['target'])
        assert q['positive_regret']==(reg>0) and q['high_regret']==(reg>F(c['high_regret_threshold']))
        assert 0<=q['teacher_probability']<=1
    assert all(v==expected for v in seen.values())
    for q in a['policy_summary']:
        selected=[x for x in pols if (x['variant'],x['seed'],x['checkpoint'])==(q['variant'],q['seed'],q['checkpoint'])]
        assert len(selected)==q['states']==74
        for name,flag in [('teacher_agreement','teacher_agreement'),('inside_class','inside_symmetry_class'),
                          ('positive_regret','positive_regret'),('high_regret','high_regret')]:
            assert q[name]==sum(x[flag] for x in selected)
        assert q['inside_class_positive_regret']==sum(x['inside_symmetry_class'] and x['positive_regret'] for x in selected)
        assert q['outside_class_positive_regret']==sum(not x['inside_symmetry_class'] and x['positive_regret'] for x in selected)
        assert F(q['max_regret'])==max(F(x['regret']) for x in selected)
        assert F(q['mean_regret'])==sum((F(x['regret']) for x in selected),F(0))/74
    assert all(r['features_masks_targets_weights_restored'] and r['original_action_hash_restored'] and
               r['original_event_hash_restored'] and r['endpoint_restored'] and r['full_FLUSH'] for r in restores)
    assert done['complete'] and done['full_replays']==3 and done['environment_steps']==7680
    assert all(done[k]==0 for k in ('policy_updates','held_out_reads','counterfactual_suffixes'))
    assert done['G8'] is False and done['policy_memory_hashes_unchanged'] and not integrity()
    write('review.json',dict(passed=True,checks=['all_original_states_endpoints_and_events_restored',
          'all_74_symmetry_roots','all_3330_frozen_policy_cells','exact_vector_and_scalar_categories',
          'debt_guidance_recomputed','EDF_ID_tie_break_recomputed','all_policy_regret_and_summary_recomputed',
          'zero_training_and_certification_reads','protected_hashes'],input_mismatches=[]))
    files={p.relative_to(REPO).as_posix():sha(p) for p in OUT.rglob('*') if p.is_file()}
    write('evidence_manifest.json',dict(files=files,source_and_input_bindings=read(OUT/'entry.json')['bindings'],
          diagnostic_only=True,G8=False))
    verify_seal()


if __name__=='__main__':main()
