"""Canonical JSON reload equality; retain the erroneous type-sensitive check."""
import copy
import json
from tools.replay_constraint_active_compact import rollout,cases
from r20_6g_tsn.experiments.stage8_constraint_active import OUT,protocol,bindings
from r20_6g_tsn.experiments.stage8_constraint_final import read
from r20_6g_tsn.experiments.run_stage8 import normalized
from r20_6g_tsn.experiments.run_stage7 import digest,portable
from r20_6g_tsn.verification.stage7_integrity import write,sha
from rl_training.constraint_active_runtime import ActivePPO


def repeat(seed):
    s,c,t,*_=cases()[0];rows=[]
    for arm in protocol()['arms']:
        path=OUT/'evaluation/replays'/f'{s.name}_{arm}_{seed}.json';r=read(path)
        fresh=rollout(s,c,t,arm,ActivePPO.load(OUT/'training'/arm/f'seed{seed}/last.pt',expected_bindings=bindings(arm)))
        expected={k:v for k,v in r.items() if k not in ('template','trace_seed','policy_seed','audit','causal_audit')}
        a,b=normalized(expected),normalized(fresh)
        differing=[k for k in a if a[k]!=b[k]]
        canonical_equal=portable(a)==portable(b)
        # Adversarial action perturbation must not disappear in canonicalization.
        corrupted=copy.deepcopy(b)
        corrupted['rl_steps'][0]['action']=(corrupted['rl_steps'][0]['action']+1)%5
        assert digest(a)!=digest(corrupted)
        assert digest({'p':[(.1,.9)]})==digest({'p':[[.1,.9]]})
        row=dict(seed=seed,arm=arm,expected_sha256=digest(a),reloaded_sha256=digest(b),canonical_equal=canonical_equal,
            noncanonical_different_fields=differing,replay_sha256=sha(path),checkpoint_sha256=sha(OUT/'training'/arm/f'seed{seed}/last.pt'))
        if not canonical_equal or differing!=['policy_probabilities']:raise ValueError('real reload discrepancy')
        rows.append(row)
    write(OUT/f'evaluation/reload_seed{seed}.json',dict(passed=all(r['canonical_equal'] for r in rows),rows=rows))
    print(f'seed{seed} all5 checkpoint reloads canonically identical',flush=True)


def merge():
    ev=read(OUT/'evaluation/review.json');rows=[]
    before=OUT/'evaluation/reload_representation_error.json'
    if before.exists():raise ValueError('reload correction already applied')
    write(before,dict(previous_review_sha256=sha(OUT/'evaluation/review.json'),raw_reload_checks=ev['reload_checks'],
        error='JSON lists compared against in-memory tuples under type-sensitive equality; no model change'))
    for seed in protocol()['seeds']:rows.extend(read(OUT/f'evaluation/reload_seed{seed}.json')['rows'])
    if len(rows)!=25 or not all(r['canonical_equal'] for r in rows):raise ValueError('incomplete reload')
    ev.update(passed=ev['same_environment'] and ev['independent_counts']['proxy_errors']==0,
        reload_checks=[r['canonical_equal'] for r in rows],reload_canonical_evidence='reload_review.json')
    write(OUT/'evaluation/reload_review.json',dict(passed=True,rows=rows,
        scope='new inference replays, no repeated training; same data/actions/metrics/probabilities after canonical JSON conversion'))
    write(OUT/'evaluation/review.json',ev)
    print(json.dumps(dict(passed=ev['passed'],reloads=len(rows))))


if __name__=='__main__':
    import sys
    repeat(int(sys.argv[2])) if sys.argv[1]=='seed' else merge()
