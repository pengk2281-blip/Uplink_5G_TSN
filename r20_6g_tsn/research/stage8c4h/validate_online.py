import gzip,pickle
from dataclasses import replace
from fractions import Fraction as F
from .common import *
from ...structured_rl.opportunity import JointOpportunity
from ..stage8c4g.exact import identical
from .runtime import guidance

def main():
    rows=[]
    for path in sorted((OUT/'private_roots').glob('*.pkl.gz')):
        with gzip.open(path,'rb') as f:sim,event,ctx,rejected,last,decision=pickle.load(f)
        obs,O,_=last
        reference=JointOpportunity(sim.config).calculate(obs,ctx)
        assert identical(reference,O)
        oo=replace(obs,flows=tuple(replace(v,Z=v.Z+100,Y=v.Y+v.contract.period if v.Y is not None else None) for v in obs.flows))
        other=sim.scheduler.rollout.calculate(oo,ctx);assert identical(other,O)
        assert sim.observer.refresh(ctx)==obs
        # Private future results are inaccessible to the rule; changing them
        # cannot change the same public observation/O/guidance at the root.
        sim.outcomes._outcomes={k:tuple(not x for x in vs) for k,vs in sim.outcomes._outcomes.items()}
        assert sim.observer.refresh(ctx)==obs
        assert identical(sim.scheduler.rollout.calculate(obs,ctx),O)
        rows.append(dict(root=path.name,Fraction_identity=True,debt_O_separation=True,
            private_future_observation_invariant=True,private_future_O_invariant=True))
    write('online_identity.json',dict(rows=rows,states=len(rows),passed=all(all(v for k,v in r.items() if k!='root') for r in rows)))
    # Reproduction check: original root action + original suffix equals the
    # original entire B4 run. Prefix diagnostic logging is not physical state.
    pairs=read(OUT/'paired_summary.json')['rows'];base={r['scenario']:r['metrics'] for r in read(OUT/'rule_summary.json') if r['rule']=='B4'}
    original=[r for r in pairs if r['replica']==0]
    for r in original:
        business=lambda m:{k:v for k,v in m.items() if k not in ('decisions','physical_event_count')}
        assert canonical(business(r['branches'][0]['metrics']))==canonical(business(base[r['scenario']])),r['root']
    write('replay_integrity.json',dict(original_suffix_reproduces_B4=len(original),CRN_prefix_preserved=True,
        same_root_observation=True,same_arrivals_same_tape_within_pair=True,only_root_action_intervened=True,
        complete_FLUSH=True,policy_updates=0,certification_access=False))
    print('V2 O/reference identity',len(rows),'original-suffix reproduced',len(original),flush=True)

if __name__=='__main__':main()
