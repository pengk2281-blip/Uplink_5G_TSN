"""Reconstruct the two registered initializations; no training or new seed."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from collections import Counter,defaultdict
import statistics as st
from tools.audit_stage8b_idle import OLD,OUT,read,write,native_observation
from rl_training.vq_native_runtime import NativeRL


def run():
    init={s:NativeRL(seed=s) for s in [42,7]};before={s:a.parameter_digest() for s,a in init.items()}
    counters=defaultdict(Counter);margins=defaultdict(lambda:defaultdict(list));cross=defaultdict(Counter)
    for path in sorted((OLD/'development/replays').glob('*_NEW_*.json')):
        r=read(path);s=r['policy_seed'];actor=init[s]
        for j,row in enumerate(r['active_observations'][:-1]):
            o=native_observation(row)
            if not any(o.action_mask[1:]):continue
            action,_,_,aux=actor.act(o,deterministic=True);last=r['active_cost_steps'][j]['action']
            other_seed=7 if s==42 else 42;other=init[other_seed].act(o,deterministic=True)[0]
            cross[str(s)]['current_windows']+=1
            cross[str(s)][f'initial_seed{s}_idle']+=action==0
            cross[str(s)][f'initial_seed{other_seed}_idle']+=other==0
            if last==0:
                cross[str(s)]['last_checkpoint_idle_windows']+=1
                cross[str(s)][f'other_initial_seed{other_seed}_idle_on_last_idle']+=other==0
            counters[str(s)]['windows_with_candidates']+=1
            counters[str(s)]['reconstructed_initial_idle']+=action==0
            counters[str(s)]['last_checkpoint_idle']+=last==0
            if last==0:
                counters[str(s)]['final_idle_also_initial_idle']+=action==0
                counters[str(s)]['newly_acquired_idle_preference']+=action!=0
                logits=[u+v for u,v in zip(aux['u'],aux['v'])]
                m=max(logits[a] for a in range(1,5) if o.action_mask[a])
                margins[str(s)]['initial_gap_on_final_idle'].append(logits[0]-m)
                parts=r['policy_components'][j];lg=[u+v for u,v in zip(parts['u'],parts['v'])]
                margins[str(s)]['final_gap_on_final_idle'].append(lg[0]-max(lg[a] for a in range(1,5) if o.action_mask[a]))
    unchanged=all(a.updates==0 and before[s]==a.parameter_digest() for s,a in init.items())
    v=dict(counts={s:dict(c) for s,c in counters.items()},
        margins={s:{k:dict(mean=st.mean(v),min=min(v),max=max(v)) for k,v in m.items()} for s,m in margins.items()},
        reconstructed_initialization_digests=before,models_unchanged=unchanged,optimizer_steps=0,
        cross_seed_initialization_on_identical_instantaneous_observations={s:dict(d) for s,d in cross.items()},
        scope='Same final-policy instantaneous observations; deterministic seed initialization reconstructed using unchanged runtime, not an archived initial checkpoint or original gradient history.',
        proves_training_trajectory_root_cause=False)
    write(OUT/'initialization_review.json',v);print(__import__('json').dumps(v,indent=2));return v


if __name__=='__main__':run()
