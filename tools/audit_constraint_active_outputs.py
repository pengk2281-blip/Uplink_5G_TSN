"""Post-training complete-input and strategy-response audit, no retraining."""
from dataclasses import asdict
from fractions import Fraction
import json
import math
from r20_6g_tsn.experiments.stage8_constraint_active import OUT,protocol,bindings,load_cases
from r20_6g_tsn.experiments.stage7_suite import load_suite
from r20_6g_tsn.experiments.stage8_constraint_final import read
from r20_6g_tsn.experiments.run_stage7 import portable,digest
from r20_6g_tsn.rl.interfaces import Observation
from r20_6g_tsn.verification.stage7_integrity import WORKSPACE,sha,write
from r20_6g_tsn.verification.validate_stage8_constraint_active import independent
from rl_training.constraint_active_runtime import ActivePPO


def run():
    p=protocol();_,official=load_suite();active=load_cases(OUT/'evaluation_dataset.json')
    from r20_6g_tsn.model.config import load_model_config
    c=load_model_config()
    cases=[(s,c,False) for s,_,_ in active]+[(s,model,True) for s,model,*_ in official]
    frozen=read(WORKSPACE/'artifacts/stage7/evaluation/review.json')['shared_environment_fingerprints']
    fingerprints=[];denominators=[];decisions=batches=proxy_errors=0;files=[]
    for s,model,is_official in cases:
        radio=set(packet.packet_id for packet in s.packets)-set(dict(s.gateway_entries))
        for seed in p['seeds']:
            for arm in p['arms']:
                path=OUT/'evaluation/replays'/f'{s.name}_{arm}_{seed}.json';r=read(path);files.append(path)
                actual=dict(packet_specs=[portable(asdict(packet)) for packet in s.packets],
                    TB_outcomes=s.outcome_mapping(),gateway_entries=dict(s.gateway_entries),
                    integer_model=r['effective_integer_config'],evaluation_seed=0)
                if is_official:fingerprints.append(digest(actual)==frozen[s.name]['PPO_without_VQ'])
                recorded=[pid for row in r['proxy_settlements'] for pid in row['packet_ids']]
                denominators.append(set(recorded)==radio and len(recorded)==len(set(recorded)))
                check=independent(r,model);decisions+=check['decisions'];batches+=check['batches'];proxy_errors+=check['proxy_disagreements']
    probes={}
    for seed in p['seeds']:
        arm='L2_Z';folder=OUT/'training'/arm/f'seed{seed}';actor=ActivePPO.load(folder/'last.pt',expected_bindings=bindings(arm))
        rows=[]; flips=0;total=0;diffsum=0.;eps_high=0
        for name in p['primary_templates']:
            for trace_seed in p['evaluation_trace_seeds']:
                path=OUT/'evaluation/replays'/f'active_{name}_trace{trace_seed}_{arm}_{seed}.json';r=read(path)
                for obs in r['active_observations'][:-1]:
                    if sum(obs['mask'][1:])<2 or not any(obs['features'][31:35]):continue
                    o=Observation(obs['tick'],tuple(obs['features']),tuple(obs['mask']),tuple(x['packet_id'] for x in obs['candidates']),'audit')
                    zero=Observation(o.tick,o.features[:31]+(0.,)*4+o.features[35:],o.action_mask,o.candidate_ids,o.opportunity_id)
                    ps=actor.probabilities(o);pzero=actor.probabilities(zero)
                    changed=max(range(5),key=lambda i:ps[i])!=max(range(5),key=lambda i:pzero[i])
                    flips+=changed;total+=1;diffsum+=sum(abs(a-b) for a,b in zip(ps,pzero))
                    if changed and len(rows)<8:rows.append(dict(scenario=path.name,tick=o.tick,weights=obs['weights'],probabilities=list(ps),zero=list(pzero)))
        manifests=read(folder/'manifest.json')['rows']
        losses=[abs(log['constraint_loss']) for row in manifests for log in row['updates']]
        probes[str(seed)]=dict(multicandidate_nonzero_history_states=total,history_zero_argmax_flips=flips,
            mean_probability_L1_difference=diffsum/total if total else 0.,
            maximum_observed_constraint_loss=max(losses),examples=rows,
            interpretation='Same actor numeric-input intervention, not causal performance benefit')
    result=dict(passed=all(fingerprints) and all(denominators) and proxy_errors==0,
        official_environment_input_matches=len(fingerprints),all_official_input_matches=all(fingerprints),
        checked_replay_denominators=len(denominators),all_proxy_denominators_match=all(denominators),
        independently_recomputed_decisions=decisions,independently_recomputed_batches=batches,
        proxy_disagreements=proxy_errors,policy_probes=probes,
        replay_hashes={path.relative_to(WORKSPACE).as_posix():sha(path) for path in files})
    write(OUT/'output_audit.json',result)
    print(json.dumps({k:v for k,v in result.items() if k!='replay_hashes'},ensure_ascii=False,indent=2))


if __name__=='__main__':run()
