"""Conditional FDRS paper reimplementation, NOT fidelity approval or Stage6.

python -m baseline_training.train_fdrs
Uses the shared G4 kernel exclusively. Unresolved paper choices are in the
bound contract; successful training cannot itself certify those choices.
"""
from copy import deepcopy
import argparse
from collections import deque
import hashlib
import json
from pathlib import Path
import random
import sys
import platform
import torch
from .fdrs_runtime import MonotonicMixer
from r20_6g_tsn.baselines.fdrs_contract import CONFIG_PATH, load_contract
from r20_6g_tsn.baselines.fdrs_policy import PaperFDRS
from r20_6g_tsn.adapters.gateway_offset_adapter import GatewayScheduledSimulator
from r20_6g_tsn.model.config import load_model_config
from r20_6g_tsn.model.traffic import PacketSpec

ROOT=Path(__file__).resolve().parents[1]
OUTPUT=ROOT/'r20_6g_tsn/artifacts/stage5/core_fidelity/training'


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')


def make_dataset(config, settings):
    rng=random.Random(settings['seed']['value'])
    slots=settings['clock_slots_per_episode']['value']
    end=slots*config.cqf_cycle_ticks
    # Every generated packet completes its radio/deadline horizon inside T.
    generations=tuple(range(0,end-config.deadline_ticks+1,config.traffic_period_ticks))
    episodes=[]
    for e in range(settings['episodes']['value']+settings['evaluation_episodes']['value']):
        packets=[dict(packet_id=f'p{i:03d}',generation_tick=t,
                      deadline_duration_ticks=config.deadline_ticks,payload_bytes=config.payload_bytes)
                 for i,t in enumerate(generations)]
        outcomes={p['packet_id']:[rng.random() >= float(config.tb_failure_probability)
                                  for _ in range(config.max_attempts)] for p in packets}
        episodes.append(dict(packets=packets,outcomes=outcomes,episode=e,
                             split='train' if e<settings['episodes']['value'] else 'held_out'))
    return dict(profile_sha256=config.profile_sha256,seed=settings['seed']['value'],
                random_process='pre-generated iid, keyed packet/attempt; policy never gets future branches',
                horizon_ticks=end,episodes=episodes)


def rollout(config, episode, policy):
    sim=GatewayScheduledSimulator(config,policy,episode['outcomes'])
    sim.add_trace(tuple(PacketSpec(**p) for p in episode['packets']))
    sim.run()
    return sim


def training_records(policy,sim,settings):
    """Retrospective outcome labels; never exposed to an acting injector.

    The paper does not specify maturity of |F_SUC_t| in a delayed event model.
    This is a recorded reproduction assumption, not a claim about author code.
    """
    records=[]
    for sample in policy.samples:
        record=dict(sample)
        record['state']=[*sample['observation'],sample['tick']/(settings['clock_slots_per_episode']['value']*sim.config.cqf_cycle_ticks)]
        record['reward']=int(sim.packets[sample['packet_id']].on_time)
        record['terminal']=bool(sample['predicted_constraint_violation'])
        if record['terminal']:
            record['reward']-=settings['termination_reward']['value']
        records.append(record)
        if record['terminal']:
            break
    if records and not records[-1]['terminal']:
        records[-1]['reward']+=settings['done_reward']['value']
        records[-1]['terminal']=True
    return records


def bellman_targets(rewards, terminal, next_values, gamma):
    return rewards+gamma*(1-terminal)*next_values


class Learner:
    """Shared injector plus QMIX; literal target max, no Double-Q substitution."""
    def __init__(self,policy,settings):
        self.network=policy.learner.network
        self.settings=settings
        self.mixer=MonotonicMixer(5+policy.gateway_horizon)
        self.target=deepcopy(self.network)
        self.target_mixer=deepcopy(self.mixer)
        self.parameters=list(self.network.parameters())+list(self.mixer.parameters())
        self.optimizer=torch.optim.RMSprop(self.parameters,lr=settings['learning_rate']['value'],
            alpha=settings['rms_alpha']['value'],eps=settings['rms_eps']['value'])
        self.updates=0
        self.syncs=0

    def update(self,replay,rng):
        choices=[(e,i) for e in replay for i in range(len(e))]
        batch=self.settings['batch_size']['value']
        if len(choices)<batch:
            return None
        chosen=rng.sample(choices,batch)
        lengths=[i for e,i in chosen]
        length=max(lengths)+2
        inputs=torch.zeros(batch,length,self.network.encoder.in_features)
        states=torch.zeros(batch,2,self.mixer.weights1[0].in_features)
        actions=[]; rewards=[];terminal=[]
        for b,(e,i) in enumerate(chosen):
            for t in range(min(len(e),i+2)):
                inputs[b,t]=torch.tensor(e[t]['input'])
            states[b,0]=torch.tensor(e[i]['state'])
            states[b,1]=torch.tensor(e[i+1]['state']) if i+1<len(e) else states[b,0]
            actions.append(e[i]['action_index']);rewards.append(e[i]['reward']);terminal.append(e[i]['terminal'])
        # Reconstruct history under CURRENT weights, never replay stale hidden states.
        # Prefix gradients are detached explicitly (documented replay assumption).
        h=torch.zeros(batch,128); ht=h.clone()
        qchosen=torch.zeros(batch,1);qnext=torch.zeros(batch,1)
        for t in range(length):
            q,h=self.network(inputs[:,t],h.detach())
            with torch.no_grad():
                qt,ht=self.target(inputs[:,t],ht)
            at=torch.tensor([i==t for i in lengths])
            nxt=torch.tensor([i+1==t for i in lengths])
            qa=q.gather(1,torch.tensor(actions).unsqueeze(1))
            qchosen=torch.where(at.unsqueeze(1),qa,qchosen)
            qnext=torch.where(nxt.unsqueeze(1),qt.max(-1,keepdim=True).values,qnext)
        predicted=self.mixer(qchosen,states[:,0])
        with torch.no_grad():
            future=self.target_mixer(qnext,states[:,1])
            target=bellman_targets(torch.tensor(rewards).float().unsqueeze(1),
                torch.tensor(terminal).float().unsqueeze(1),future,self.settings['gamma']['value'])
        loss=(predicted-target).square().mean()
        self.optimizer.zero_grad();loss.backward()
        grad=torch.nn.utils.clip_grad_norm_(self.parameters,self.settings['gradient_clip']['value'])
        self.optimizer.step();self.updates+=1
        if self.updates%self.settings['target_period']['value']==0:
            self.target.load_state_dict(self.network.state_dict())
            self.target_mixer.load_state_dict(self.mixer.state_dict());self.syncs+=1
        return dict(loss=float(loss.detach()),gradient_norm=float(grad),update=self.updates)

    def checkpoint(self,policy,path,episode,kind):
        torch.save(dict(injector=self.network.state_dict(),mixer=self.mixer.state_dict(),
            target_injector=self.target.state_dict(),target_mixer=self.target_mixer.state_dict(),
            optimizer=self.optimizer.state_dict(),horizon=policy.gateway_horizon,updates=self.updates,
            episode=episode,kind=kind,contract_sha256=digest(CONFIG_PATH),
            torch_rng=torch.get_rng_state(),policy_rng=policy.learner.rng.getstate()),path)
        return digest(path)


def train(settings,config,dataset,interpretation,output):
    output.mkdir(parents=True,exist_ok=True)
    seed=settings['seed']['value']; rng=random.Random(seed)
    torch.use_deterministic_algorithms(True)
    policy=PaperFDRS(interpretation,seed=seed)
    learner=Learner(policy,settings)
    initial=learner.checkpoint(policy,output/'initial.pt',-1,'initial')
    replay=deque();buffer_count=0; decisions=0;logs=[];best_score=None
    for ep in dataset['episodes'][:settings['episodes']['value']]:
        current=PaperFDRS(interpretation,seed=seed+ep['episode'])
        current.learner.network.load_state_dict(learner.network.state_dict())
        current.epsilon=max(settings['epsilon_min']['value'],
            settings['epsilon_start']['value']-(settings['epsilon_start']['value']-settings['epsilon_min']['value'])
            *decisions/settings['epsilon_anneal_decisions']['value'])
        sim=rollout(config,ep,current)
        records=training_records(current,sim,settings); decisions+=len(records)
        if records:
            replay.append(records);buffer_count+=len(records)
            while buffer_count>settings['replay_capacity']['value']:
                buffer_count-=len(replay.popleft())
        score=sum(s['reward'] for s in records)
        if best_score is None or score>best_score:
            best_score=score
            best_sha=learner.checkpoint(policy,output/'best.pt',ep['episode'],'best_training_episode_return')
            best_episode=ep['episode']
        # The score belongs to rollout weights BEFORE this gradient update.
        update=learner.update(replay,rng)
        logs.append(dict(episode=ep['episode'],epsilon=current.epsilon,decisions=len(records),
                         replay_transitions=buffer_count,return_value=score,metrics=sim.metrics(),update=update))
        if (ep['episode']+1)%100==0:
            print(interpretation,ep['episode']+1,'episodes',learner.updates,'updates',flush=True)
    last=learner.checkpoint(policy,output/'last.pt',logs[-1]['episode'],'last')
    evaluations=[]
    for ep in dataset['episodes'][settings['episodes']['value']:]:
        evaluation=PaperFDRS(interpretation,seed=seed,checkpoint=output/'last.pt')
        sim=rollout(config,ep,evaluation)
        evaluations.append(dict(episode=ep['episode'],metrics=sim.metrics(),
                                gateway_offsets=[s['offset'] for s in evaluation.samples]))
    write(output/'logs.json',logs);write(output/'held_out_evaluation.json',evaluations)
    result=dict(status='trained_conditional_reimplementation_NOT_fidelity_certificate',interpretation=interpretation,
        episodes=len(logs),updates=learner.updates,target_syncs=learner.syncs,decisions=decisions,
        initial_sha256=initial,last_sha256=last,best_sha256=best_sha,best_episode=best_episode,
        best_selection='training episode return; NOT evaluation ranking',deployment_checkpoint='last.pt',
        evaluation_episodes=len(evaluations),contract_sha256=digest(CONFIG_PATH),dataset_sha256=digest(OUTPUT/'dataset.json'),
        reset='recurrent state, previous action and matrix reset per episode',
        weights_author_origin=False,full_resume_supported=False,
        resume_limit='optimizer/targets/RNG saved; replay and sampler not serialized; exact resume unsupported',
        future_information_at_execution=False,virtual_queue_innovation=False,
        assumptions=list(settings['unknowns']))
    write(output/'manifest.json',result)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--interpretation',choices=['interpretation_A','interpretation_B','both'],default='both')
    args=parser.parse_args()
    config=load_model_config();settings=load_contract()
    code_paths=[Path(__file__),Path(__file__).with_name('fdrs_runtime.py'),CONFIG_PATH,
         ROOT/'r20_6g_tsn/baselines/fdrs_contract.py',ROOT/'r20_6g_tsn/baselines/fdrs_policy.py',
         ROOT/'r20_6g_tsn/adapters/gateway_offset_adapter.py']
    code_hashes={str(p.relative_to(ROOT)):digest(p) for p in code_paths}
    OUTPUT.mkdir(parents=True,exist_ok=True)
    write(OUTPUT/'config.json',settings)
    dataset=make_dataset(config,settings);write(OUTPUT/'dataset.json',dataset)
    write(OUTPUT/'runtime.json',dict(python=sys.version,executable=sys.executable,torch=torch.__version__,
        platform=platform.platform(),threads=1,device='cpu',deterministic_algorithms=True))
    interpretations=settings['matrix_interpretations'] if args.interpretation=='both' else [args.interpretation]
    results=[train(settings,config,dataset,i,OUTPUT/i) for i in interpretations]
    if code_hashes!={str(p.relative_to(ROOT)):digest(p) for p in code_paths}:
        raise RuntimeError('training source changed during run; no reproducibility certificate written')
    write(OUTPUT/'summary.json',dict(results=results,code_hashes=code_hashes))
    return 0


if __name__=='__main__':
    raise SystemExit(main())
