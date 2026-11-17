from fractions import Fraction as F
from pathlib import Path
from time import monotonic
import hashlib
import json
import numpy as np
import torch
from ..g8_three_arm_mvp_v1.core import BASE, ROOT, read, write, sha, Learner, parameter_hash, run
from ..g8_three_arm_mvp_v1.run import verify, seal
from ..g8_three_arm_mvp_review_v1.run import independent, KEYS
from ..g8_bc_reward_contrast_v1.core import CONFIG as TRAIN_CONFIG, BC
from ..g8_three_arm_mvp_v2.run import scenario
from ...structured_rl.contracts import make_contract

OUT = BASE / 'artifacts/g8_stop_calibration_v1'
PARENT = BASE / 'artifacts/g8_bc_continuation_delivery_v1'
RL = BASE / 'artifacts/g8_bc_reward_contrast_v1/aligned'
CLONING = BASE / 'artifacts/g8_bc_continuation_v1'
CONFIG = BASE / 'configs/g8_stop_calibration_v1.json'
PROTO = BASE / 'docs/G8_STOP_CALIBRATION_V1_PROTOCOL.md'


def rational(value):
    return dict(numerator=value.numerator, denominator=value.denominator, decimal=float(value))


def exact_J(trace):
    horizon = trace['metrics']['accounting_tick']
    avg, time = [], []
    for row in trace['metrics']['flows']:
        c = make_contract(row['flow'], row['flow'][0])
        packets = [p for p in trace['packet_outcomes'] if p['flow'] == row['flow']]
        n = len(packets)
        missed = sum(p['delivery'] is None or p['delivery'] > p['deadline'] for p in packets)
        assert n == row['N'] and missed == row['M']
        avg.append(max(F(0), F(missed, n) - c.epsilon))
        if c.has_time:
            time.append(max(F(0), F(row['U_ticks'], horizon) - c.eta))
    j = sum(avg, F(0))/len(avg) + sum(time, F(0))/len(time)
    assert abs(float(j)-trace['metrics']['average_excess']-trace['metrics']['time_excess']) < 1e-14
    return j


def content_hash(tape):
    # IDs/classes differ by partition; these do not determine physical outcomes.
    content = {k:tape[k] for k in ('contracts','packets','private_TB_outcomes','horizon_ticks')}
    return hashlib.sha256(json.dumps(content, sort_keys=True).encode()).hexdigest()


def choose_stop(jobs, episodes, first=0, last=100):
    scores = {ep:sum((sum(jobs[arm][ep][first:last], F(0)) for arm in ('RL','BC')), F(0))/(2*(last-first))
              for ep in episodes}
    selected = min(episodes, key=lambda ep:(scores[ep], ep))
    return selected, {str(ep):rational(value) for ep,value in scores.items()}


def main():
    assert not OUT.exists()
    parent = read(PARENT / 'delivery_manifest.json')
    verify(parent['bindings'])
    frozen = dict(parent['bindings'])
    for path in (PARENT / 'delivery_manifest.json', CONFIG, PROTO, *sorted(Path(__file__).parent.glob('*.py'))):
        frozen[path.relative_to(ROOT).as_posix()] = sha(path)
    config, c = read(CONFIG), read(TRAIN_CONFIG)
    episodes = config['candidate_episodes']
    models = dict(common0=BC)
    for ep in episodes[1:]:
        models[f'RL{ep}'] = RL / f'checkpoint{ep}.pt'
        models[f'BC{ep}'] = CLONING / f'checkpoint{ep}.pt'
    write(OUT / 'entry.json', dict(bindings=frozen, config=config,
        model_sources={name:dict(path=p.relative_to(ROOT).as_posix(),sha256=sha(p)) for name,p in models.items()},
        expected_environment_executions=900, additional_policy_updates=0,
        new_teacher_queries=0, calibration_for_current_seed42=True, G8_original=False))
    begin = monotonic()
    try:
        c = dict(c, environment_seed=config['environment_seed'])
        tapes = []
        for i in range(config['calibration_tapes']):
            s = scenario(c, config['phase'], i)
            s['id'] = s['id'].replace('development/', 'calibration/', 1)
            s['classification'] = 'prospective stopping calibration only; never confirmation; no legacy certification access'
            tapes.append(s)
        old_tapes = read(BASE / 'artifacts/g8_bc_reward_contrast_v1/development_tapes.json')
        more = read(CLONING / 'development_tapes.json')
        past = old_tapes['training'] + old_tapes['evaluation'] + more['evaluation']
        old_hashes = {content_hash(t) for t in past}
        fresh_hashes = [content_hash(t) for t in tapes]
        assert len(set(fresh_hashes)) == 100 and not old_hashes.intersection(fresh_hashes)
        write(OUT / 'calibration_tapes.json', tapes)
        write(OUT / 'partition_check.json', dict(new_content_hashes=fresh_hashes,
            old_training_and_development_tapes_compared=len(past), all_contents_disjoint=True,
            environment_seed=config['environment_seed'], phase=config['phase'],
            confirmation_tapes_generated=0, legacy_certification_read=False))
        rows, exact, policy_hashes = {}, {}, {}
        for name, path in models.items():
            learner = Learner('C', c)
            checkpoint = torch.load(path, map_location='cpu', weights_only=True)
            learner.policy.load_state_dict(checkpoint['policy'])
            policy_hashes[name] = parameter_hash(learner.policy)
            anchor_rng = learner.rng.get_state().clone()
            anchor_action_rng = learner.action_rng.get_state().clone()
            rows[name], exact[name] = [], []
            for i, tape in enumerate(tapes):
                assert monotonic()-begin <= config['wall_seconds']
                _, _, trace = run(tape, learner, greedy=True)
                values, _ = independent(trace)
                j = exact_J(trace)
                values['business_J'] = float(j)
                assert trace['exact_O_calls'] == 0 and learner.policy_steps == 0 and not learner.opt.state
                write(OUT / name / f'tape{i}.json', trace)
                rows[name].append(values)
                exact[name].append(j)
                if (i+1)%25 == 0:
                    print(dict(policy=name,tapes=i+1,seconds=monotonic()-begin),flush=True)
            assert parameter_hash(learner.policy) == policy_hashes[name]
            assert torch.equal(anchor_rng, learner.rng.get_state())
            assert torch.equal(anchor_action_rng,learner.action_rng.get_state())
        jobs = {arm:{ep:exact['common0' if ep == 0 else f'{arm}{ep}'] for ep in episodes} for arm in ('RL','BC')}
        selected, scores = choose_stop(jobs, episodes)
        halves = {f'{a}:{b}':choose_stop(jobs,episodes,a,b)[0] for a,b in config['split_diagnostic']}
        own = {arm:min(episodes,key=lambda ep:(sum(jobs[arm][ep],F(0)), ep)) for arm in ('RL','BC')}
        means = {name:{key:float(np.mean([v[key] for v in rr])) for key in (*KEYS,'business_J')} for name,rr in rows.items()}
        selected_diff = [a-b for a,b in zip(jobs['RL'][selected],jobs['BC'][selected])]
        comparison = dict(mean=rational(sum(selected_diff,F(0))/100),
            RL_better=sum(d<0 for d in selected_diff),RL_worse=sum(d>0 for d in selected_diff),equal=sum(d==0 for d in selected_diff),
            interpretation='selected on these calibration data; not confirmation of method gain')
        answer = dict(means=means, exact_J={name:[rational(j) for j in rr] for name,rr in exact.items()},
            pooled_scores=scores,selected_common_episode=selected,selected_policy_updates=selected*4,
            split_selected_episodes=halves,split_agreement=len(set(halves.values()))==1,
            own_minimum_episodes=own,selected_calibration_comparison=comparison,
            policies_unchanged=True,new_policy_updates=0,new_teacher_queries=0,
            environment_executions=900,seconds=monotonic()-begin,policy_hashes=policy_hashes,
            G8_original=False,independent_confirmation=False)
        write(OUT / 'analysis.json',answer)
        write(OUT / 'frozen_stop.json',dict(schema='G8-common-stop-v1',episode=selected,
            additional_policy_updates=selected*4,additional_states=selected*128,sample_exposures=selected*256,
            criterion=config['selection'],candidates=episodes,calibration_seed42_only=True,
            split_agreement=answer['split_agreement'],must_use_new_policy_seeds_for_stability=True,
            confirmation_must_not_select_checkpoints=True,RL_necessity_certified=False,G8_original=False))
        write(OUT / 'decision.json',dict(execution_passed=True,stop_calibrated=True,
            stop_stability_certified=False,selected_common_episode=selected,
            split_agreement=answer['split_agreement'],independent_confirmation=False,G8_original=False))
        print(dict(selected_common_episode=selected,scores=scores,halves=halves,own=own,means=means,
            selected_comparison=comparison,seconds=answer['seconds']),flush=True)
    except BaseException as exc:
        write(OUT / 'failure.json',dict(error=repr(exc)))
        raise
    finally:
        seal(OUT,frozen)


if __name__ == '__main__':
    torch.set_num_threads(1)
    main()
