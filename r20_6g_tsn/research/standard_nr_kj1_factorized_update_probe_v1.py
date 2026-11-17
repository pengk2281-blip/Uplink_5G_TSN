"""Bounded decoder/gradient/cost verification, not a learning experiment."""
import time
ENTER = time.perf_counter()
from collections import Counter
import json
import math
from pathlib import Path
import sys
import traceback
from r20_6g_tsn.research.kj1_durable_meter_v1 import atomic, read, sha

ROOT = Path(__file__).resolve().parents[2]
PREV = ROOT/'r20_6g_tsn/artifacts/standard_nr_kj1_factorized_collection_v2_20261030'
OUT = ROOT/'r20_6g_tsn/artifacts/standard_nr_kj1_factorized_update_probe_v1_20261030'
MODULE = 'r20_6g_tsn.research.standard_nr_kj1_factorized_update_probe_v1'


def freeze():
    if (OUT/'protocol.json').exists():
        raise FileExistsError('one frozen attempt')
    parent = read(PREV/'protocol.json')
    prior = read(PREV/'review.json')
    assert prior['complete'] and not prior['training_ready']
    inputs = dict(parent['inputs'])
    for f in [Path(__file__), ROOT/'r20_6g_tsn/research/standard_nr_kj1_factorized_update_v1.py', OUT/'PLAN.md',
              *[PREV/name for name in ('protocol.json', 'results.json', 'review.json', 'settlement.json',
                'task_cleanup.json', 'replay_manifest.json', 'replay_records.jsonl', 'replay_payloads.bin', 'collection_session.pt')]]:
        inputs[f.relative_to(ROOT).as_posix()] = sha(f)
    for f, digest in inputs.items():
        assert sha(ROOT/f) == digest, f
    p = dict(id='KJ1_FACTORIZED_UPDATE_INTERFACE_COST_V1_20261030',
        authorization='user: analyze next step under goals and continue recommended finite update-interface/cost verification',
        inputs=inputs, learning=parent['learning'], seed=parent['seed'],
        collection_protocol_sha256=sha(PREV/'protocol.json'),
        budget=dict(wall_seconds=600, aggregate_RSS_bytes=2*1024**3, output_bytes=64*1024**2),
        budget_basis='reuse complete 26340-record replay: prior network/sample15.37s; one no-step full backward pass plus finite dense/Adam checks;600s engineering cap not backward completion guarantee',
        allowed=dict(full_replay_no_step_backward_passes=1, disposable_Adam_steps=2,
            schedule_only_mock_epochs=4, real_full_episode_updates=0, new_environment_trajectories=0,
            TRAIN_1_access=False, EVAL_access=False, saved_trained_checkpoints=0),
        comparison=dict(dense_log_prob_atol=2e-6, dense_value_atol=2e-6,
            dense_gradient_atol=2e-6, dense_gradient_rtol=2e-5, behavior_replay='exact',
            Adam_shared_gradient_oracle='exact', returns_atol=1e-12),
        inherited=prior['costs'], attempts=1, scientific_training_authorized=False,
        fixed=dict(UE=10000, bytes=20, source_ms=1000, charged_ms=1005, all_generated=11500,
            resources_deadlines_CQF='unchanged', NOMA=False, VQ=False, P2=False),
        stop='failure,scope,wall,RSS/output cap ends this attempt; no retry, tuning or automatic training',
        method='one joint PPO ratio and clip per macro; root critic; terminal MC unchanged; entropy0 only',
        unknowns=dict(rho=None, delta=None, epsilon=None, updated_policy_trajectory_cost=None))
    atomic(OUT/'protocol.json', p)
    atomic(OUT/'launch.json', dict(protocol_sha256=sha(OUT/'protocol.json'), registration_seconds=time.perf_counter()-ENTER))


def verify():
    p = read(OUT/'protocol.json')
    assert sha(OUT/'protocol.json') == read(OUT/'launch.json')['protocol_sha256']
    for f, digest in p['inputs'].items():
        assert sha(ROOT/f) == digest, f
    return p


def prepare():
    p = verify()
    if (OUT/'spec.json').exists():
        raise FileExistsError('one attempt')
    start = time.perf_counter()
    reg = read(OUT/'launch.json')['registration_seconds']
    atomic(OUT/'spec.json', dict(module=MODULE, args=['worker', str(start+590-reg)],
        workload='ONE_NO_STEP_BACKWARD_PASS_AND_TWO_DISCARDED_ADAM_TEST_STEPS',
        wall_cap_seconds=600-reg, cooperative_grace_seconds=2, journal_interval_seconds=1,
        aggregate_RSS_bytes=p['budget']['aggregate_RSS_bytes'],
        inherited_lower=p['inherited']['cumulative_charge_lower_seconds']+reg,
        inherited_occupancy=p['inherited']['cumulative_conservative_occupancy_seconds']+reg,
        inherited_evidence=str(OUT/'protocol.json'), inherited_evidence_sha256=sha(OUT/'protocol.json'),
        source_sha256=sha(ROOT/'r20_6g_tsn/research/kj1_durable_meter_v2.py'),
        billing_entry_perf=start, billing_entry_utc_ns=time.time_ns(), business_endpoint_accesses=0,
        training_updates=0, diagnostic_optimizer_steps_max=2))
    atomic(OUT/'binding.json', dict(spec_sha256=sha(OUT/'spec.json')))


def worker(deadline):
    p = verify()
    phase = 'LOAD_COMPLETE_REPLAY'
    next_check = next_progress = 0.
    checks = {}
    backward_calls = disposable_steps = dry_batches = 0
    observed = Counter()
    start = time.perf_counter()

    def guard():
        nonlocal next_check, next_progress
        now = time.perf_counter()
        if now >= deadline:
            raise TimeoutError('ENGINEERING_WALL')
        if now < next_check:
            return
        next_check = now+.1
        if (OUT/'STOP_REQUEST.json').exists():
            raise RuntimeError('COOPERATIVE_STOP')
        if now >= next_progress:
            if sum(f.stat().st_size for f in OUT.rglob('*') if f.is_file()) > p['budget']['output_bytes']:
                raise RuntimeError('OUTPUT_CAP')
            atomic(OUT/'progress.json', dict(phase=phase, worker_seconds=now-start, dry_batches=dry_batches,
                backward_calls=backward_calls, disposable_optimizer_steps=disposable_steps, checks=list(checks)))
            next_progress = now+1

    try:
        import copy
        import torch
        from torch import nn
        from r20_6g_tsn.research import standard_nr_kj1_factorized_update_v1 as U
        from r20_6g_tsn.research.standard_nr_kj1_shared_distribution_v1 import unpack
        from r20_6g_tsn.research.standard_nr_kj1_causal_adapter_v1 import FEATURE_NAMES
        torch.set_num_threads(1)
        episode = U.CompleteMacroReplay(PREV, protocol_sha256=p['collection_protocol_sha256'], guard=guard)
        session = torch.load(PREV/'collection_session.pt', map_location='cpu', weights_only=True)
        assert session['complete'] and not session['environment_resume']
        assert session['protocol_sha256'] == p['collection_protocol_sha256']
        assert session['config'] == p['learning'] and session['seed'] == p['seed']
        assert tuple(session['feature_names']) == tuple(FEATURE_NAMES)

        def learner(allow=False):
            obj = U.FactorizedCandidatePPO(p['learning'], seed=p['seed'], feature_names=FEATURE_NAMES,
                max_buffer_bytes=256*1024**2, guard=guard, allow_updates=allow)
            obj.model.load_state_dict(session['model'])
            obj.optimizer.load_state_dict(copy.deepcopy(session['optimizer']))
            obj.generator.set_state(session['generator'])
            assert obj.parameter_digest() == episode.manifest['final_policy_digest']
            return obj

        base = learner()
        initial = base.parameter_digest()
        advantages, targets = episode.targets(p['learning'])
        checks['complete_terminal_MC'] = dict(records=len(episode), terminal_return=episode.manifest['terminal_return'],
            max_target_error=float((targets-episode.manifest['terminal_return']).abs().max()),
            advantages_not_centered=True, macro_steps_not_doubled=True)
        try:
            base.update_episode(episode)
        except ValueError as error:
            assert str(error) == 'factorized updates not authorized'
        else:
            raise AssertionError('default update authorization missing')
        # A synthetic incomplete descriptor must fail BEFORE opening any replay data.
        neg = OUT/'incomplete_fixture'
        atomic(neg/'protocol.json', episode.protocol)
        atomic(neg/'replay_manifest.json', dict(episode.manifest, complete=False))
        atomic(neg/'results.json', dict(complete=False))
        try:
            U.CompleteMacroReplay(neg, protocol_sha256=sha(neg/'protocol.json'), guard=guard)
        except ValueError as error:
            assert str(error) == 'partial replay cannot update'
        else:
            raise AssertionError('partial accepted')
        checks['authorization_partial_guards'] = True

        phase = 'DENSE_ORACLE_AND_CLIP'
        def dense_terms(model, row):
            def stage(payload, index):
                features, counts, inverse = unpack(payload)
                dense = features[torch.tensor(list(inverse), dtype=torch.int64)]
                logits = model.actor(dense).squeeze(-1).double()
                log_prob = logits[index]-torch.logsumexp(logits, 0)
                pooled = dense.double().mean(0).float()
                value = model.critic(pooled).squeeze(-1)
                return log_prob, value
            lp, value = stage(row['root_payload'], row['root_index'])
            if row['child_payload'] is not None:
                extra, _ = stage(row['child_payload'], row['child_index'])
                lp = lp+extra
            return lp, value

        cases = sorted({0, len(episode)-1,
            next(i for i,r in enumerate(episode.rows) if r['mode']=='MAINTENANCE'),
            next(i for i,r in enumerate(episode.rows) if r['child_index'] is not None),
            next(i for i,r in enumerate(episode.rows) if r['kind']=='recovery'),
            next(i for i,r in enumerate(episode.rows) if r['kind']=='advance'),
            max(range(len(episode)), key=lambda i:episode.rows[i]['root_rows'])})
        oracle_results = []
        for index in cases:
            guard()
            row = episode.record(index)
            other = copy.deepcopy(base.model)
            other.zero_grad(set_to_none=True)
            base.optimizer.zero_grad(set_to_none=True)
            lp, val, root_lp, child_lp = U.joint_terms(base.model, row)
            expected_lp, expected_val = dense_terms(other, row)
            torch.testing.assert_close(lp, expected_lp, atol=2e-6, rtol=0)
            torch.testing.assert_close(val, expected_val, atol=2e-6, rtol=0)
            pt, vt, _ = U.clipped_terms(lp,row['log_prob'],advantages[index],val,targets[index],p['learning'])
            et, ev, _ = U.clipped_terms(expected_lp,row['log_prob'],advantages[index],expected_val,targets[index],p['learning'])
            (pt+.5*vt).backward(); backward_calls += 1
            (et+.5*ev).backward(); backward_calls += 1
            error = 0.
            for left,right in zip(base.model.parameters(), other.parameters()):
                torch.testing.assert_close(left.grad, right.grad, atol=2e-6, rtol=2e-5)
                error = max(error, float((left.grad-right.grad).abs().max()))
            oracle_results.append(dict(index=index,mode=row['mode'],kind=row['kind'],max_gradient_error=error,
                log_prob_error=float(abs(lp-expected_lp)),root_value_error=float(abs(val-expected_val))))
        checks['dense_log_prob_value_gradient'] = oracle_results
        clipping = []
        for ratio, advantage, slope in [(1.4,1.,0.),(.6,1.,-.6),(.6,-1.,0.),(1.4,-1.,1.4)]:
            x=torch.tensor(math.log(ratio),dtype=torch.float64,requires_grad=True)
            y=torch.tensor(0.,dtype=torch.float64,requires_grad=True)
            term,_,_=U.clipped_terms(x+y,0.,advantage,x.new_zeros(()),x.new_zeros(()),p['learning'])
            term.backward();backward_calls += 1
            assert abs(float(x.grad)-slope)<1e-12 and torch.equal(x.grad,y.grad)
            clipping.append(dict(ratio=ratio,advantage=advantage,both_stage_slope=float(x.grad)))
        checks['single_joint_clip_both_signs_and_stages'] = clipping

        phase = 'COMPLETE_NO_STEP_BACKWARD_COST'
        generator = torch.Generator().set_state(session['generator'])
        order = torch.randperm(len(episode),generator=generator).tolist()
        widths=[]
        def inspect(index,row,lp,value,ratio,root_lp,child_lp):
            assert float(lp.detach()) == row['log_prob'] and float(value.detach()) == row['value']
            assert float(ratio.detach()) == 1.
            observed[row['mode']] += 1
        full_start=time.perf_counter()
        for at in range(0,len(order),p['learning']['minibatch_size']):
            indices=order[at:at+p['learning']['minibatch_size']]
            base.optimizer.zero_grad(set_to_none=True)
            loss,_=U.batch_loss(base.model,episode,indices,advantages,targets,p['learning'],guard=guard,inspect=inspect)
            loss.backward();backward_calls += 1
            norm=nn.utils.clip_grad_norm_(base.model.parameters(),p['learning']['max_grad_norm'])
            assert torch.isfinite(norm)
            dry_batches += 1; widths.append(len(indices));guard()
        pass_seconds=time.perf_counter()-full_start
        assert base.parameter_digest()==initial and base.updates==0 and not base.optimizer.state
        checks['all_behavior_replay_exact_and_ratio_one'] = dict(records=sum(observed.values()),modes=dict(observed))
        checks['whole_pass_no_steps'] = dict(seconds=pass_seconds,batches=dry_batches,last_batch=widths[-1],parameters_unchanged=True)
        atomic(OUT/'technical.json', checks)

        phase = 'DISPOSABLE_ADAM_AND_UPDATE_SCHEDULE'
        test=learner(True); oracle=learner(True)
        step_cost=[]
        original_step=test.optimizer.step
        def metered_step():
            t=time.perf_counter();answer=original_step();step_cost.append(time.perf_counter()-t);return answer
        test.optimizer.step=metered_step
        batch_start=time.perf_counter()
        production=test.step_batch(episode,order[:32],advantages,targets)
        backward_calls += 1;disposable_steps += 1
        batch_seconds=time.perf_counter()-batch_start
        # Independent optimizer, given the already dense-validated clipped gradients.
        for left,right in zip(test.model.parameters(),oracle.model.parameters()):
            right.grad=left.grad.detach().clone()
        t=time.perf_counter();oracle.optimizer.step();step_cost.append(time.perf_counter()-t);disposable_steps += 1
        assert test.parameter_digest()!=initial
        assert test.parameter_digest()==oracle.parameter_digest()
        for a,b in zip(test.optimizer.state.values(),oracle.optimizer.state.values()):
            assert a.keys()==b.keys()
            for key in a:assert torch.equal(a[key],b[key])
        checks['disposable_Adam'] = dict(steps=disposable_steps,exact_parameters_and_moments=True,
            parameter_change=True,production_minibatch_seconds=batch_seconds,step_seconds=step_cost,
            discarded_no_checkpoint=True,loss=production)

        # Exercise the production epoch/permutation/last-batch path without steps.
        schedule=learner(True); visits=[]
        def schedule_only(replay,indices,adv,targ):
            assert replay is episode and torch.equal(adv,advantages) and torch.equal(targ,targets)
            visits.extend(indices);schedule.updates+=1
            return dict(schedule_only=True,update=schedule.updates)
        schedule.step_batch=schedule_only
        logs=schedule.update_episode(episode)
        expected_generator=torch.Generator().set_state(session['generator'])
        expected=[]
        for epoch in range(p['learning']['update_epochs']):
            expected.extend(torch.randperm(len(episode),generator=expected_generator).tolist())
        assert visits==expected and torch.equal(schedule.generator.get_state(),expected_generator.get_state())
        assert schedule.parameter_digest()==initial and schedule.completed_episode_updates==1
        assert len(logs)==4*math.ceil(len(episode)/32)
        try:schedule.update_episode(episode)
        except ValueError as error:assert 'duplicate' in str(error)
        else:raise AssertionError('duplicate replay accepted')
        checks['full_epoch_schedule_without_updates'] = dict(epochs=4,minibatches=len(logs),
            record_visits=len(visits),all_four_permutations_and_RNG_exact=True,last_batch=logs[-1]['records'])
        nominal_update=4*(pass_seconds+dry_batches*max(step_cost))
        result=dict(status='PASS_FACTORIZED_UPDATE_INTERFACE_AND_MEASURED_BACKWARD_PASS',
            technical_checks=checks,records=len(episode),new_environment_trajectories=0,
            real_full_episode_updates=0,disposable_optimizer_steps=disposable_steps,backward_calls=backward_calls,
            saved_trained_checkpoints=0,EVAL_access=False,TRAIN_1_access=False,
            whole_no_step_pass_seconds=pass_seconds,estimated_four_epoch_update_seconds=nominal_update,
            estimate_scope='same replay,constant weights; includes measured cold Adam step extrapolation;not measured four-epoch training or updated trajectory bound',
            decoder_ready=True,scientific_training_authorized=False,training_execution_ready=False,
            original_policy_and_replay_unchanged=True)
        atomic(OUT/'technical.json',checks)
    except BaseException as error:
        result=dict(status='INCOMPLETE_UPDATE_INTERFACE_STOP',phase=phase,reason=str(error),
            traceback=traceback.format_exc(),technical_checks=checks,backward_calls=backward_calls,
            disposable_optimizer_steps=disposable_steps,real_full_episode_updates=0,
            new_environment_trajectories=0,scientific_training_authorized=False,training_execution_ready=False)
    result['worker_seconds']=time.perf_counter()-start
    atomic(OUT/'results.json',result)
    return 0 if result['status'].startswith('PASS_') else 1


if __name__=='__main__':
    if sys.argv[1]=='freeze':freeze()
    elif sys.argv[1]=='prepare':prepare()
    elif sys.argv[1]=='worker':sys.exit(worker(float(sys.argv[2])))
