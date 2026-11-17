"""Frozen-feedback algebra only: no simulator, networks, optimizer or new path."""
import argparse
import ast
import gzip
import json
import math
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction as F
from hashlib import sha256
from pathlib import Path
from time import monotonic

BASE = Path(__file__).resolve().parents[2]
ROOT = BASE.parent
PARENT = BASE / 'artifacts/g8_rl_public_candidate_review_v1'
REAL = BASE / 'artifacts/g8_rl_exploratory_learning_v2'
OLD = BASE / 'artifacts/g8_rl_exploratory_learning_v1'
OUT = BASE / 'artifacts/g8_rl_public_feedback_mechanism_v2'
PROTO = BASE / 'docs/G8_RL_PUBLIC_FEEDBACK_MECHANISM_V2_AUDITOR_CORRECTION.md'
REPORT = BASE / 'docs/G8_RL_PUBLIC_FEEDBACK_MECHANISM_FINDINGS_20261016.md'
KEYS = ('time_excess', 'average_excess', 'worst_flow_miss', 'on_time_ratio', 'satisfied_ratio')
SIGNS = (1, 1, 1, -1, -1)
PARENT_SHA = '6dabafefe4b33a9104cbfefcf4f38f0c47e263b771c62ddcfbf6ef79fef9abe0'


def sha(p): return sha256(p.read_bytes()).hexdigest()
def read(p): return json.loads(p.read_text(encoding='utf-8'))
def plain(x):
    if isinstance(x, F): return str(x)
    if isinstance(x, dict): return {str(k): plain(v) for k, v in x.items()}
    if isinstance(x, (tuple, list)): return [plain(v) for v in x]
    return x


def save(name, value):
    p = OUT / name
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open('x', encoding='utf-8') as stream:
        json.dump(plain(value), stream, ensure_ascii=False, indent=2, allow_nan=False)


def verify_parent(check=lambda: None):
    manifest = PARENT / 'delivery_manifest.json'
    receipt = read(PARENT / 'final_receipt.json')
    assert sha(manifest) == PARENT_SHA == receipt['manifest_sha256'] and receipt['passed']
    bindings = dict(read(manifest)['bindings'])
    assert len(bindings) == 7505
    for name, digest in bindings.items():
        check()
        assert sha(ROOT / name) == digest, name
    return bindings


def phi(mean):
    active = [j for j in range(1, 5) if mean[j] > F(1, 100000000)]
    return tuple(F(int(j in active), len(active)) for j in range(5)) if active else (F(1), F(0), F(0), F(0), F(0))


@dataclass(frozen=True)
class Commitment:
    batch: int
    previous_settled_batch: int
    coefficients: tuple


class Precommit:
    """No current return argument is accepted by commit()."""
    def __init__(self):
        self.settled = 0
        self.previous_mean = None
        self.pending = None

    def commit(self, batch):
        if self.pending is not None or batch != self.settled + 1:
            raise ValueError('prior batch unsettled / invalid batch order')
        coeff = (F(1), F(0), F(0), F(0), F(0)) if self.previous_mean is None else phi(self.previous_mean)
        self.pending = Commitment(batch, self.settled, coeff)
        return self.pending

    def settle(self, token, costs):
        if self.pending is None or token is not self.pending or len(costs) != 8:
            raise ValueError('uncommitted, forged or incomplete settlement')
        if any(len(c) != 5 for c in costs): raise ValueError('invalid cost vector')
        self.previous_mean = tuple(sum(F(c[j]) for c in costs) / 8 for j in range(5))
        self.settled = token.batch
        self.pending = None


class GuardVector:
    """Only vector reductions needed by the untouched source predicate."""
    def __init__(self, values): self.values = tuple(values)
    def __getitem__(self, item):
        out = self.values[item]
        return GuardVector(out) if isinstance(item, slice) else out
    def __gt__(self, value): return GuardVector(v > value for v in self.values)
    def any(self): return any(self.values)
    def max(self): return max(self.values)
    def clamp_min(self, value): return GuardVector(max(v, value) for v in self.values)


def frozen_guard():
    source = BASE / 'research/g8_rl_exploratory_learning_v2/learn.py'
    tree = ast.parse(source.read_text(encoding='utf-8'))
    update = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == 'update')
    active = next(n for n in update.body if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'active' for t in n.targets))
    loop = next(n for n in update.body if isinstance(n, ast.For) and ast.unparse(n.target) == 'alpha')
    guard_if = next(n for n in ast.walk(loop) if isinstance(n, ast.If) and ast.unparse(n.test) == 'active.any()')
    accept_if = next(n for n in ast.walk(loop) if isinstance(n, ast.If) and ast.unparse(n.test) == 'ok and kl <= 0.01')
    assert ast.literal_eval(loop.iter) == (1.0, 0.5, 0.25, 0.125)
    generated = 'def guard(mean, proxy, kl):\n'
    for item in (active, guard_if, ast.Return(value=accept_if.test)):
        generated += '\n'.join('    ' + line for line in ast.unparse(item).splitlines()) + '\n'
    namespace = {}
    exec(compile(generated, '<extracted-frozen-v2-guard>', 'exec'), {}, namespace)
    fn = namespace['guard']
    return lambda mean, proxy, kl: bool(fn(GuardVector(mean), GuardVector(proxy), kl)), generated


def terminal_costs(metrics, settings):
    """Training-facing ingress is only the final N/M/U aggregate projection."""
    h = metrics['accounting_tick']
    assert type(h) is int and h == 64 * settings['ticks_per_ms']
    assert h % settings['receiver_cycle_ticks'] == 0
    assert metrics['final_release_tick'] == h + settings['receiver_delay_ticks']
    flows = []
    for raw in sorted(metrics['flows'], key=lambda r: r['flow']):
        fid = raw['flow']; kind = raw['traffic_class']; c = settings['contracts'][kind]
        n, m, u = raw['N'], raw['M'], raw['U_ticks']
        assert all(type(v) is int for v in (n, m, u)) and n > 0 and 0 <= m <= n and 0 <= u <= h
        assert fid in ('A0', 'A1', 'B0', 'B1') and kind == fid[0]
        rate, eps = F(m, n), F(c['epsilon'])
        assert F(str(raw['epsilon'])) == eps
        tr = F(u, h) if kind == 'A' else None
        eta = F(c['eta_time']) if tr is not None else None
        assert tr is not None or u == 0
        flows.append(dict(flow=fid, N=n, M=m, U=u, rate=rate, epsilon=eps,
                          time_ratio=tr, eta=eta, satisfied=rate <= eps and (tr is None or tr <= eta)))
    assert [r['flow'] for r in flows] == ['A0', 'A1', 'B0', 'B1']
    n = sum(r['N'] for r in flows); m = sum(r['M'] for r in flows)
    aa = [r for r in flows if r['time_ratio'] is not None]
    values = dict(time_excess=sum(max(F(0), r['time_ratio'] - r['eta']) for r in aa) / len(aa),
                  average_excess=sum(max(F(0), r['rate'] - r['epsilon']) for r in flows) / len(flows),
                  worst_flow_miss=max(r['rate'] for r in flows), on_time_ratio=F(n-m, n),
                  satisfied_ratio=F(sum(r['satisfied'] for r in flows), len(flows)))
    # Validation of the existing scoreboard, never an input to reconstructed reward.
    assert n == metrics['generated'] and n-m == metrics['on_time'] and m == metrics['misses']
    assert all(abs(float(values[k]) - metrics[k]) < 1e-14 for k in KEYS)
    return values


def direct_gradient(probabilities, chosen, scalar):
    return [scalar * (int(j == chosen) - p) / 96 for j, p in enumerate(probabilities)]


def finite_difference(probabilities, chosen, scalar):
    logits = [math.log(p) if p else -math.inf for p in probabilities]
    def loss(delta):
        zz = list(logits); zz[chosen] += delta; top = max(zz)
        return scalar * (zz[chosen] - top - math.log(sum(math.exp(z-top) for z in zz))) / 96
    step = 1e-5
    return (loss(step)-loss(-step)) / (2*step)


def audit():
    started = monotonic()
    assert not OUT.exists(), 'append-only output already exists'
    def check():
        if monotonic()-started >= 60: raise TimeoutError('remaining 60 seconds of cumulative 120-second offline budget')
    verify_parent(check)
    source_paths = [PROTO, BASE/'docs/G8_RL_PUBLIC_FEEDBACK_MECHANISM_V1_PROTOCOL.md',
        BASE/'research/g8_rl_public_feedback_mechanism_v1/run.py',
        *sorted((BASE/'artifacts/g8_rl_public_feedback_mechanism_v1').glob('*.json')), *Path(__file__).parent.glob('*.py'),
        BASE/'configs/stage8c3c.json', BASE/'structured_rl/contracts.py',
        BASE/'structured_rl/observer.py', BASE/'structured_rl/receiver.py', BASE/'structured_rl/adapter.py',
        BASE/'research/stage8c4h/runtime.py', BASE/'research/stage8c4j/runtime.py',
        BASE/'research/g8_public_contract_rule_v1/run.py', BASE/'research/g8_load_drift_v1/runtime.py',
        *(BASE/'research/g8_rl_exploratory_learning_v2'/f'{name}.py' for name in ('learn','run','audit','common','runtime')),
        REAL/'model_results.json', OLD/'training_baselines.json']
    sources = {p.relative_to(ROOT).as_posix(): sha(p) for p in source_paths}
    save('execution_started.json', dict(protocol_sha256=sha(PROTO), parent_manifest_sha256=PARENT_SHA,
        sources=sources, no_environment_network_or_optimizer_imports=True))
    settings = read(BASE/'configs/stage8c3c.json')
    references = read(OLD/'training_baselines.json')
    models = read(REAL/'model_results.json')
    training = {}; reconstruction = []; missing_report_stream = 0; missing_terminal_observation = 0
    input_bindings = dict(sources)
    def load_trace(path, digest=None):
        check(); actual_sha = sha(path)
        if digest is not None: assert actual_sha == digest
        input_bindings[path.relative_to(ROOT).as_posix()] = actual_sha
        with gzip.open(path, 'rt', encoding='utf-8') as stream: tr = json.load(stream)
        assert tr['full_FLUSH'] and not tr.get('offline_future_metadata', False)
        assert not tr.get('controller_has_future_capability', False)
        return tr
    def reconstruct(tr, expected, label):
        nonlocal missing_report_stream, missing_terminal_observation
        values = terminal_costs(tr['metrics'], settings)
        assert all(values[k] == F(expected[k]) for k in KEYS), label
        raw = any(k in tr for k in ('report_log', 'released_reports', 'terminal_reports', 'cost_ledger'))
        terminal = any(all(f['watermark'] == tr['metrics']['accounting_tick'] for f in row['observation']['flows']) for row in tr['actions'])
        missing_report_stream += not raw; missing_terminal_observation += not terminal
        reconstruction.append(dict(label=label, values=values, raw_reports_saved=raw,
            terminal_observation_saved=terminal, accounting_tick=tr['metrics']['accounting_tick'],
            final_release_tick=tr['metrics']['final_release_tick'],
            last_action_watermarks={r['contract']['flow_id']:r['watermark'] for r in tr['actions'][-1]['observation']['flows']}))
        return values
    for p in sorted((REAL/'completed').glob('*.json')):
        check(); input_bindings[p.relative_to(ROOT).as_posix()] = sha(p)
        row = read(p); path = ROOT/row['path']; tr = load_trace(path, row['sha256'])
        values = reconstruct(tr, row['values'], row['label'])
        meta = row['metadata']
        if meta['kind'] == 'training':
            key = meta['seed'], meta['arm'], meta['episode']; assert key not in training
            assert len(tr['learning']) == 12
            training[key] = dict(metadata=meta, values=values, learning=tr['learning'])
    assert len(reconstruction) == 545 and len(training) == 384
    for i in range(32):
        p = OLD/'runs/baseline/train'/f'tape{i}.json.gz'
        tr = load_trace(p); reconstruct(tr, references[str(i)], f'reused_recent_train/{i}')
    assert len(reconstruction) == 577
    save('public_summary_reconstruction.json', dict(traces=577, exact_comparisons=577*5,
        exact_five_cost_matches=True, raw_report_streams_missing=missing_report_stream,
        terminal_observations_missing=missing_terminal_observation,
        evidence_level='SOURCE_PROVENANCE_AND_SAVED_TERMINAL_AGGREGATE_EQUIVALENCE',
        raw_released_report_replay_verified=False,
        reward_inputs=['accounting_tick','flow identity/class','N','M','U_ticks','public contracts'],
        hidden_packet_outcomes_or_decode_values_used=False, rows=reconstruction))

    guard, guard_source = frozen_guard()
    failures_rejected = []
    def must_reject(name, call):
        try: call()
        except (ValueError, AttributeError): failures_rejected.append(name)
        else: raise AssertionError(f'{name} was not rejected')
    clock = Precommit()
    must_reject('settle_without_commit', lambda: clock.settle(None, [[0]*5]*8))
    must_reject('future_batch_commit', lambda: clock.commit(2))
    token = clock.commit(1)
    must_reject('next_commit_before_settlement', lambda: clock.commit(2))
    must_reject('forged_token', lambda: clock.settle(Commitment(1,0,token.coefficients), [[0]*5]*8))
    must_reject('incomplete_batch', lambda: clock.settle(token, [[0]*5]*7))
    must_reject('immutable_coefficients', lambda: setattr(token, 'coefficients', (0,1,0,0,0)))
    saved_coeff = token.coefficients
    clock.settle(token, [[0,99,0,0,0]]*8)
    assert token.coefficients == saved_coeff == (1,0,0,0,0)
    assert clock.commit(2).coefficients == (0,1,0,0,0)

    details=[]; incidents=[]; seen_rows=0; loss_error=0.; fd_error=0.; guards=[]; side_tradeoffs=[]
    for model in models:
        clock=Precommit(); seed=model['seed']; arm=model['arm']; batches=[]; old_time=pre_time=0
        for j, log in enumerate(model['logs']):
            check(); token=clock.commit(j+1)  # happens before touching this batch's returns
            batch=[training[seed,arm,i] for i in range(j*8+1,j*8+9)]
            costs=[tuple(100*s*(b['values'][k]-F(references[str(b['metadata']['index'])][k])) for k,s in zip(KEYS,SIGNS)) for b in batch]
            mean=tuple(sum(c[z] for c in costs)/8 for z in range(5))
            old=phi(mean); pre=token.coefficients
            assert all(abs(float(a)-b)<1e-12 for a,b in zip(mean,log['mean_cost_delta_pp']))
            assert all(abs(float(a)-b)<1e-14 for a,b in zip(old,log['coefficients']))
            old_time+=bool(old[0]); pre_time+=bool(pre[0]); old_loss=new_loss=direct_time_loss=0.
            batch_nonzero=0; direct_norms=[]
            for b, c in zip(batch,costs):
                episode=b['metadata']['episode']; time_rows=[]
                for r in b['learning']:
                    seen_rows+=1; p=r['behavior_probabilities']; chosen=r['chosen']; baseline=r['critic_before_batch_update']
                    assert len(p)==len(r['mask']) and abs(sum(p)-1)<1e-14
                    assert p[chosen]>0 and r['mask'][chosen] and all(ok or prob==0 for prob,ok in zip(p,r['mask']))
                    assert abs(math.log(p[chosen])-r['behavior_logp'])<1e-13
                    ao=sum(float(a)*(float(cc)-bb) for a,cc,bb in zip(old,c,baseline))
                    an=sum(float(a)*(float(cc)-bb) for a,cc,bb in zip(pre,c,baseline))
                    old_loss+=ao*r['behavior_logp']/96; new_loss+=an*r['behavior_logp']/96
                    scalar=float(pre[0]*c[0]); direct=direct_gradient(p,chosen,scalar)
                    direct_time_loss+=scalar*r['behavior_logp']/96
                    if c[0]:
                        old_direct=direct_gradient(p,chosen,float(old[0]*c[0]))
                        norm=math.sqrt(sum(v*v for v in direct))
                        fd=finite_difference(p,chosen,scalar); err=abs(fd-direct[chosen]); fd_error=max(fd_error,err)
                        assert err<=1e-8 and max(abs(v) for v in old_direct)==0
                        selectable=sum(r['mask'])>1
                        assert (norm>0) if selectable else (norm==0)
                        assert (direct[chosen]>0) if selectable else (direct[chosen]==0)
                        time_rows.append(dict(decision=r['decision'],legal_actions=sum(r['mask']),chosen_probability=p[chosen],
                            forced_action_control=not selectable,
                            old_direct_time_logit_gradient_norm=0.,precommitted_direct_time_logit_gradient_norm=norm,
                            selected_logit_time_gradient=direct[chosen],finite_difference_error=err,
                            precommitted_full_advantage=an,critic_time=baseline[0]))
                        if selectable: direct_norms.append(norm)
                if c[0]:
                    batch_nonzero+=1
                    incidents.append(dict(seed=seed,arm=arm,episode=episode,index=b['metadata']['index'],
                        time_delta_pp=c[0],time_improvement=c[0]<0,old_coeff_time=old[0],precommitted_coeff_time=pre[0],rows=time_rows))
            err=abs(old_loss-log['loss']); loss_error=max(loss_error,err); assert err<=1e-10
            accepted=guard(log['mean_cost_delta_pp'],log['proxy_cost_delta_pp'],log['sampled_state_KL'])
            assert accepted==log['accepted']
            # Coefficients are deliberately not arguments of the extracted guard.
            for unused_coeff in (old,pre,(F(1),0,0,0,0),(0,F(1),0,0,0)):
                assert guard(log['mean_cost_delta_pp'],log['proxy_cost_delta_pp'],log['sampled_state_KL'])==accepted
            guards.append(dict(seed=seed,arm=arm,update=j+1,accepted=accepted,
                current_batch_restoration=log['restoration'],logged_step_fraction=log['step_fraction']))
            worsened=[KEYS[z] for z in range(1,5) if log['proxy_cost_delta_pp'][z]>log['mean_cost_delta_pp'][z]+1e-8]
            if accepted and worsened:
                side_tradeoffs.append(dict(seed=seed,arm=arm,update=j+1,worsened_sides=worsened))
            batches.append(dict(update=j+1,commit_source_batch=token.previous_settled_batch,
                original_coefficients=old,precommitted_coefficients=pre,original_loss_recomputed=old_loss,
                precommitted_frozen_behavior_loss=new_loss,direct_time_return_loss=direct_time_loss,
                nonzero_time_episodes=batch_nonzero,time_return_logit_rows_nonzero=len(direct_norms),
                original_logged_guard_accepted=accepted,new_proposal_acceptance_evaluated=False))
            clock.settle(token,costs)
        details.append(dict(seed=seed,arm=arm,old_time_batches=old_time,precommitted_time_batches=pre_time,batches=batches))
    assert len(details)==6 and len(guards)==48 and seen_rows==4608
    assert len(incidents)==10 and sum(len(r['rows']) for r in incidents)==120
    assert all(r['index']==0 and r['time_delta_pp']>0 for r in incidents)
    assert all(m['old_time_batches']==m['precommitted_time_batches'] for m in details)
    assert sum(m['precommitted_time_batches'] for m in details)==26

    boundary_cases=[
        ('feasible_equal',[1,0,0,0,0],[1,0,0,0,0],.01,True),
        ('feasible_side_at_tol',[1,0,0,0,0],[1,1e-8,0,0,0],0.,True),
        ('feasible_side_above_tol',[1,0,0,0,0],[1,1.1e-8,0,0,0],0.,False),
        ('feasible_time_at_tol',[1,0,0,0,0],[1+1e-8,0,0,0,0],0.,True),
        ('feasible_time_above_tol',[1,0,0,0,0],[1+1.1e-8,0,0,0,0],0.,False),
        ('restoration_time_and_one_side_can_worsen',[1,.2,.1,0,0],[999,.1,.2,0,0],0.,True),
        ('restoration_max_worse',[1,.2,.1,0,0],[1,.21,.1,0,0],0.,False),
        ('active_at_tol_uses_time',[1,1e-8,0,0,0],[2,1e-8,0,0,0],0.,False),
        ('active_above_tol_ignores_time',[1,1.1e-8,0,0,0],[2,1.1e-8,0,0,0],0.,True),
        ('KL_above_limit',[1,0,0,0,0],[1,0,0,0,0],.010000001,False),
    ]
    boundary=[]
    for label,mean,proxy,kl,expected in boundary_cases:
        result=guard(mean,proxy,kl); assert result==expected,label
        boundary.append(dict(name=label,mean=mean,proxy=proxy,KL=kl,accepted=result))
    save('precommit_and_time_signal.json',dict(models=details,precommit_negative_cases_rejected=failures_rejected,
        learning_rows=seen_rows,batches=48,nonzero_time_episodes=incidents,
        direct_time_rows_restored=sum(not v['forced_action_control'] for r in incidents for v in r['rows']),
        forced_action_zero_derivative_controls=sum(v['forced_action_control'] for r in incidents for v in r['rows']),max_original_loss_error=loss_error,max_time_finite_difference_error=fd_error,
        nonzero_time_returns_positive_only=True,unique_time_exogenous_indices=[0],
        signal_level='logit derivative of frozen-behavior loss; no network parameter gradient or optimizer step',
        candidate_policy_performance_evaluated=False))
    save('acceptance_invariance.json',dict(extracted_source=guard_source,source_sha256=sha(BASE/'research/g8_rl_exploratory_learning_v2/learn.py'),
        original_logged_final_proposals=guards,accepted=sum(r['accepted'] for r in guards),
        rejected=sum(not r['accepted'] for r in guards),all_logged_acceptance_reproduced=True,
        coefficient_independence_checks=192,boundary_cases=boundary,
        original_accepted_proxies_with_some_individual_side_worse=side_tradeoffs,
        original_guard_is_not_componentwise_or_global_safety_certificate=True,
        backtracking=[1.,.5,.25,.125],KL_limit=.01,tolerance=1e-8,
        candidate_proposal_acceptance_or_final_greedy_feasibility_evaluated=False))
    verify_parent(check)
    for name,digest in input_bindings.items():
        check(); assert sha(ROOT/name)==digest,name
    save('input_bindings.json',input_bindings)
    elapsed=monotonic()-started; assert elapsed<60
    save('decision.json',dict(public_summary_reconstruction_passed=True,precommit_logit_mechanism_passed=True,
        original_acceptance_logic_preserved=True,raw_report_end_to_end_integration_verified=False,
        training_admitted=False,full_fair_comparison_admitted=False,
        recommendation='Conclude this optimization phase; keep the verified algebraic candidate without new training or graph experiments.',
        missing_evidence=['raw terminal report stream / actual public training adapter integration',
            'accepted updates under changed proposal','positive and nonconcentrated feasible business improvement','independent VQ gain'],
        original_guard_not_strict_safety=True,old_branch_stopped=True,real_v2_stopped=True,
        G8_original=False,BOUNDARY_executed=False,old_real_task_starts=578,new_real_task_starts=0,
        new_paths=0,new_training=0,new_optimizer_updates=0,new_Q_updates=0,new_graph_propagations=0,new_policy_evaluations=0))
    save('audit_receipt.json',dict(passed=True,offline_seconds=elapsed,budget_seconds=120,prior_offline_cost_reserve_seconds=60,
        cumulative_charged_seconds=60+elapsed,prior_failed_audit_retained=True,
        parent_bindings_unchanged=7505,terminal_summaries=577,five_cost_exact_comparisons=2885,
        batches=48,learning_rows=4608,time_finite_differences=120,guard_recalculations=48,
        guard_boundary_cases=len(boundary),guard_coefficient_checks=192,new_optimizer_updates=0))
    print(json.dumps(read(OUT/'audit_receipt.json'),ensure_ascii=False),flush=True)


def seal():
    started=monotonic(); bindings=verify_parent(); assert read(OUT/'audit_receipt.json')['passed']
    assert REPORT.exists() and not (OUT/'delivery_manifest.json').exists()
    for name,digest in read(OUT/'input_bindings.json').items():
        assert sha(ROOT/name)==digest,name
        bindings[name]=digest
    for p in (PARENT/'delivery_manifest.json',PARENT/'final_receipt.json',PROTO,REPORT,*Path(__file__).parent.glob('*.py'),*OUT.glob('*.json')):
        bindings[p.relative_to(ROOT).as_posix()]=sha(p)
    save('delivery_manifest.json',dict(bindings=bindings,parent_manifest_sha256=PARENT_SHA,
        analysis_only=True,historical_inputs_unchanged=True))
    for name,digest in bindings.items(): assert sha(ROOT/name)==digest,name
    save('final_receipt.json',dict(passed=True,verified_bindings=len(bindings),
        manifest_sha256=sha(OUT/'delivery_manifest.json'),seal_seconds=monotonic()-started,
        old_real_task_starts=578,new_paths=0,new_real_tasks=0,new_real_training=0,
        new_optimizer_updates=0,new_Q_updates=0,new_graph_propagations=0,new_policy_evaluations=0))
    print(json.dumps(read(OUT/'final_receipt.json'),ensure_ascii=False),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--seal',action='store_true'); args=parser.parse_args()
    if args.seal: seal()
    else:
        try: audit()
        except Exception as error:
            if OUT.exists() and not (OUT/'audit_failure.json').exists():
                save('audit_failure.json',dict(passed=False,error=repr(error),stopped=True,new_optimizer_updates=0))
            raise
