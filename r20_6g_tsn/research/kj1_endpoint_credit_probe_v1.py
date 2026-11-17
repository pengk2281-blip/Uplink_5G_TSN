"""One <=60s offline technical package; never advances an environment."""
import time
START = time.perf_counter()
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'r20_6g_tsn/artifacts/kj1_endpoint_credit_v1_20261031'
PREV = ROOT/'r20_6g_tsn/artifacts/kj1_checkpoint_tail_v1_20261031'
MODULE = 'r20_6g_tsn.research.kj1_endpoint_credit_probe_v1'
LOGS = [ROOT/'r20_6g_tsn/artifacts/kj1_stochastic_evaluation_v1_20261031/evaluation/EVAL_FINAL_RL/actions.jsonl',
        ROOT/'r20_6g_tsn/artifacts/kj1_deterministic_recovery_v1_20261031/suffix_actions.jsonl',
        PREV/'tail_actions.jsonl']


def read(path): return json.loads(Path(path).read_text(encoding='utf-8'))
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(name, value):
    path = OUT/name
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False)+'\n', encoding='utf-8')
    os.replace(temporary, path)


def extract(deadline):
    def guard():
        if time.perf_counter() >= deadline: raise TimeoutError('TECHNICAL_BUDGET')
    guard()
    from r20_6g_tsn.research.kj1_deterministic_recovery_core_v1 import load_checkpoint
    from r20_6g_tsn.research.kj1_endpoint_credit_v1 import endpoint_credit, undiscounted_returns, bind_public_vq_contract
    from fractions import Fraction
    receipt = read(PREV/'complete_endpoint.json')
    saved = load_checkpoint(PREV, receipt, receipt['binding'], guard)
    runner = saved['runner']
    if receipt['tick'] != 30873600 or runner.runtime.tick != receipt['tick']:
        raise ValueError('not the frozen 1005ms endpoint')
    guard()
    rows = []
    for path in LOGS:
        rows.extend(json.loads(line) for line in path.read_text(encoding='utf-8').splitlines())
        guard()
    if len(rows) != receipt['loop']['journal_rows']: raise ValueError('action count mismatch')
    # Pure data access, identical finish<=tick filter to the old evaluator.
    deliveries = tuple((token, finish) for token, finish in runner.runtime._cqf.core.deliveries.items()
                       if finish <= runner.runtime.tick)
    credit = endpoint_credit(runner._source_rows, deliveries, [r['tick'] for r in rows],
                             end_tick=runner.runtime.tick, denominator=11500, role='EVAL/0')
    old = read(PREV/'results.json')['evaluation']
    if credit.class_counts != {c: v['timely'] for c, v in old['classes'].items()}:
        raise ValueError('class endpoint mismatch')
    rewards = credit.rewards
    if sum(rewards) != Fraction(old['timely'], 11500): raise ValueError('total reward mismatch')
    try: credit.require_training_role()
    except ValueError: rejected = True
    else: raise AssertionError('EVAL role accepted for training')
    # Constant value is a mathematical witness, not a fitted value function.
    dense = undiscounted_returns(rewards)
    paid = Fraction(0)
    total = sum(rewards)
    for reward, target in zip(rewards, dense):
        guard()
        if target != total-paid or target-(-paid) != total:
            raise AssertionError('MC offset identity failed')
        paid += reward
    contract = read(OUT/'vq_contract.unbound.json')
    try: bind_public_vq_contract(contract)
    except ValueError as error: missing = str(error)
    else: raise AssertionError('unbound contract accepted')
    write('results.json', dict(status='TECHNICAL_PASS__NO_LEARNING_OR_VQ_VALUE_CLAIM',
        complete=True, role='EVAL/0', denominator=11500, final_tick=receipt['tick'],
        macro_transitions=len(rows), timely=old['timely'], class_timely=credit.class_counts,
        exact_total_reward=str(total), nonzero_reward_intervals=sum(n>0 for n in credit.counts),
        nonterminal_timely_events=credit.nonterminal_events,
        endpoint_total_and_classes_preserved=True, EVAL_training_rejected=rejected,
        full_MC_offset_and_shifted_advantage_identity=True,
        reward_redistribution_is_independent_value_signal=False,
        VQ_READY=False, VQ_unbound_reason=missing, training_ready=False, E2_ready=False,
        new_environment_trajectories=0, simulation_advances=0, new_policy_selections=0,
        new_optimizer_updates=0, actor_or_online_VQ_private_access=False,
        new_rule_runs=0, prefix_reconstruction=0, raw_EVAL_training_labels_exported=False,
        inherited_result='fixed RL-only E1 negative development evidence remains',
        source_checkpoint_sha256=receipt['sha256']))


def supervise():
    if (OUT/'protocol.json').exists(): raise FileExistsError('one technical package; no automatic retry')
    paths = [Path(__file__), OUT/'PLAN.md', ROOT/'THESIS_GOALS.md',
        ROOT/'r20_6g_tsn/research/kj1_endpoint_credit_v1.py',
        ROOT/'r20_6g_tsn/tests/test_kj1_endpoint_credit_v1.py',
        ROOT/'r20_6g_tsn/research/kj1_deterministic_recovery_core_v1.py',
        ROOT/'r20_6g_tsn/research/standard_nr_kj1_runtime_v1.py',
        PREV/'complete_endpoint.json', PREV/'complete_endpoint.pkl.gz',
        PREV/'results.json', PREV/'review.json'] + LOGS
    inputs = {p.relative_to(ROOT).as_posix(): sha(p) for p in paths}
    prior = read(PREV/'review.json')
    write('vq_contract.unbound.json', dict(identity='public_model_proxy', target=None,
        target_source=None, units='messages', classes=['A0','A1','B0','B1','E2'], clock=None,
        arrival_observable=None, service_observable=None, availability_rule=None,
        deadline_representation=None, action_coupling=None,
        duplicate_rule='one service credit per message identity', expiry_rule='not successful service',
        restore_rule='preserve debt and public clock', VQ_READY=False))
    inputs[(OUT/'vq_contract.unbound.json').relative_to(ROOT).as_posix()] = sha(OUT/'vq_contract.unbound.json')
    write('protocol.json', dict(id='KJ1_ENDPOINT_CREDIT_METHOD_PREPARATION_V1', wall_cap_seconds=60,
        authorization='user requested assessment and continued implementation; finite technical checks only',
        separate_from_completed_E1_budget=True, old_E1_cap_unchanged=True, inputs=inputs,
        no_training=True, no_new_business=True, no_automatic_retry=True,
        input_roles={'complete_checkpoint':'EVAL/0 technical validation only'},
        inherited_project_lower=prior['cumulative_charge_lower_seconds'],
        inherited_project_upper=prior['cumulative_conservative_occupancy_seconds']))
    deadline = START + 60
    status = 'FAILED'
    phase = 'UNIT_TESTS'
    try:
        commands = [([sys.executable, '-m', 'unittest', 'r20_6g_tsn.tests.test_kj1_endpoint_credit_v1', '-v'], 'unit_tests'),
                    ([sys.executable, '-m', MODULE, 'extract', str(deadline)], 'endpoint_extract')]
        for command, name in commands:
            phase = name
            with (OUT/(name+'.stdout.log')).open('w', encoding='utf-8') as stdout, (OUT/(name+'.stderr.log')).open('w', encoding='utf-8') as stderr:
                result = subprocess.run(command, cwd=ROOT, stdout=stdout, stderr=stderr,
                    timeout=max(.001, deadline-time.perf_counter()),
                    creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            if result.returncode != 0: raise RuntimeError(name+' failed with '+str(result.returncode))
        phase = 'INPUT_PRESERVATION'
        for name, digest in inputs.items():
            if time.perf_counter() >= deadline: raise TimeoutError('TECHNICAL_BUDGET')
            if sha(ROOT/name) != digest: raise ValueError('changed input '+name)
        status = 'COMPLETE_TECHNICAL_ONLY'
    except Exception:
        (OUT/'failure.txt').write_text(traceback.format_exc(), encoding='utf-8')
        raise
    finally:
        elapsed = time.perf_counter()-START
        write('settlement.json', dict(status=status, phase=phase, new_recorded_wall_seconds=elapsed,
            wall_cap_seconds=60, phase_within_cap=elapsed<=60,
            cumulative_charge_lower_seconds=prior['cumulative_charge_lower_seconds']+elapsed,
            cumulative_conservative_occupancy_seconds=prior['cumulative_conservative_occupancy_seconds']+elapsed,
            old_unknown_tails_preserved=True, old_E1_identity_cap_unchanged=True,
            old_E1_remaining_not_spent=True, no_child_double_charge=True,
            new_training=0, new_business=0, no_auto_retry=True))


if __name__ == '__main__':
    if len(sys.argv)>1 and sys.argv[1]=='extract': extract(float(sys.argv[2]))
    else: supervise()
