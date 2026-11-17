"""Consolidate reviewed evidence and optimistic individual-packet bounds."""
from collections import Counter
from fractions import Fraction as F
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .core import BASE, ROOT, OUT as SOURCE, read, write, sha, METHODS
from .review_v1_2 import OUT as REVIEW, trace_at
from ..g8_three_arm_mvp_v1.run import verify, seal
from ...model.config import load_model_config
from ...structured_rl.contracts import make_contract

OUT = BASE / 'artifacts/g8_drift_sensitivity_delivery_v1'
FINDINGS = BASE / 'docs/G8_DRIFT_SENSITIVITY_FINDINGS_20261014.md'
INFO = BASE / 'docs/G8_DRIFT_INFORMATION_AUDIT_20261014.md'


def bound(bundle, model):
    tape = bundle['worlds']['1/10']
    ops = tuple(model.opportunities(tape['horizon_ticks']+model.calendar_period_ticks))
    counts = {}
    for packet in tape['packets']:
        eligible = [o for o in ops if o.start_tick >= packet['generation_tick']+model.preparation_ticks
            and model.optimistic_delivery(o.end_tick) <= packet['generation_tick']+packet['deadline_duration_ticks']
            and model.pdu_bits(packet['payload_bytes']) <= o.budget_bits]
        retry = any(b.start_tick >= a.end_tick+model.decode_ticks+model.feedback_ticks+model.preparation_ticks
                    for a in eligible for b in eligible)
        k = min(model.max_attempts, 2 if retry else 1 if eligible else 0)
        counts.setdefault(packet['flow_id'], Counter())[k] += 1
    estimates = {}
    for p in (F(1, 10), F(1, 5)):
        miss = {fid: sum(n*p**k for k, n in cc.items())/sum(cc.values()) for fid, cc in counts.items()}
        avg_lb = sum(max(F(0), v-make_contract(fid, fid[0]).epsilon) for fid, v in miss.items())/4
        estimates[str(p)] = dict(expected_miss_rate_lower_bound={f: str(v) for f, v in miss.items()},
            expected_average_excess_lower_bound=str(avg_lb), expected_business_J_lower_bound=str(avg_lb))
    return dict(optimistic_attempt_opportunities={f: dict(c) for f, c in counts.items()}, estimates=estimates)


def main():
    assert not OUT.exists() and read(REVIEW / 'decision.json')['review_passed']
    frozen = dict(read(REVIEW / 'delivery_manifest.json')['bindings']); verify(frozen)
    for p in (REVIEW / 'delivery_manifest.json', FINDINGS, INFO, Path(__file__)):
        frozen[p.relative_to(ROOT).as_posix()] = sha(p)
    write(OUT / 'entry.json', dict(bindings=frozen, new_training=False, new_environment_executions=0,
        posthoc_explanatory_bound=True, primary_results_unchanged=True, G8_original=False))
    try:
        bundles = read(SOURCE / 'private_tapes.json'); model = load_model_config(require_verified_gates=False)
        results = [bound(b, model) for b in bundles]
        assert all(v == results[0] for v in results)
        write(OUT / 'optimistic_feasibility_bound.json', dict(**results[0],
            all40_geometry_equal=True, proof='Ignore contention and CQF competition. At most k independent attempts '
            'can meet each packet deadline; miss probability is at least p**k. Convex positive part gives '
            'E[max(0,M/N-epsilon)] >= max(0,E[M]/N-epsilon). Ignore nonnegative time cost.',
            interpretation='Zero aggregate lower bound does not establish feasibility or capacity infeasibility; '
                           'contention and policy limitations remain unresolved.',
            posthoc_diagnostic_not_primary_success_criterion=True))
        coverage = {}; equal = 0
        for p in ('1/10', '1/5'):
            rr = []
            for i in range(40):
                source = trace_at(p, 'stale', i); rr.extend(source['actions'])
                for method in ('oracle', 'adaptive', 'Z_H'):
                    other = trace_at(p, method, i)
                    assert source['metrics'] == other['metrics']
                    assert source['packet_outcomes'] == other['packet_outcomes']
                    assert source['radio_attempts'] == other['radio_attempts']
                    assert [(r['tick'], r['action']) for r in source['actions']] == [
                        (r['tick'], r['action']) for r in other['actions']]
                    equal += 1
            coverage[p] = dict(states=len(rr), nonempty=sum(r['candidates']>0 for r in rr),
                cross_flow=sum(len({a.split('/')[1] for a in r['actions'] if a!='idle'})>1 for r in rr),
                multiple_H=sum(sum(r['H_legal'])>1 for r in rr))
        answer = read(SOURCE / 'analysis.json')
        c_average = {p: {key: float(np.mean([answer['means'][p][m][key] for m in ('C42','C43','C44')]))
                        for key in answer['means'][p]['C42']} for p in ('1/10','1/5')}
        write(OUT / 'decision.json', dict(passed=True, coverage=coverage,
            exact_rule_pair_equivalence_checks=equal, BC_three_policy_average=c_average,
            oracle_improvement_found=False, adaptive_improvement_found=False,
            uniform_probability_drift_branch_supports_online_RL_test=False,
            no_online_RL_executed=True, capacity_infeasibility_proved=False,
            broader_dynamic_RL_falsified=False, real_O_deployability_confirmed=False,
            next_priority='consolidate O versus Z+H effect boundary and deployment information requirements; '
                          'require a real unresolved decision need before a new online RL experiment',
            G8_original=False))
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
        x = np.arange(7); width = .36
        for offset, p, label, color in ((-.5,'1/10','p = 0.1','#377eb8'),(.5,'1/5','p = 0.2','#e89c38')):
            axes[0].bar(x+offset*width,[100*answer['means'][p][m]['business_J'] for m in METHODS],
                        width=width,label=label,color=color)
        axes[0].set_xticks(x,['Old p','True p*','ACK est.','Z+H','BC42','BC43','BC44'],rotation=20)
        axes[0].set_ylabel('Business J (%) - lower is better')
        axes[0].set_title('40 paired tapes; frozen policies; no RL update')
        axes[0].legend(); axes[0].grid(axis='y',alpha=.2)
        for p, color in (('1/10','#377eb8'),('1/5','#e89c38')):
            axes[1].plot(np.arange(128),answer['estimates'][p]['mean_by_decision'],color=color,label=f'ACK estimate, p={float(F(p))}')
            axes[1].axhline(float(F(p)),color=color,linestyle='--',alpha=.6)
        axes[1].set_xlabel('Decision index within independent 64 ms trajectory')
        axes[1].set_ylabel('Mean failure probability estimate')
        axes[1].set_title('Estimates change; teacher action rankings do not')
        axes[1].set_ylim(.06,.23); axes[1].legend(fontsize=9); axes[1].grid(alpha=.2)
        fig.tight_layout(); fig.savefig(OUT/'drift_sensitivity.png',dpi=160); plt.close(fig)
        print(dict(passed=True, coverage=coverage, exact_equivalence_checks=equal,
            optimistic_bounds=results[0], G8_original=False),flush=True)
    except BaseException as exc:
        write(OUT / 'failure.json',dict(error=repr(exc))); raise
    finally:
        seal(OUT, frozen)


if __name__ == '__main__':
    main()
