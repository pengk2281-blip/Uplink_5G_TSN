"""Read-only arithmetic review and final evidence seal; no scientific execution."""
from pathlib import Path
import hashlib
import json
import math
import statistics

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / 'r20_6g_tsn'
PARENT = BASE / 'artifacts/g8_three_arm_inference_cost_v1'
OUT = BASE / 'artifacts/g8_three_arm_value_delivery_v1'
FINDINGS = BASE / 'docs/G8_THREE_ARM_VALUE_FINDINGS_20261014.md'


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write(name, value):
    with (OUT / name).open('x', encoding='utf-8') as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')


def percentile(values, q):
    a = sorted(values)
    pos = (len(a) - 1) * q
    lo = math.floor(pos)
    hi = math.ceil(pos)
    return a[lo] + (a[hi] - a[lo]) * (pos - lo)


def main():
    assert not OUT.exists(), 'append-only evidence already exists'
    frozen = read(PARENT / 'delivery_manifest.json')['bindings']
    for name, expected in frozen.items():
        assert sha(ROOT / name) == expected, name
    rows = read(PARENT / 'raw_timing.json')
    reported = read(PARENT / 'analysis.json')
    assert len(rows) == 3840
    assert {r['state'] for r in rows} == set(range(48))
    assert all(r['ns'] > 0 and r['candidates'] >= 2 and r['index'] % 8 == 0 for r in rows)
    summaries = {}
    for method in ('C42', 'C43', 'C44', 'teacher'):
        rr = [r for r in rows if r['method'] == method]
        assert len(rr) == 960
        assert {(r['state'], r['round']) for r in rr} == {
            (s, q) for s in range(48) for q in range(20)}
        values = [r['ns'] / 1000 for r in rr]
        summaries[method] = dict(calls=len(rr), mean_us=statistics.mean(values),
            median_us=statistics.median(values), p95_us=percentile(values, .95))
        for key, value in summaries[method].items():
            assert abs(value - reported['summary']['all'][method][key]) < 1e-8
    ratios = {m: summaries[m]['mean_us'] / summaries['teacher']['mean_us']
        for m in ('C42', 'C43', 'C44')}
    for method, value in ratios.items():
        assert abs(value - reported['C_over_teacher_mean_ratio'][method]) < 1e-12
    OUT.mkdir(parents=True)
    write('cost_arithmetic_review.json', dict(passed=True, independent_stdlib_reaggregation=True,
        public_states=48, timed_calls=3840, all_states_cross_flow_competition=True,
        summaries=summaries, C_over_teacher_mean_ratio=ratios,
        new_training=False, new_rollouts=False, new_teacher_calls=0))
    write('decision.json', dict(execution_and_review_passed=True,
        three_arms=['A_public_history_without_explicit_ZY_PPO',
                    'B_same_history_with_explicit_ZY_PPO', 'C_same_B_states_teacher_BC'],
        learning_seeds=[42, 43, 44], episodes_per_arm=100, fresh_heldout_tapes=100,
        explicit_VQ_B_vs_A_better_equal_worse=[2, 1, 0],
        B_vs_C_better_equal_worse=[0, 0, 3], teacher_best_mean_J=True,
        C_faster_than_teacher=False, cost_scope='48 fixed competition states, current CPU implementation',
        full_metric_dominance=False, statistical_significance_claim=False,
        universal_RL_unnecessary_claim=False, development_only=True,
        G8_original=False,
        next_priority='consolidate verified model, structural rule, information and effect boundaries; '
                      'restrict RL and learned-over-teacher innovation claims'))
    for p in (PARENT / 'delivery_manifest.json', FINDINGS, Path(__file__).resolve()):
        frozen[p.relative_to(ROOT).as_posix()] = sha(p)
    write('entry.json', dict(parent=str(PARENT.relative_to(ROOT)),
        findings=str(FINDINGS.relative_to(ROOT)), source_bindings=len(frozen),
        mutable_navigation_excluded='CURRENT_DELIVERY.md', new_training=False,
        new_rollouts=False, G8_original=False))
    for name, expected in frozen.items():
        assert sha(ROOT / name) == expected, name
    for p in OUT.rglob('*'):
        if p.is_file():
            frozen[p.relative_to(ROOT).as_posix()] = sha(p)
    write('delivery_manifest.json', dict(bindings=frozen, external={},
        development_only=True, G8_original=False))
    print(json.dumps(dict(passed=True, bindings=len(frozen), cost_ratios=ratios,
        findings=str(FINDINGS), G8_original=False), ensure_ascii=False))


if __name__ == '__main__':
    main()
