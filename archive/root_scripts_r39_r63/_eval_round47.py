"""Round 47 evaluation: GF-GB interference fix verification."""
from reproduction.fig67 import compare_targets
import json

result = compare_targets(
    num_subframes=1000,
    eval_runs=3,
    seed=42,
    track='static',
    quiet=True
)

print('=' * 80)
print('Round 47: GF-GB Interference Fix - Static Track Results')
print('=' * 80)
profile = result['profile']
track = result['track']
norm_l1 = result['score']['normalized_l1']
abs_l1 = result['score']['absolute_l1']
print('Profile: {}, Track: {}'.format(profile, track))
print('NormL1 Score: {:.4f} (AbsL1: {:.2f})'.format(norm_l1, abs_l1))
print()
header = '{:<20} {:<10} {:>8} {:>8} {:>8} {:>8}'.format(
    'Scenario', 'Metric', 'Actual', 'Target', 'Delta', 'Status')
print(header)
print('-' * len(header))
for case_id, case in result['cases'].items():
    val = case['value']
    tgt = case['target']
    delta = val - tgt
    if abs(delta) < 5:
        status = 'PASS'
    elif abs(delta) < 15:
        status = 'WARN'
    else:
        status = 'FAIL'
    print('{:<20} {:<10} {:>8.2f} {:>8.2f} {:>+8.2f} {:>8}'.format(
        case_id, case['metric'], val, tgt, delta, status))
print()
print('Score breakdown:')
print(json.dumps(result['score'], indent=2))
