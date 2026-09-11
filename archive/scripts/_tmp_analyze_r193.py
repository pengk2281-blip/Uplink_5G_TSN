import json
from pathlib import Path

d = json.loads(Path(r'C:\Users\KPP\Desktop\复现\Uplink_5G_TSN'
                    r'\logs\perturb_phi_estimator_robustness_gate.json')
               .read_text(encoding='utf-8'))
reps = d['replays']

rows = []
for k, rec in reps.items():
    arm = rec['arms']['stamp0.20']
    m100 = arm['tolerant_w100']
    m300 = arm['tolerant_w300_phi']
    rows.append((m100['abs_err'], k, m100['phi_hat'],
                 m100['phi_arrival_true'], m300['abs_err'],
                 m100['tp'], m100['fp'], m100['fn'],
                 rec['n_periodic_truth']))
rows.sort(reverse=True)
print('worst 12 stamp0.20 replays by |phi_err| W100:')
print('err100  replay                        phi_hat  true    err300  tp    fn    n_per')
for r in rows[:12]:
    print('%.4f  %-29s %.4f   %.4f  %.4f  %4d  %4d  %4d'
          % (r[0], r[1], r[2], r[3], r[4], r[5], r[7], r[8]))

n_over_010 = sum(1 for r in rows if r[0] > 0.10)
n_over_010_w300 = sum(1 for r in rows if r[4] > 0.10)
print()
print('W100: replays with err>0.10: %d/150; W300: %d/150'
      % (n_over_010, n_over_010_w300))
phi1 = [r for r in rows if '@phi1' in r[1]]
print('phi=1 replays: n=%d, max err100=%.4f'
      % (len(phi1), max(r[0] for r in phi1) if phi1 else -1))
lo = [r for r in rows if '@phi0.25' in r[1]]
print('phi=0.25 replays: n=%d, max err100=%.4f'
      % (len(lo), max(r[0] for r in lo) if lo else -1))
mid = [r for r in rows if '@phi0.5' in r[1]]
print('phi=0.5 replays: n=%d, max err100=%.4f'
      % (len(mid), max(r[0] for r in mid) if mid else -1))
