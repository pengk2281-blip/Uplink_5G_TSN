import pickle, numpy as np

with open('artifacts/legacy_5g/results/paper_figures_results.pkl', 'rb') as f:
    data = pickle.load(f)
f67 = data['fig6_7']

print('PoH Root Cause: Why 50.54% vs target 40.13%?')
print('=' * 80)

for dist in ('poisson', 'beta'):
    gb = np.array(f67[dist]['heavy']['gb_enhanced'])
    mcg = np.array(f67[dist]['heavy']['mcg_no_gb'])
    fc = np.array(f67[dist]['heavy']['flow_counts'])

    total_gb = gb.sum()
    total_mcg = mcg.sum()
    total_fc = fc.sum()
    imp = (total_gb - total_mcg) / total_mcg * 100

    rescue = total_gb - total_mcg
    gf_rate = total_mcg / total_fc * 100
    gb_rate = total_gb / total_fc * 100
    rescue_pct = rescue / total_fc * 100

    label = dist.upper()
    print(f'\n  {label} heavy:')
    print(f'    Total flows:    {total_fc:.0f}')
    print(f'    MCG success:    {total_mcg:.0f} ({gf_rate:.1f}%)')
    print(f'    GB enhanced:    {total_gb:.0f} ({gb_rate:.1f}%)')
    print(f'    GB rescue:      {rescue:.0f} ({rescue_pct:.1f}%)')
    print(f'    Improvement:    {imp:.2f}%')

# Collision statistics from the diagnostic run
# (from diag_gb_eligibility output): PoH GF success=38%, BeH GF success=27.4%
print(f'\n  GF success rates (from diagnostic):')
print(f'    PoH: 38.0% GF success → 62% fail → GB candidates')
print(f'    BeH: 27.4% GF success → 72.6% fail → GB candidates')
print(f'    PoH has LOWER GF fail rate, but HIGHER improvement')
print(f'    → PoH GB mechanism is more effective per failed flow')

# GB eligibility and success rates from diagnostic
print(f'\n  GB pipeline (diagnostic data, 200sf/3runs):')
print(f'    PoH: eligibility=69.1%, success=27.6%, overall_imp=30.95%')
print(f'    BeH: eligibility=69.6%, success=16.2%, overall_imp=27.81%')
print(f'    PoL: eligibility=63.1%, success=82.0%, overall_imp=11.52%')
print(f'    BeL: eligibility=64.2%, success=76.3%, overall_imp=18.81%')
print(f'\n  Key: PoH GB success=27.6% (low per-flow) but 69.1% eligibility (many candidates)')
print(f'       → total GB rescue = high volume × low rate = moderate')
print(f'       BeH GB success=16.2% (even lower) with same eligibility')
print(f'       → total GB rescue = high volume × very low rate = less effective')
