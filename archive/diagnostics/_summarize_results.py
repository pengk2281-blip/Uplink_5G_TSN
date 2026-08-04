"""Summarize paper_figures_results.pkl into a concise comparison vs paper targets."""
import pickle, json, numpy as np

d = pickle.load(open('results/paper_figures_results.pkl', 'rb'))

PAPER_TARGETS = {
    ('beta', 'light', 'peak'): 13.71,
    ('beta', 'heavy', 'peak'): 100.0,
    ('poisson', 'light', 'overall'): 8.68,
    ('poisson', 'heavy', 'overall'): 40.13,
}

print("=" * 80)
print("FIG 6/7 SUMMARY")
print("Paper targets: BeL peak=13.71, BeH peak=100, PoL overall=8.68, PoH overall=40.13")
print("=" * 80)
for dist in ['beta', 'poisson']:
    if dist not in d['fig6_7']:
        continue
    f = d['fig6_7'][dist]
    print(f"\n--- Distribution: {dist} ---")
    for scen in ['light', 'heavy']:
        if scen not in f:
            continue
        s = f[scen]
        gb = np.array(s['gb_enhanced'], dtype=float)
        mcg = np.array(s['mcg_no_gb'], dtype=float)
        scg = np.array(s['scg'], dtype=float)
        flow = np.array(s['flow_counts'], dtype=float)
        overall_imp = (gb.sum() - mcg.sum()) / mcg.sum() * 100
        if dist == 'beta':
            peak_idx = int(0.4 * len(flow))
            hw = 5
        else:
            peak_idx = int(np.argmax(flow))
            hw = 5
        lo, hi = max(0, peak_idx-hw), min(len(flow), peak_idx+hw+1)
        gb_peak = float(np.mean(gb[lo:hi]))
        mcg_peak = float(np.mean(mcg[lo:hi]))
        peak_imp = (gb_peak - mcg_peak) / mcg_peak * 100
        if dist == 'beta':
            metric_used = 'peak'
            value = peak_imp
            target = PAPER_TARGETS.get((dist, scen, 'peak'))
        else:
            metric_used = 'overall'
            value = overall_imp
            target = PAPER_TARGETS.get((dist, scen, 'overall'))
        diff = value - target
        print(f"  {scen}: metric={metric_used}, value={value:.2f}%, target={target:.2f}%, diff={diff:+.2f}pp")
        print(f"     overall_imp={overall_imp:.2f}%, peak_imp={peak_imp:.2f}%")
        print(f"     gb_sum={gb.sum():.0f}, mcg_sum={mcg.sum():.0f}, scg_sum={scg.sum():.0f}")

print("\n" + "=" * 80)
print("FIG 8 SUMMARY (paper targets: BeL +9.9%, BeH +24.9%, PoL +9.1%, PoH +23.7%)")
print("=" * 80)
PAPER_FIG8 = {'light_beta': 9.9, 'heavy_beta': 24.9, 'light_poisson': 9.1, 'heavy_poisson': 23.7}
for scen in ['light_beta', 'heavy_beta', 'light_poisson', 'heavy_poisson']:
    if scen not in d['fig8']:
        continue
    s = d['fig8'][scen]
    proposed = np.array(s['proposed_cqf'], dtype=float)
    mcg = np.array(s['mcg_cqf'], dtype=float)
    scg = np.array(s['scg_cqf'], dtype=float)
    imp_cqf = (proposed.mean() - mcg.mean()) / mcg.mean() * 100
    target = PAPER_FIG8[scen]
    print(f"  {scen}: imp={imp_cqf:+.2f}%, target={target:+.2f}%, diff={imp_cqf-target:+.2f}pp")
    print(f"     proposed_mean={proposed.mean():.0f}, mcg_mean={mcg.mean():.0f}, scg_mean={scg.mean():.0f}")

print("\n" + "=" * 80)
print("FIG 11/12 SUMMARY (CMA-PPO vs CMA-DDQN convergence)")
print("Paper: CMA-PPO > CMA-DDQN, heavy scenario PPO advantage > light scenario")
print("=" * 80)
for scen in ['light', 'heavy']:
    if scen not in d['fig11_12']:
        continue
    s = d['fig11_12'][scen]
    print(f"  {scen}:")
    for dist in ['beta', 'poisson']:
        if dist not in s:
            continue
        sd = s[dist]
        summary = sd.get('training_summary', {})
        if summary:
            ppo_final = summary.get('cmappo_final_mean', 0)
            ddqn_final = summary.get('ddqn_final_mean', 0)
            ppo_adv = (ppo_final - ddqn_final) / ddqn_final * 100 if ddqn_final > 0 else 0
            print(f"    {dist}: PPO final={ppo_final:.0f}, DDQN final={ddqn_final:.0f}, PPO_adv={ppo_adv:+.2f}%")

print("\n" + "=" * 80)
print("FIG 9/10 SUMMARY")
print("=" * 80)
if 'fig9_10' in d:
    for scen in ['cl_la', 'es_cl']:
        if scen not in d['fig9_10']:
            continue
        s = d['fig9_10'][scen]
        print(f"  {scen}: keys = {list(s.keys())[:20]}")
