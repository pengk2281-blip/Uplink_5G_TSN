"""Comprehensive Fig.10 audit against paper expectations."""
import pickle

d = pickle.load(open('results/paper_figures_results.pkl', 'rb'))
fig910 = d['fig9_10']

print('=' * 72)
print('Fig.10 Comprehensive Audit')
print('=' * 72)

print("""
Paper L2191-2212 specifies:
  Fig.10(a) cl_la latency: AoS+CQF and CQF "nearly identical" (both Beta & Poisson)
  Fig.10(b) es_cl latency: AoS+CQF "can decrease the transmission latency"
  Fig.10(c) cl_la utilization: "almost the same"
  Fig.10(d) es_cl utilization: AoS+CQF "improve by up to 50%"

Paper L2209-2212 causal chain:
  AoS discards deadline-exceeding flows
  -> reducing average latency
  -> improving effective utilization rate
""")

print('--- Current Results ---')
for group in ['cl_la', 'es_cl']:
    print(f'\n=== {group} ===')
    for dist in ['beta', 'poisson']:
        data = fig910[group][dist]
        aos_lat = data['aos_cqf_latency']
        cqf_lat = data['cqf_latency']
        aos_succ = data['aos_cqf_success']
        cqf_succ = data['cqf_success']

        print(f'\n  {dist}:')
        print(f'    Latency @60k: CQF={cqf_lat[-1]:.1f}us AoS={aos_lat[-1]:.1f}us '
              f'ratio={aos_lat[-1]/cqf_lat[-1]:.2f}')
        print(f'    Latency curve CQF: {[f"{l:.0f}" for l in cqf_lat]}')
        print(f'    Latency curve AoS: {[f"{l:.0f}" for l in aos_lat]}')

        # All utilization modes
        for mode in ['forwarding_only', 'queue_occupied', 'forwarding_resource', 'success_resource']:
            aos_u = data['aos_cqf_utilization_modes'][mode]
            cqf_u = data['cqf_utilization_modes'][mode]
            ratio = aos_u[-1] / cqf_u[-1] if cqf_u[-1] > 0 else 0
            print(f'    {mode} @60k: CQF={cqf_u[-1]:.1f}% AoS={aos_u[-1]:.1f}% ratio={ratio:.2f}')
