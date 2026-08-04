import pickle
d = pickle.load(open('results/paper_figures_results.pkl', 'rb'))
fig910 = d['fig9_10']
print('Fig.9/10 success/latency/utilization summary')
print('=' * 80)
for g in ['cl_la', 'es_cl']:
    print('===', g, '===')
    for dist in ['beta', 'poisson']:
        data = fig910[g][dist]
        print('---', dist, '---')
        print('  injection_counts:', fig910[g]['injection_counts'])
        print('  cqf_success:     ', [round(x, 1) for x in data['cqf_success']])
        print('  aos_cqf_success: ', [round(x, 1) for x in data['aos_cqf_success']])
        diff = [round(a-c, 1) for a, c in zip(data['aos_cqf_success'], data['cqf_success'])]
        print('  diff(aos-cqf):   ', diff)
        print('  cqf_latency:     ', [round(x, 2) for x in data['cqf_latency']])
        print('  aos_cqf_latency: ', [round(x, 2) for x in data['aos_cqf_latency']])
        print('  cqf_util:        ', [round(x, 2) for x in data['cqf_utilization']])
        print('  aos_cqf_util:    ', [round(x, 2) for x in data['aos_cqf_utilization']])
