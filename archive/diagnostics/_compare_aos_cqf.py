import json
d = json.load(open('results/paper_figures_results_utilization_modes.json'))
groups = d['groups']
for g in ['cl_la', 'es_cl']:
    print('===', g, '===')
    for dist in ['beta', 'poisson']:
        print('---', dist, '---')
        cqf = groups[g][dist]['cqf']
        aos = groups[g][dist]['aos_cqf']
        # Compare all modes
        for mode in cqf.keys():
            c = cqf[mode]
            a = aos[mode]
            same = (c == a)
            diff = [round(a[i]-c[i], 2) for i in range(len(c))]
            print('  %s: same=%s, diff(aos-cqf)=%s' % (mode, same, diff if not same else 'IDENTICAL'))
