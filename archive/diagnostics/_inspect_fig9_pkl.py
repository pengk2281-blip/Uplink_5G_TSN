import pickle
d = pickle.load(open('results/paper_figures_results.pkl', 'rb'))
print('Top keys:', list(d.keys()))
fig910 = d.get('fig9_10', {})
if not fig910:
    fig910 = d.get('fig910', {})
print('fig9_10 keys:', list(fig910.keys()) if fig910 else 'NOT FOUND')
if fig910:
    for g in ['cl_la', 'es_cl']:
        if g in fig910:
            print('===', g, '===')
            gg = fig910[g]
            print('  keys:', list(gg.keys()))
            for dist in ['beta', 'poisson']:
                if dist in gg:
                    print('  ---', dist, '---')
                    data = gg[dist]
                    print('    type:', type(data).__name__)
                    if isinstance(data, dict):
                        print('    keys:', list(data.keys()))
                        for sched in ['cqf', 'aos_cqf']:
                            if sched in data:
                                arr = data[sched]
                                print('    %s:' % sched)
                                if isinstance(arr, list):
                                    print('      len:', len(arr))
                                    if arr and isinstance(arr[0], dict):
                                        print('      first:', arr[0])
                                    else:
                                        print('      first 5:', arr[:5])
                                        print('      last 5:', arr[-5:])
