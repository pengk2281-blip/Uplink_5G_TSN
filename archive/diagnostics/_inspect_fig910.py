import json
d = json.load(open('results/paper_figures_results_utilization_modes.json'))
groups = d['groups']
for g in ['cl_la', 'es_cl']:
    print('===', g, '===')
    gg = groups[g]
    print('keys:', list(gg.keys()))
    for dist in ['beta', 'poisson']:
        if dist in gg:
            arr = gg[dist]
            print('  %s type=%s' % (dist, type(arr).__name__))
            if isinstance(arr, list) and arr:
                print('  first item keys:', list(arr[0].keys()) if isinstance(arr[0], dict) else arr[0])
                print('  first item:', arr[0])
            elif isinstance(arr, dict):
                print('  keys:', list(arr.keys())[:5])
                first_key = list(arr.keys())[0]
                print('  first entry (%s):' % first_key, arr[first_key])
