"""Summarize the registered paired K-J1 compute comparison."""
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[1]/'r20_6g_tsn/artifacts/kj1_batch_compute_v1'
data = json.loads((OUT/'outcomes.json').read_text())
seeds = sorted(data)
arms = ['last_service','one','two','bc_73','bc_137','no_vq_73','no_vq_137','vq_73','vq_137']
times = defaultdict(list)
with gzip.open(OUT/'timing.csv.gz','rt') as f:
    for row in csv.DictReader(f):
        r, us = int(row['repeat']), int(row['ns'])/1000
        base = row['mode'], row['arm']
        times[base,'all'].append(us)
        times[base,r].append(us)
        if int(row['requests']) >= 2:
            times[base,'multiple'].append(us)

summary = {}
with (OUT/'flows.csv').open('w',newline='') as f, (OUT/'event_differences.csv').open('w',newline='') as d:
    flows, diffs = csv.writer(f), csv.writer(d)
    flows.writerow(['seed','arm','ue','generated','timely','longest_miss_run'])
    diffs.writerow(['seed','two_vs','ue','seq','two_saved_or_displaced'])
    for arm in arms:
        rows = [data[s][arm] for s in seeds]
        deltas = []
        saved = displaced = 0
        for s, row in zip(seeds,rows):
            flows.writerows((s,arm,*v) for v in row['flow'])
            good = set(map(tuple,row['timely']))
            two = set(map(tuple,data[s]['two']['timely']))
            for group,label in ((two-good,'saved'),(good-two,'displaced')):
                diffs.writerows((s,arm,*k,label) for k in sorted(group))
            saved += len(two-good)
            displaced += len(good-two)
            deltas.append(len(two)-len(good))
        def quant(mode):
            key = mode,arm
            assert len(times[key,'all']) == 3*12*205
            return dict(p50=np.percentile(times[key,'all'],50),p99=np.percentile(times[key,'all'],99),
                        p99_many=np.percentile(times[key,'multiple'],99),
                        rounds=[np.percentile(times[key,r],99) for r in range(3)])
        cost = {k:sum(row['resource'].get(k,0) for row in rows) for k in rows[0]['resource']}
        periodic = np.array([row['flow'][:12] for row in rows])
        assert np.all(periodic[:,:,1] == periodic[:,:,2]) and periodic[:,:,3].max() == 0
        n = [sum(v[1] for v in row['flow'][12:]) for row in rows]
        assert sum(n) == 4109
        idx = np.random.default_rng(11).integers(0,12,(20000,12))
        interval = np.percentile(100*np.array(deltas)[idx].sum(1)/np.array(n)[idx].sum(1),[2.5,97.5])
        summary[arm] = dict(timely=sum(len(row['timely']) for row in rows),cost=cost,
                            own=quant('own'),common=quant('common'),two_saved=saved,two_displaced=displaced,
                            two_minus_by_seed=deltas,paired_bootstrap_pp=interval.tolist())
(OUT/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
for a,s in summary.items():
    print(a,s['timely'],s['cost']['dci_cce']//4,s['cost']['empty_dg'],*[round(s['own'][k],1) for k in ('p50','p99')],
          round(s['common']['p99'],1),s['two_saved'],s['two_displaced'],s['two_minus_by_seed'])
