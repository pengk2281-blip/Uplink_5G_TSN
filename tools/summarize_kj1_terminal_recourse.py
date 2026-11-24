"""Pair the frozen terminal-ranking receipts by source; audit identities and resource deltas."""
from collections import Counter
import gzip
import json
from pathlib import Path

import numpy as np

from tools import check_kj1_terminal_recourse as study

w = study.w
OUT = study.OUT


def load_rows(path):
    with gzip.open(path,'rt',encoding='utf8') as f:
        return [json.loads(line) for line in f]


def attributes(delta):
    return dict(net=len(delta['gained'])-len(delta['lost']), gained=len(delta['gained']),
                lost=len(delta['lost']), flex=delta['flex'], actual=delta['dg_actual_prb_symbols'],
                reserved=delta['dg_reserved_prb_symbols'],empty=delta['empty_dg'],grants=delta['grants'])


def delivered(base,delta):
    gains, losses = ({tuple(x) for x in delta[k]} for k in ('gained','lost'))
    assert not gains & base and losses <= base
    return (base-losses) | gains


def main():
    rows = load_rows(OUT/'episodes.jsonl.gz')
    old_dir = study.trace.OUT
    rank_file = old_dir/'terminal_rank.jsonl.gz'
    metadata = json.loads((old_dir/'terminal_rank.json').read_text('utf8'))
    assert w.base.checksum(rank_file) == metadata['receipt']
    strict = {(r['seed'],r['rep']):r for r in load_rows(rank_file) if not r['ties']}
    assert [(r['seed'],r['rep']) for r in rows]==[(s,r) for s in w.HELD for r in w.base.REPLICAS]
    results = []
    before = Counter()
    timely_totals = {r:Counter() for r in w.base.REPLICAS}
    fork_count, contexts, forks = Counter(), Counter(), []
    for row in rows:
        seed,rep = row['seed'],row['rep']
        ref = study.trace.read_expected(seed)
        heads = {k:{tuple(x[:2]) for x in ref[k]['events'] if x[-1]} for k in (0,rep)}
        arms = row['arms']
        terminal = strict[seed,rep]
        endpoints = dict(short=heads[0], deadline=delivered(heads[rep],terminal['ppo']))
        assert endpoints['deadline'] == delivered(heads[0],terminal['look'])
        metrics = dict(short=attributes(arms['original']['vs_short']),
                       deadline=attributes(terminal['ppo']))
        metrics['short'] = {k:-v for k,v in metrics['short'].items()}
        for arm,data in arms.items():
            diff = data['vs_ppo']
            endpoints[arm] = delivered(heads[rep],diff)
            assert endpoints[arm]==delivered(heads[0],data['vs_short'])
            for key in ('empty_dg','dg_reserved_prb_symbols','dg_actual_prb_symbols'):
                assert diff[key]==data['costs'].get(key,0)-ref[rep]['cost'].get(key,0)
            assert len(data['flows'])==12 and all(data['flows'][i]==100 for i in range(12) if i not in w.policy.FLEX)
            metrics[arm] = attributes(diff)
        one = {}
        for label, on in endpoints.items():
            timely_totals[rep][label]+=len(on)
        timely_totals[rep]['events']+=len(ref[rep]['events'])
        for b in ('short','original','deadline','omit_debt','omit_old'):
            changes = {k:metrics['full'][k]-metrics[b][k] for k in metrics['full']}
            changes['gained'] = len(endpoints['full']-endpoints[b])
            changes['lost'] = len(endpoints[b]-endpoints['full'])
            assert changes['net']==changes['gained']-changes['lost']
            one[b]=changes
        results.append(one)
        before.update(arms['original']['count'])
        f = row['fork']
        if f is None:
            continue
        m = attributes(f['delta'])
        forks.append(dict(seed=seed,rep=rep,batch=f['batch'],micro=f['micro'],**m))
        fork_count['n']+=1
        fork_count['positive' if m['net']>0 else 'negative' if m['net']<0 else 'tie']+=1
        for k in ('net','gained','lost','actual','reserved'):
            fork_count[k]+=m[k]
        for label, obs in f['observations'].items():
            for k in ('same_selected','next_selected','next_public_opportunity'):
                fork_count[label+'_'+k]+=obs.get(k,0)
            fork_count[label+'_next_opportunity_if_deferred']+=int(not obs.get('same_selected') and obs.get('next_public_opportunity',0))
        for name,v in zip(('required_now','required_next','old_ready','possible_old_retry'),f['context']):
            contexts[name]+=v>0
    boot=np.random.default_rng(4096).integers(0,len(w.HELD),(10000,len(w.HELD)))
    paired={}
    for b,compare in results[0].items():
        table = {}
        for metric in compare:
            vals=np.asarray([x[b][metric] for x in results]).reshape(24,2)
            means=vals.mean(1)
            table[metric]=dict(reps=vals.sum(0).tolist(),mean=float(means.mean()),
                               ci=np.quantile(means[boot].mean(1),[.025,.975]).tolist())
        count=Counter()
        for d in results:
            a=d[b]
            if abs(a['actual'])<=180 and abs(a['reserved'])<=180:
                count['n']+=1
                count['better' if a['net']>0 else 'worse' if a['net']<0 else 'equal']+=1
                count['net']+=a['net']
        paired[b]=dict(stats=table,observed_within_band=count)
    files=[OUT/'PROTOCOL.md',OUT/'episodes.jsonl.gz',Path(study.__file__),Path(__file__),
           study.trace.OUT/'terminal_rank.jsonl.gz',w.OUT/'completion.json']
    w.base.save(OUT/'audit.json',dict(pairs=len(rows),opportunities=before,timely_totals=timely_totals,
        full_vs=paired,fork_counts=fork_count,fork_context=contexts,forks=forks,
        sha256={str(f.resolve().relative_to(w.base.ROOT)):w.base.checksum(f) for f in files}))
    print('Verified',len(rows),'pairs and',len(forks),'same-prefix comparisons.')


if __name__=='__main__':
    main()
