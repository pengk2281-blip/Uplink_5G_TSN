"""Audit paired grants and attribute a two-stage policy substitution."""
from collections import Counter, defaultdict
import base64
import csv
import json

import numpy as np

from tools import run_kj1_credit_prefix as ex

OUT, old, base = ex.OUT, ex.old, ex.base
FIELDS = ('on', 'flex', 'locked', 'actual', 'grants', 'empty', 'tb_retry')


def bits(out):
    payload = base64.b64decode(out['event_bits'])
    return np.unpackbits(np.frombuffer(payload, np.uint8))[:out['metrics']['events']]


def source_est(rows, field):
    groups = defaultdict(list)
    for row in rows:
        groups[row['seed']].append(row[field])
    if not groups:
        return None
    means = np.array([np.mean(v) for _, v in sorted(groups.items())])
    indices = np.random.default_rng(6104).integers(len(means), size=(10000, len(means)))
    lo, hi = np.quantile(means[indices].mean(axis=1), [.025, .975])
    return dict(mean=float(means.mean()), ci=[float(lo), float(hi)], sources=len(means),
                source_means={k: float(np.mean(v)) for k,v in sorted(groups.items())})


def direction(x):
    return 'up' if x > 1e-12 else 'down' if x < -1e-12 else 'equal'


def count(rows, field):
    return dict(Counter(direction(row[field]) for row in rows))


def prob(dist, action):
    return dist['p'][dist['menu'].index(action)]


def local_records(key, row, out):
    seed,lag,rep = key
    f,r = row['f'],row['r']
    origin = old.mode(row['orig'])
    case = dict(seed=seed, lag=lag, rep=rep, b=row['b'], m=row['m'], origin=origin,
                original_action=row['orig'], fresh_action=f, retry_action=r)
    reference_net = row['local']['bc'][1]['metrics']['on'] - row['local']['bc'][0]['metrics']['on']
    for name in ex.NAMES:
        a,b = row['local'][name]
        x,y = bits(a),bits(b)
        fresh_only,retry_only = int((x>y).sum()),int((y>x).sum())
        d = retry_only - fresh_only
        assert d == b['metrics']['on'] - a['metrics']['on']
        assert a['focus']['digest'] == b['focus']['digest'] == row['history']
        assert a['focus']['choice'] == f and b['focus']['choice'] == r
        model = a['focus']['distributions'][name]
        assert model == b['focus']['distributions'][name]
        prev_names = ['bc']
        if name.endswith('16'):
            prev_names.append(name[:2]+'4')
        for previous in prev_names:
            prev = row['local'][previous][0]['focus']['distributions'][previous]
            shift = model['retry_pair'] - prev['retry_pair']
            alt = r if origin == 'fresh' else f if origin == 'retry' else None
            orient = 1 if alt == r else -1
            pref = 1 if model['retry_pair'] > .5 else -1 if model['retry_pair'] < .5 else 0
            prev_pref = int(np.sign(prev['retry_pair'] - .5))
            w = r if d>0 else f
            v = dict(**case, d=d, fresh_only=fresh_only, retry_only=retry_only,
                     fresh_on=a['metrics']['on'],retry_on=b['metrics']['on'],
                     toward=shift*np.sign(d), full_toward=prob(model,w)-prob(prev,w) if d else 0,
                     weighted=shift*d, weighted_bc=shift*reference_net, retry_shift=shift,
                     flip_label=int(d*reference_net < 0), same_label=int(np.sign(d)==np.sign(reference_net)),
                     correct=int(d*pref>0), pair_mass=prob(model,r)+prob(model,f),
                     rank_help=int(d*pref>0 and d*prev_pref<=0),
                     rank_harm=int(d*pref<0 and d*prev_pref>=0),
                     top_changed=int(model['best']!=prev['best']),
                     top_other=int(model['best'] not in (r,f)), pair_r=model['retry_pair'],
                     old_r=prev['retry_pair'], raw_r=prob(model,r), raw_f=prob(model,f),
                     ref_full_r=prob(prev,r),ref_full_f=prob(prev,f))
            if alt is not None:
                v.update(alt_net=d*orient, alt_cond=shift*orient, alt_full=prob(model,alt)-prob(prev,alt))
            out[name,previous].append(v)


def early_records(key, row, out):
    seed,lag,rep = key
    nominees={row['f'], row['r']}
    for name,paths in row['earlier'].items():
        a,b = paths['BP'],paths['PP']
        record = dict(seed=seed,lag=lag,rep=rep,b=row['b'],m=row['m'],origin=old.mode(row['orig']),
                      different_early=int(a['early']!=b['early']))
        for f in FIELDS:
            bb,bp,pb,pp = [paths[k]['metrics'][f] for k in ('BB','BP','PB','PP')]
            early = .5*((bb-pb)+(bp-pp))
            local = .5*((bb-bp)+(pb-pp))
            assert early+local == bb-pp
            record.update({f+'_early': early, f+'_local': local, f+'_total': bb-pp})
            if f=='on':
                record.update(contrast=early-local, abs_early=abs(early), abs_local=abs(local),
                              conditional_early_P=bp-pp, conditional_early_B=bb-pb,
                              conditional_local_P=pb-pp, conditional_local_B=bb-bp,
                              endpoint_counts=[bb,bp,pb,pp])
        def opportunity(p):
            return set(p['focus']['menu']) if p['focus'] else set()
        mb,mp = opportunity(a), opportunity(b)
        record.update(both_B=int(nominees<=mb), both_P=int(nominees<=mp),
                      missing_B=int(not mb), missing_P=int(not mp), changed_menu=int(mb!=mp),
                      earlier_B=a['early'],earlier_P=b['early'], menu_B=sorted(mb),menu_P=sorted(mp),
                      nominated=sorted(nominees))
        for prefix, path in (('B',a),('P',b)):
            record['used_'+prefix] = [act for batch,_,act in path['early'] if batch==row['b'] and
                                      old.mode(act) in ('fresh','retry') and
                                      old.ue_of(act) in {old.ue_of(n) for n in nominees}]
        out[name].append(record)


def movement(rows):
    return dict(n=len(rows), conditional=count(rows,'alt_cond'), full=count(rows,'alt_full'),
                conditional_mean=float(np.mean([r['alt_cond'] for r in rows])) if rows else None,
                full_mean=float(np.mean([r['alt_full'] for r in rows])) if rows else None)


def summarize_local(rows):
    active=[r for r in rows if r['d']]
    d = dict(n=len(rows), fresh_win=sum(r['d']<0 for r in rows), retry_win=sum(r['d']>0 for r in rows),
             ties=len(rows)-len(active), fresh_only=sum(r['fresh_only'] for r in rows),
             retry_only=sum(r['retry_only'] for r in rows), conditional=count(active,'toward'),
             full=count(active,'full_toward'), ranking_correct=sum(r['correct'] for r in active),
             ranking_flips_help=sum(r['rank_help'] for r in active),
             ranking_flips_harm=sum(r['rank_harm'] for r in active),
             top_changed=sum(r['top_changed'] for r in rows),
             opposite_bc=sum(r['flip_label'] for r in rows), same_bc=sum(r['same_label'] for r in rows),
             top_other=sum(r['top_other'] for r in rows), weighted=source_est(rows,'weighted'),
             fixed_bc_label=source_est(rows,'weighted_bc'), mean_pair_mass=source_est(rows,'pair_mass'))
    for origin in ('fresh','retry','either'):
        selected=[r for r in rows if 'alt_net' in r and (r['origin']==origin or origin=='either')]
        for sign,label in ((1,'saves'),(-1,'displaces'),(0,'ties')):
            d[origin+'_'+label] = movement([r for r in selected if np.sign(r['alt_net']) == sign])
    return d


def summarize_earlier(rows):
    return dict(n=len(rows), early_changed=sum(r['different_early'] for r in rows),
                menu_changed=sum(r['changed_menu'] for r in rows),
                availability=dict(Counter(f"{r['both_B']}{r['both_P']}" for r in rows)),
                missing=[sum(r['missing_'+s] for r in rows) for s in ('B','P')],
                service_when_pair_lost_P=sum(r['both_B'] and not r['both_P'] and bool(r['used_P']) for r in rows),
                service_when_pair_lost_B=sum(r['both_P'] and not r['both_B'] and bool(r['used_B']) for r in rows),
                positive_negative_tie={k:count(rows,k) for k in ('on_early','on_local','on_total')},
                estimates={k:source_est(rows,k) for k in
                           ['contrast','abs_early','abs_local','conditional_early_P','conditional_early_B',
                            'conditional_local_P','conditional_local_B',
                            *(f+'_'+s for f in FIELDS for s in ('early','local','total'))]})


def main():
    reg = ex.read(OUT/'run.json')
    assert reg['status']=='complete' and len(reg['chunks'])==144
    for path, digest in reg['code_inputs'].items():
        assert base.checksum(base.ROOT/path)==digest
    local,early = defaultdict(list),defaultdict(list)
    checked=0
    for chunk,(key,parent) in zip(reg['chunks'],old.items(old.OUT/'mothers.jsonl.gz'),strict=True):
        assert key == chunk[:3]
        file = OUT / '_'.join(map(str,key))
        assert base.checksum(file.with_suffix('.json'))==chunk[5]
        assert base.checksum(file.with_suffix('.jsonl.gz'))==chunk[6]
        summary=ex.read(file.with_suffix('.json'))
        expected={}
        for row in summary['rows']:
            local_records(key,row,local)
            early_records(key,row,early)
            outs=[v for pair in row['local'].values() for v in pair]
            outs.extend(row.get('reference',{}).values())
            outs.extend(v for group in row['earlier'].values() for v in group.values())
            for v in outs:
                expected[row['b'],row['m'],v['receipt']] = v
        for (b,m,label),delta in old.items(file.with_suffix('.jsonl.gz')):
            outcome=expected.pop((b,m,label))
            block=old.expand_delta(parent,delta)
            rows=block['messages']
            flags=np.array([r[5] for r in rows[1200:]],np.uint8)
            assert np.array_equal(bits(outcome), flags)
            assert int(flags.sum())==outcome['metrics']['on'] and base.verify_contract(rows)==outcome['per_flow']
            cost=block['cost']
            assert outcome['metrics']['locked']==cost['dg_reserved_prb_symbols']
            assert outcome['metrics']['actual']==cost['dg_actual_prb_symbols']
            assert outcome['metrics']['grants']*4==cost['dci_cce']
            checked+=1
        assert not expected
    assert checked==sum(c[4] for c in reg['chunks'])
    result=dict(verified_receipts=checked, local={},earlier={},strata={},examples={})
    for split in ('development','validation'):
        filt=lambda r: (r['seed'] in old.FRESH_SOURCES)==(split=='validation')
        for (name,prev),all_rows in local.items():
            selected=[r for r in all_rows if filt(r)]
            assert len(selected)==(198 if split=='validation' else 291)
            label=f'{split}/{name}-{prev}'
            result['local'][label]=summarize_local(selected)
            result['strata'][label]={f'{lag}/{rep}':source_est(
                [r for r in selected if r['lag']==lag and r['rep']==rep],'weighted')
                for lag in base.CLOCKS for rep in base.REPLICAS}
    for name,rows in early.items():
        assert len(rows)==198
        result['earlier'][name]=summarize_earlier(rows)
        result['strata']['earlier/'+name]={f'{lag}/{rep}':{
            f:source_est([r for r in rows if r['lag']==lag and r['rep']==rep],f)
            for f in ('on_early','on_local','contrast')} for lag in base.CLOCKS for rep in base.REPLICAS}
        for sign,label in ((1,'help'),(-1,'harm')):
            candidates=[r for r in rows if r['both_B']!=r['both_P'] and sign*r['on_early']>0]
            result['examples'][name+'_'+label]=candidates[0] if candidates else None
    for name,records in [('paired_grants', [dict(model=k[0],reference=k[1],**r) for k,v in local.items() for r in v]),
                         ('earlier_choices',[dict(model=k,**r) for k,v in early.items() for r in v])]:
        fields=list(dict.fromkeys(k for row in records for k in row))
        with (OUT/(name+'.csv')).open('w',newline='',encoding='utf-8-sig') as stream:
            writer=csv.DictWriter(stream,fieldnames=fields)
            writer.writeheader()
            writer.writerows(records)
    base.save(OUT/'audit.json',result)
    print('verified',checked,'complete continuations')


if __name__=='__main__':
    main()
