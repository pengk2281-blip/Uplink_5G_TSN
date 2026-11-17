"""Paired environment-cluster statistics and immutable stage decisions."""
import numpy as np

from .data import spec, ids
from ..thesis_batch_guidance_v2.interfaces import FLOW_IDS


def key(namespace, seed, arm, episode, session, replicate):
    return f'{namespace}/{seed}/{arm}/e{episode:02d}/{session}/r{replicate}'


def clusters(records, namespace, seed, arm, episode):
    result = []
    reps = spec()['sampling_replicates'] if seed != 'rule' or arm == 'anchor_only' else [0]
    sessions = ids('train',seed)[:2] if namespace == 'train' else ids(namespace)
    for session in sessions:
        group = [records[key(namespace,seed,arm,episode,session,r)] for r in reps]
        row = {'session':session}
        for name in ('P_s','attempts','RB_symbols','report_bytes','elapsed_seconds','decision_seconds_mean'):
            row[name] = float(np.mean([g[name] for g in group]))
        row['flow'] = {}
        for f in FLOW_IDS:
            values = [g['flow'][f] for g in group]
            if any(v is None for v in values) and not all(v is None for v in values):
                raise ValueError('replicates changed traffic support')
            row['flow'][f] = None if values[0] is None else float(np.mean(values))
        result.append(row)
    return result


def mean(rows):
    out = {n:float(np.mean([r[n] for r in rows])) for n in ('P_s','attempts','RB_symbols','report_bytes','elapsed_seconds','decision_seconds_mean')}
    out['flow'], out['flow_support'] = {}, {}
    for f in FLOW_IDS:
        values = [r['flow'][f] for r in rows if r['flow'][f] is not None]
        out['flow'][f] = None if not values else float(np.mean(values))
        out['flow_support'][f] = len(values)
    return out


def flow_delta(left, right):
    out = {}
    for f in FLOW_IDS:
        values = []
        for a,b in zip(left,right):
            x,y = a['flow'][f],b['flow'][f]
            if (x is None) != (y is None):
                raise ValueError('paired support mismatch')
            if x is not None:
                values.append(x-y)
        out[f] = None if not values else float(np.mean(values))
    return out


def quality(left, right, bootstrap=False):
    difference = np.asarray([a['P_s']-b['P_s'] for a,b in zip(left,right)])
    flow = flow_delta(left,right)
    out = {'total_delta':float(difference.mean()),'flow_delta':flow,
           'point_pass':bool(difference.mean() >= -.005-1e-12 and
                             all(v is not None and v >= -.01-1e-12 for v in flow.values()))}
    if bootstrap:
        rng = np.random.default_rng(spec()['claims']['bootstrap']['seed'])
        columns = rng.integers(0,len(left),size=(10000,len(left)))
        out['total_lower95'] = float(np.quantile(difference[columns].mean(1),.05))
        out['flow_lower95'], out['flow_lower_joint95'] = {}, {}
        for f in FLOW_IDS:
            values = np.asarray([np.nan if a['flow'][f] is None else a['flow'][f]-b['flow'][f]
                                 for a,b in zip(left,right)])
            draws = values[columns]
            counts = np.isfinite(draws).sum(1)
            if np.any(counts == 0):
                lo = joint = None
            else:
                averages = np.nansum(draws,axis=1)/counts
                lo = float(np.quantile(averages,.05))
                joint = float(np.quantile(averages,.05/3))
            out['flow_lower95'][f],out['flow_lower_joint95'][f] = lo,joint
        out['confirmed_pass'] = bool(out['point_pass'] and out['total_lower95'] >= -.005-1e-12 and
                                      all(v is not None and v >= -.01-1e-12 for v in out['flow_lower95'].values()))
        total_joint = float(np.quantile(difference[columns].mean(1),.05/3))
        out['confirmed_family_pass'] = bool(out['point_pass'] and total_joint >= -.005-1e-12 and
                                      all(v is not None and v >= -.01-1e-12 for v in out['flow_lower_joint95'].values()))
    return out


def contrast(left_by_seed, right_by_seed, bootstrap=False, min_effect=0.):
    x = np.asarray([[a['P_s']-b['P_s'] for a,b in zip(left,right)]
                    for left,right in zip(left_by_seed,right_by_seed)])
    if x.shape[0] != 3 or not np.isfinite(x).all():
        raise ValueError('complete paired three-seed contrast required')
    flat_left = sum(left_by_seed,[])
    flat_right = sum(right_by_seed,[])
    flow = flow_delta(flat_left,flat_right)
    leave = [float(np.delete(x,j,axis=1).mean()) for j in range(x.shape[1])]
    seed_effects = x.mean(1)
    positive = np.maximum(seed_effects,0)
    out = {'effect':float(x.mean()),'seed_effects':seed_effects.tolist(),
           'environment_effects':x.mean(0).tolist(), 'leave_one_min':min(leave),
           'leave_one_max':max(leave),'flow_delta':flow,
           'flow_protection_point':bool(all(v is not None and v >= -.01-1e-12 for v in flow.values())),
           'all_seeds_nonnegative':bool(np.all(seed_effects >= -1e-12)),
           'max_positive_seed_share':None if positive.sum() == 0 else float(positive.max()/positive.sum())}
    if bootstrap:
        rng = np.random.default_rng(spec()['claims']['bootstrap']['seed'])
        row = rng.integers(0,3,size=(10000,3))
        col = rng.integers(0,x.shape[1],size=(10000,x.shape[1]))
        draws = x[row[:,:,None],col[:,None,:]].mean((1,2))
        out['paired_two_sided95'] = np.quantile(draws,[.025,.975]).tolist()
        out['lower95'] = float(np.quantile(draws,.05))
        out['lower_joint95'] = float(np.quantile(draws,.05/3))
        out['lower_joint_two_sided95'] = float(np.quantile(draws,.05/6))
        lower_flow = {}
        joint_flow = {}
        for f in FLOW_IDS:
            values = np.asarray([[np.nan if a['flow'][f] is None else a['flow'][f]-b['flow'][f]
                                  for a,b in zip(left,right)] for left,right in zip(left_by_seed,right_by_seed)])
            z = values[row[:,:,None],col[:,None,:]]
            count = np.isfinite(z).sum((1,2))
            if np.any(count == 0):
                lower_flow[f] = joint_flow[f] = None
            else:
                d = np.nansum(z,axis=(1,2))/count
                lower_flow[f] = float(np.quantile(d,.05))
                joint_flow[f] = float(np.quantile(d,.05/3))
        out['flow_lower95'],out['flow_lower_joint95'] = lower_flow,joint_flow
        basic = (out['effect'] >= min_effect-1e-12 and out['effect'] > 0
                 and out['all_seeds_nonnegative'] and min(leave) > 0 and out['flow_protection_point'])
        out['pointwise_pass'] = bool(basic and out['paired_two_sided95'][0] > 0 and
                                     all(v is not None and v >= -.01-1e-12 for v in lower_flow.values()))
        out['family_pass'] = bool(basic and out['lower_joint_two_sided95'] > 0 and
                                  all(v is not None and v >= -.01-1e-12 for v in joint_flow.values()))
    return out


def stage(records, episode, locked):
    reference = clusters(records,'development','rule',locked,0)
    values, qualities, groups = {}, {}, {}
    for arm in spec()['arms']:
        groups[arm] = [clusters(records,'development',s,arm,episode) for s in spec()['seeds']]
        values[arm] = [mean(rows) for rows in groups[arm]]
        qualities[arm] = [quality(rows,reference) for rows in groups[arm]]
    contrasts = {'guided-plain':contrast(groups['VQ_guided'],groups['VQ_plain']),
                 'plain-history':contrast(groups['VQ_plain'],groups['history']),
                 'guided-history':contrast(groups['VQ_guided'],groups['history']),
                 'guided-rule':contrast(groups['VQ_guided'],[reference]*3),
                 'guided-initial':contrast(groups['VQ_guided'],[clusters(records,'development',s,'initial_guided',0) for s in spec()['seeds']]),
                 'guided-anchor':contrast(groups['VQ_guided'],[clusters(records,'development','rule','anchor_only',0)]*3)}
    c = contrasts['guided-plain']
    all_quality = all(q['point_pass'] for q in qualities['VQ_guided'])
    partial = (c['effect'] >= .005-1e-12 and sum(v > 0 for v in c['seed_effects']) >= 2
               and min(c['seed_effects']) >= -.01-1e-12 and c['flow_protection_point']
               and contrasts['guided-rule']['effect'] >= -.05-1e-12)
    return {'episode':episode,'reference':mean(reference),'values':values,'quality':qualities,
            'contrasts':contrasts, 'stage16_pass':bool(all_quality or partial),
            'stage16_all_guided_quality':all_quality,'stage16_partial_signal':bool(partial)}
