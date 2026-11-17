"""Paired session statistics; no packet pooling or favorable-seed selection."""
import numpy as np
from .data import spec


def contrast(matrix,*,min_effect=0.,flow_deltas=None,bootstrap=True):
    x=np.asarray(matrix,dtype=float)
    if x.ndim!=2 or x.shape[0]!=3 or x.shape[1]<2 or not np.isfinite(x).all():
        raise ValueError('complete 3-seed paired session matrix required')
    cfg=spec()['confirmation']['bootstrap']
    mean=float(x.mean());seed_means=x.mean(axis=1)
    leave_one=[float(np.delete(x,j,axis=1).mean()) for j in range(x.shape[1])]
    flow_deltas={} if flow_deltas is None else flow_deltas
    protection=all(v>=-.01-1e-12 for v in flow_deltas.values())
    result={'effect':mean,'seed_means':seed_means.tolist(),
            'all_seeds_nonnegative':bool(np.all(seed_means>=-1e-12)),
            'leave_one_session_min':min(leave_one),'flow_deltas':flow_deltas,
            'flow_protection':protection}
    if bootstrap:
        rng=np.random.default_rng(cfg['seed'])
        rows=rng.integers(0,x.shape[0],size=(cfg['replicates'],x.shape[0]))
        columns=rng.integers(0,x.shape[1],size=(cfg['replicates'],x.shape[1]))
        draws=x[rows[:,:,None],columns[:,None,:]].mean(axis=(1,2))
        alpha=cfg['pointwise_alpha']
        family_alpha=cfg['joint_alpha']/cfg['family_size']
        result['paired_95_interval']=np.quantile(draws,[alpha/2,1-alpha/2]).tolist()
        result['family_95_interval']=np.quantile(draws,[family_alpha/2,1-family_alpha/2]).tolist()
        qualifies=(mean>=min_effect-1e-12 and mean>0 and result['all_seeds_nonnegative']
                   and min(leave_one)>0 and protection and result['paired_95_interval'][0]>0)
        result['pointwise_pass']=bool(qualifies)
        result['joint_pass']=bool(qualifies and result['family_95_interval'][0]>0)
    return result


def flow_difference(left,right):
    values={}
    for flow in ('A0','A1','B0','B1','E1'):
        delta=[]
        for l,r in zip(left,right):
            a,b=l['flow'][flow],r['flow'][flow]
            if (a is None)!=(b is None):
                raise ValueError('paired session flow denominator mismatch')
            if a is not None:
                delta.append(a-b)
        if delta:
            values[flow]=float(np.mean(delta))
    return values


def key(seed,arm,namespace,session,mode='greedy',quota=1):
    return f'{seed}/{arm}/{namespace}/{session}/{mode}/K{quota}'


def evaluate(records,namespace,locked_rule=None):
    cfg=spec();seeds=cfg['seeds'];ids=cfg['datasets'][namespace+'_ids']
    rules=cfg['rules']
    if locked_rule is None:
        locked_rule=max(rules,key=lambda rule:np.mean([records[key('rule',rule,namespace,i)]['P_s'] for i in ids]))
    comparisons={
        'guided-rule':('VQ_guided',locked_rule),
        'guided-history':('VQ_guided','history'),
        'guided-plain':('VQ_guided','VQ_plain'),
        'plain-history':('VQ_plain','history')}
    result={}
    for name,(left_arm,right_arm) in comparisons.items():
        matrix=[];left=[];right=[]
        for seed in seeds:
            row=[]
            for i in ids:
                a=records[key(seed,left_arm,namespace,i)]
                b=records[key('rule' if name=='guided-rule' else seed,right_arm,namespace,i)]
                row.append(a['P_s']-b['P_s']);left.append(a);right.append(b)
            matrix.append(row)
        threshold=.005 if name=='guided-rule' else 0.
        result[name]=contrast(matrix,min_effect=threshold,flow_deltas=flow_difference(left,right),
                              bootstrap=(namespace=='confirmation'))
    identity=all(records[key(seed,'VQ_guided',namespace,i)]['signature']==
                 records[key('rule',locked_rule,namespace,i)]['signature'] for seed in seeds for i in ids)
    signals=[]
    for name,c in result.items():
        if (c['effect']>0 and sum(x>0 for x in c['seed_means'])>=2
                and min(c['seed_means'])>=-.01 and c['flow_protection']):
            signals.append(name)
    return {'namespace':namespace,'locked_rule':locked_rule,'contrasts':result,
            'guided_all_seeds_rule_equivalent':identity,'development_signals':signals,
            'development_gate':bool(signals and not identity)}


def generalization(records,*,has_confirmation):
    """Train replay is a fixed two-session diagnostic, not a robust train estimate."""
    result=[]
    cfg=spec()
    for seed in cfg['seeds']:
        train=cfg['datasets']['train_ids_by_seed'][str(seed)][:2]
        for arm in cfg['arms']:
            train_mean=float(np.mean([records[key(seed,arm,'train',i)]['P_s'] for i in train]))
            development=float(np.mean([records[key(seed,arm,'development',i)]['P_s'] for i in cfg['datasets']['development_ids']]))
            row={'seed':seed,'arm':arm,'fixed_train_replay_n':2,'train_greedy_mean':train_mean,
                 'development_greedy_mean':development,'train_minus_development':train_mean-development,
                 'scope':'first two training sessions only; diagnostic, not training-distribution guarantee'}
            if has_confirmation:
                confirmation=float(np.mean([records[key(seed,arm,'confirmation',i)]['P_s'] for i in cfg['datasets']['confirmation_ids']]))
                row.update(confirmation_greedy_mean=confirmation,train_minus_confirmation=train_mean-confirmation,
                           development_minus_confirmation=development-confirmation)
            result.append(row)
    return result
