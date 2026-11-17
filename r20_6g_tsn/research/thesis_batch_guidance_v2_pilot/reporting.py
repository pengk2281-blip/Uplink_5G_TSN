"""Summaries of completed fixed jobs only; no simulations or weight selection."""
import numpy as np

from .data import spec
from .analysis import clusters,mean,quality,contrast,FLOW_IDS


def summarize(records,stages,selected,locked,final_episode,confirmed,initial_quality):
    seeds,arms = spec()['seeds'],spec()['arms']
    final = stages[final_episode]
    refdev = clusters(records,'development','rule',locked,0)
    seed_rows,gen,train_rows = [],[],[]
    for ai,arm in enumerate(arms):
        for si,seed in enumerate(seeds):
            row = {'seed':seed,'arm':arm,'episode':final_episode,**final['values'][arm][si],
                   'quality_vs_rule':final['quality'][arm][si]}
            seed_rows.append(row)
            for epoch in sorted({final_episode,selected.get((seed,arm),final_episode)}):
                t = mean(clusters(records,'train',seed,arm,epoch))
                d = mean(clusters(records,'development',seed,arm,epoch))
                item = {'seed':seed,'arm':arm,'episode':epoch,'fixed_training_environments':2,
                        'training_replay_P_s':t['P_s'],'development_P_s':d['P_s'],
                        'train_minus_development':t['P_s']-d['P_s'],
                        'scope':'two fixed training sessions; not a training-distribution estimate'}
                if confirmed:
                    c = mean(clusters(records,'confirmation',seed,arm,epoch))
                    item.update(confirmation_P_s=c['P_s'],train_minus_confirmation=t['P_s']-c['P_s'],
                                development_minus_confirmation=d['P_s']-c['P_s'])
                gen.append(item)
                train_rows.append({'seed':seed,'arm':arm,'episode':epoch,**t})
    flow_cost = {}
    for arm in arms:
        rows = sum((clusters(records,'development',s,arm,final_episode) for s in seeds),[])
        avg = mean(rows)
        flow_cost[arm] = {'mean':avg,'delta_vs_rule':{f:None if avg['flow'][f] is None else avg['flow'][f]-final['reference']['flow'][f]
                                                   for f in FLOW_IDS}}
    efficiency = {'definition':'first declared quality crossing, independently confirmed; zero-shot prior benefit separate',
                  'cutoff_episode':final_episode,'development_crossings':{},'confirmed':False,
                  'saving_claim_pass':False,'reason':'confirmation not accessed; no efficiency certificate',
                  'initial_development_quality':initial_quality}
    for seed in seeds:
        efficiency['development_crossings'][str(seed)] = {
            arm:{'first_episode':selected.get((seed,arm)),
                 'right_censored':(seed,arm) not in selected,'censor_at':final_episode} for arm in arms}
    result = {'development_seed_rows':seed_rows,'development_means':{
                  arm:float(np.mean([v['P_s'] for v in final['values'][arm]])) for arm in arms},
              'development_rule_means':{name:mean(clusters(records,'development','rule',name,0)) for name in spec()['rules']},
              'initial_guided_development':[{'seed':s,**mean(clusters(records,'development',s,'initial_guided',0))} for s in seeds],
              'development_contrasts':final['contrasts'],'development_flow_cost':flow_cost,
              'generalization':gen,'fixed_training_replay':train_rows,'learning_efficiency':efficiency,
              'confirmation':None,'business_increment_certified':False,'VQ_representation_certified':False,
              'source_scope':'development findings descriptive; confirmation claims evaluated only if actually run'}
    if not confirmed:
        return result
    reference = clusters(records,'confirmation','rule',locked,0)
    groups = {arm:[clusters(records,'confirmation',s,arm,32) for s in seeds] for arm in arms}
    initial = [clusters(records,'confirmation',s,'initial_guided',0) for s in seeds]
    anchor = clusters(records,'confirmation','rule','anchor_only',0)
    comparisons = {'guided-rule':contrast(groups['VQ_guided'],[reference]*3,True,.005),
                   'guided-anchor':contrast(groups['VQ_guided'],[anchor]*3,True,.005),
                   'guided-initial':contrast(groups['VQ_guided'],initial,True,.005),
                   'guided-plain':contrast(groups['VQ_guided'],groups['VQ_plain'],True),
                   'plain-history':contrast(groups['VQ_plain'],groups['history'],True)}
    e_quality,init_quality = {},{}
    for si,seed in enumerate(seeds):
        e_quality[str(seed)] = {}
        init_quality[str(seed)] = quality(initial[si],reference,True)
        for arm in arms:
            epoch = selected.get((seed,arm))
            e_quality[str(seed)][arm] = (None if epoch is None else
                quality(clusters(records,'confirmation',seed,arm,epoch),reference,True))
    efficiency.update(confirmed=True,selected_checkpoint_quality=e_quality,initial_confirmation_quality=init_quality)
    pass_by_seed = {}
    for si,seed in enumerate(seeds):
        points = {arm:selected.get((seed,arm)) for arm in arms}
        q = e_quality[str(seed)]
        zero_prior = initial_quality[str(seed)]['point_pass'] and init_quality[str(seed)]['confirmed_pass']
        valid = all(q[a] is not None and q[a]['confirmed_pass'] for a in arms)
        savings = valid and not zero_prior and all(points['VQ_guided'] <= .7*points[a] for a in ('history','VQ_plain'))
        pass_by_seed[str(seed)] = {'checkpoints':points,'all_selected_quality_confirmed':bool(valid),
                                  'zero_sample_prior_qualified':bool(zero_prior),'saving_at_least30_percent':bool(savings)}
    efficiency['seed_results'] = pass_by_seed
    efficiency['saving_claim_pass'] = all(v['saving_at_least30_percent'] for v in pass_by_seed.values())
    efficiency['reason'] = ('all predefined seedwise learning conditions passed' if efficiency['saving_claim_pass'] else
                            'selected quality, censoring, initial-prior separation or 30-percent condition failed; no checkpoint replacement')
    final_quality = {arm:[quality(rows,reference,True) for rows in groups[arm]] for arm in arms}
    result['confirmation'] = {'final_means':{arm:[mean(rows) for rows in groups[arm]] for arm in arms},
                              'reference':mean(reference),'quality':final_quality,'contrasts':comparisons}
    result['business_increment_certified'] = all(comparisons[n]['pointwise_pass'] for n in ('guided-rule','guided-anchor','guided-initial'))
    result['business_increment_family_certified'] = all(comparisons[n]['family_pass'] for n in ('guided-rule','guided-anchor','guided-initial'))
    result['VQ_representation_certified'] = comparisons['plain-history']['pointwise_pass']
    result['VQ_representation_family_certified'] = comparisons['plain-history']['family_pass']
    return result
