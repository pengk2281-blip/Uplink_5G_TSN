"""Offline fixed kNN predictability PROBE, never critic/policy optimization.

Leave-one-trace-family-out; no grid search, fitted/deployed network or hidden
labels in features. Finite-sample EV is not a theoretical variance ceiling.
"""
import numpy as np

def cross_validate(features,targets,groups,k=5):
    x=np.asarray(features,dtype=float);y=np.asarray(targets,dtype=float);groups=np.asarray(groups)
    pred=np.zeros_like(y);details=[]
    for family in sorted(set(groups)):
        train=groups!=family;test=~train
        mu=x[train].mean(0);sd=x[train].std(0);sd[sd<1e-8]=1
        tx=(x[train]-mu)/sd;q=(x[test]-mu)/sd
        dist=((q[:,None,:]-tx[None,:,:])**2).mean(2)
        nearest=np.argsort(dist,axis=1,kind='stable')[:,:min(k,train.sum())]
        pred[test]=y[train][nearest].mean(1)
        details.append(dict(family=str(family),train=int(train.sum()),test=int(test.sum()),mean_nearest_distance=float(np.sqrt(dist[np.arange(len(q)),nearest[:,0]]).mean())))
    variance=float(y.var());ev=None if variance<1e-14 else 1-float((y-pred).var())/variance
    return dict(EV=ev,MSE=float(((y-pred)**2).mean()),target_variance=variance,folds=details,predictions=pred.tolist())

def current_features(obs,O,context,maxflows=5,maxpackets=16):
    # Complete public scalar metadata, timers, contracts and known packet DTOs;
    # no trace family, absolute episode horizon or ungenerated packet included.
    x=[obs.tick%30720/30720,obs.cqf_phase_ticks/3840,context.budget_bits/350,obs.local_queue_count/16,len(context.candidates)/8]
    flow_index={v.contract.flow_id:j for j,v in enumerate(obs.flows)}
    for j in range(maxflows):
        if j>=len(obs.flows):x += [0.]*15;continue
        v=obs.flows[j];c=v.contract
        x += [1.,float(c.has_time),c.period/30720,c.deadline/30720,float(c.epsilon),float(c.eta or 0),
              float(v.Z),float((v.Y or 0)/c.period),v.N,v.M,v.U/c.period,v.pending_intervals,float(v.time_opportunity_safe),
              (obs.tick-v.first_missed_deadline)/30720 if v.first_missed_deadline is not None else -1,
              (obs.tick-v.last_timely_delivery)/30720 if v.last_timely_delivery is not None else -1]
    packets=sorted(obs.packets,key=lambda p:(p.deadline,p.generation,p.flow_id,p.packet_id))
    for j in range(maxpackets):
        if j>=len(packets):x += [0.]*11;continue
        p=packets[j]
        x += [1.,flow_index[p.flow_id]/maxflows,(obs.tick-p.generation)/30720,(p.deadline-obs.tick)/30720,(p.ready-obs.tick)/30720,
              p.attempts,float(p.acknowledged),float(p.feedback_pending),p.payload/20,
              (p.predicted_delivery-obs.tick)/30720 if p.predicted_delivery is not None else -1,float(p.route=='gateway')]
    for j in range(9):
        if j>=len(O.action_ids):x += [0.]*(4+4*maxflows);continue
        x += [1.,float(O.legal_mask[j]),*O.H[j]]
        for f in range(maxflows):
            x += [float(O.X[j][f]),float(O.U[j][f]/obs.flows[f].contract.period),float(O.delta_X[j][f]),float(O.delta_U[j][f]/obs.flows[f].contract.period)] if f<len(obs.flows) else [0.]*4
    return x

def descriptive_scaling_fit(rows):
    r=[v for v in rows if v['status']=='ok']
    x=np.asarray([[1.,np.log2(v['flows']),v['depth'],v['max_attempts']-1] for v in r])
    y=np.log(np.asarray([v['time_ns']['median'] for v in r]))
    beta=np.linalg.lstsq(x,y,rcond=None)[0];p=x@beta
    return dict(equation='log(time_ns)=b0+b1*log2(flows)+b2*depth+b3*(attempts-1)',coefficients=beta.tolist(),
                R_squared=float(1-((y-p)**2).sum()/((y-y.mean())**2).sum()),scope='descriptive 24-cell timing fit, not asymptotic proof or real-time guarantee')
