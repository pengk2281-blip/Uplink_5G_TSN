"""Public DTO-only contract projection; exact rational mean surrogate, not oracle."""
from fractions import Fraction as F
from ..stage8c4g.exact import calendar_after
from ..stage8c4k.sensitivity import empirical,best

def positive(x):return max(F(0),x)

def interval_improvement(base,gap,u0,ua,budget,denominator):
    """Inf over a common unknown reported-to-now gap; no true state lookup."""
    return min((positive(base+b+u0-budget)-positive(base+b+ua-budget))/denominator for b in (0,gap))

def cohort(obs,O,model):
    pp=tuple(p for p in obs.packets if p.route=='radio' and not p.feedback_pending)
    maxD=max(obs.tick,max((p.deadline for p in pp),default=obs.tick))
    ops=tuple(calendar_after(model,obs.tick,max(maxD,obs.tick+2*model.calendar_period_ticks)))
    depth=O.depth
    end=max(max(model.optimistic_delivery(p.end_tick) for p in ops[:depth]),
        min(maxD,ops[depth-1].start_tick+model.calendar_period_ticks))
    if any(p.deadline>end for p in pp):raise ValueError('projected cohort exceeds frozen O accounting window')
    rows=[]
    for v in obs.flows:
        q=sum(p.flow_id==v.contract.flow_id for p in pp)
        e=empirical(v.N,v.M,v.contract.epsilon)
        gap=obs.tick-v.watermark
        if gap<0:raise ValueError('future report watermark')
        rows.append(dict(flow=v.contract.flow_id,q=q,D=v.N+q,**e,Z=v.Z,Y=v.Y,
            epsilon=v.contract.epsilon,period=v.contract.period,time_exposure=v.watermark,
            U=v.U,eta=v.contract.eta,gap=gap,projection_end=end,
            time_margin=v.contract.eta-F(v.U,v.watermark) if v.Y is not None and v.watermark else None,
            time_sensitivity=F(1,end) if v.Y is not None else None))
    return rows

def evaluate(obs,O,model):
    rr=cohort(obs,O,model);P1=[];P2=[];pc=[];deficits=[]
    for j in range(len(O.action_ids)):
        gz1=gz2=gy1=gy2=F(0);dx=[];du=[];hh=[];kk=[]
        for i,r in enumerate(rr):
            D=r['D'];x0=O.X[-1][i];xa=O.X[j][i]
            if not 0<=xa<=r['q'] or not 0<=x0<=r['q']:raise ValueError('O service/cohort inconsistency')
            h0=r['M']+r['q']-x0-r['epsilon']*D
            ha=r['M']+r['q']-xa-r['epsilon']*D
            delta=positive(h0)-positive(ha)
            ratio=delta/D if D else F(0)
            dx.append(ratio);hh.append(ha)
            gz1+=r['Z']*delta;gz2+=r['Z']*ratio
            if r['Y'] is not None and O.time_masks[i]:
                y=r['Y']/r['period'];end=r['projection_end'];budget=r['eta']*end
                common=(r['U'],r['gap'],O.U[-1][i],O.U[j][i],budget)
                t1=interval_improvement(*common,r['period'])
                t2=interval_improvement(*common,end)
                gy1+=y*t1;gy2+=y*t2;du.append(t2)
                kk.append(r['U']+r['gap']+O.U[j][i]-budget)
            else:du.append(None);kk.append(None)
        P1.append(gz1+gy1);P2.append(gz2+gy2)
        pc.append(dict(avg=tuple(dx),time=tuple(du),Z_score=gz2,Y_score=gy2))
        deficits.append(dict(avg=tuple(hh),time=tuple(kk)))
    legal=[j for j,ok in enumerate(O.legal_mask) if ok]
    # One entire feasible row must satisfy all coordinates; never concatenate per-flow maxima.
    pure=[O.action_ids[j] for j in legal if all(x<=0 for x in deficits[j]['avg']) and
        all(x is None or x<=0 for x in deficits[j]['time'])]
    return dict(P1=tuple(P1),P2=tuple(P2),PCI=tuple(pc),cohort=rr,deficits=deficits,
        joint_pure_recoverable_actions=pure,joint_scope='public-cohort mean / fixed H-EDF continuation',
        final_session_recoverability=None,final_contract_exposure=None)

def action(obs,O,ctx,model,kind):return best(evaluate(obs,O,model)[kind],O,ctx)
