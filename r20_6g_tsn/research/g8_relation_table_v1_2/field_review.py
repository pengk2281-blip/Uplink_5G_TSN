"""Independent public field reconstruction, including inactive flow multiplicity."""
import numpy as np

def fields(model,obs,ctx,view,data):
    packets=sorted(obs.packets,key=lambda p:(p.deadline,p.packet_id))
    assert int(data['packet_present'].sum())==len(packets)
    assert int(data['flow_present'].sum())==len(obs.flows)
    flow_lookup={}
    windows=[o for o in model.opportunities(ctx.tick+2*model.calendar_period_ticks) if o.start_tick>=ctx.tick][:4]
    assert len(windows)==4
    for rank,p in enumerate(packets):
        eligible=[int(not p.acknowledged and not p.feedback_pending and p.attempts<model.max_attempts and p.ready<=o.start_tick and model.pdu_bits(p.payload)<=o.budget_bits and model.optimistic_delivery(o.end_tick)<=p.deadline) for o in windows]
        expected=np.array([(ctx.tick-p.generation)/model.ticks_per_ms,(p.deadline-ctx.tick)/model.ticks_per_ms,(p.ready-ctx.tick)/model.ticks_per_ms,model.pdu_bits(p.payload)/ctx.budget_bits,p.attempts/model.max_attempts,int(p.acknowledged),int(p.feedback_pending),(p.predicted_delivery-ctx.tick)/model.ticks_per_ms if p.predicted_delivery is not None else 0,int(p.predicted_delivery is not None),int(p.packet_id in obs.candidate_ids),rank/16,1,*eligible],dtype=np.float64)
        assert p.route=='radio' and np.array_equal(data['packet_base'][rank],expected)
        index=int(data['packet_flow'][rank]);assert data['flow_present'][index]
        if p.flow_id in flow_lookup:assert flow_lookup[p.flow_id]==index
        else:assert index not in flow_lookup.values();flow_lookup[p.flow_id]=index
    unused=set(map(int,np.flatnonzero(data['flow_present'])))
    active_indices=set(flow_lookup.values())
    for v,safe in zip(obs.flows,view.time_masks):
        c=v.contract;T=c.period
        expected=np.array([int(c.has_time),T/model.ticks_per_ms,c.deadline/model.ticks_per_ms,c.payload/20,float(c.epsilon),c.survival/T if c.survival is not None else 0,float(c.eta) if c.eta is not None else 0,float(v.Z),float(v.Y/T) if v.Y is not None else 0,int(safe),(ctx.tick-v.watermark)/T,(ctx.tick-v.first_missed_deadline)/T if v.first_missed_deadline is not None else 0,int(v.first_missed_deadline is not None),(ctx.tick-v.last_timely_delivery)/T if v.last_timely_delivery is not None else 0,int(v.last_timely_delivery is not None),v.N,v.M,v.U/T,v.pending_intervals,float(v.ewma)],dtype=np.float64)
        fid=c.flow_id
        if fid in flow_lookup:index=flow_lookup[fid]
        else:
            matches=[i for i in unused-active_indices if np.array_equal(data['flow_base'][i],expected)]
            assert matches,('inactive public flow lost',fid)
            index=min(matches);flow_lookup[fid]=index
        assert index in unused and np.array_equal(data['flow_base'][index],expected)
        unused.remove(index)
    assert not unused and len(flow_lookup)==len(obs.flows)
    for j,p in enumerate(ctx.candidates):
        assert data['candidate_packet'][j]==next(k for k,q in enumerate(packets) if q.packet_id==p.packet_id)
        assert data['candidate_flow'][j]==flow_lookup[p.flow_id]
