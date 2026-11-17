"""All fields used by the bounded public opportunity model; no label capability."""
from math import isfinite
import numpy as np
from ..stage8c4n.structure import features
from ..stage8c4g.exact import calendar_after

PACKET_DIM=16
FLOW_DIM=20

def encode(model,obs,ctx,view):
    if obs.tick!=ctx.tick or any(p.generation>ctx.tick for p in obs.packets):raise ValueError('stale/future public state')
    if len(obs.packets)>16 or len(obs.flows)>8 or len(view.actions)>9:raise ValueError('public table budget exceeded; no truncation')
    if len(set(p.packet_id for p in obs.packets))!=len(obs.packets):raise ValueError('duplicate packet')
    packets=sorted(obs.packets,key=lambda p:(p.deadline,p.packet_id));packet_index={p.packet_id:i for i,p in enumerate(packets)}
    flow_first={v.contract.flow_id:min((i for i,p in enumerate(packets) if p.flow_id==v.contract.flow_id),default=16) for v in obs.flows}
    def flow_key(v):
        c=v.contract
        return (flow_first[c.flow_id],c.traffic_class,c.period,c.deadline,c.payload,c.epsilon,c.survival or 0,c.eta or 0,
                v.Z,v.Y or 0,v.watermark,v.first_missed_deadline or -1,v.last_timely_delivery or -1,v.N,v.M,v.U,v.ewma,v.pending_intervals)
    flows=sorted(obs.flows,key=flow_key);flow_index={v.contract.flow_id:i for i,v in enumerate(flows)}
    slots=list(calendar_after(model,ctx.tick,ctx.tick+2*model.calendar_period_ticks))[:4]
    if len(slots)!=4:raise ValueError('four public opportunities required')
    packet_base=np.zeros((16,16),dtype=np.float64);packet_present=np.zeros(16,dtype=bool);packet_flow=np.full(16,-1,dtype=np.int64)
    for rank,p in enumerate(packets):
        if p.route!='radio':raise ValueError('unsupported contention route')
        if p.flow_id not in flow_index:raise ValueError('unknown public flow')
        eligible=[int(not p.feedback_pending and not p.acknowledged and p.attempts<model.max_attempts and
                      p.ready<=s.start_tick and model.pdu_bits(p.payload)<=s.budget_bits and
                      model.optimistic_delivery(s.end_tick)<=p.deadline) for s in slots]
        packet_base[rank]=[(obs.tick-p.generation)/model.ticks_per_ms,(p.deadline-obs.tick)/model.ticks_per_ms,
            (p.ready-obs.tick)/model.ticks_per_ms,model.pdu_bits(p.payload)/ctx.budget_bits,p.attempts/model.max_attempts,
            int(p.acknowledged),int(p.feedback_pending),(p.predicted_delivery-obs.tick)/model.ticks_per_ms if p.predicted_delivery is not None else 0,
            int(p.predicted_delivery is not None),int(p.packet_id in obs.candidate_ids),rank/16,1,*eligible]
        packet_present[rank]=True;packet_flow[rank]=flow_index[p.flow_id]
    flow_base=np.zeros((8,20),dtype=np.float64);flow_present=np.zeros(8,dtype=bool)
    masks={v.contract.flow_id:m for v,m in zip(obs.flows,view.time_masks)}
    for index,v in enumerate(flows):
        c=v.contract;T=c.period
        flow_base[index]=[int(c.has_time),T/model.ticks_per_ms,c.deadline/model.ticks_per_ms,c.payload/20,float(c.epsilon),
            c.survival/T if c.survival is not None else 0,float(c.eta) if c.eta is not None else 0,float(v.Z),float(v.Y/T) if v.Y is not None else 0,
            int(masks[c.flow_id]),(obs.tick-v.watermark)/T,(obs.tick-v.first_missed_deadline)/T if v.first_missed_deadline is not None else 0,
            int(v.first_missed_deadline is not None),(obs.tick-v.last_timely_delivery)/T if v.last_timely_delivery is not None else 0,
            int(v.last_timely_delivery is not None),v.N,v.M,v.U/T,v.pending_intervals,float(v.ewma)]
        flow_present[index]=True
    candidate_packet=np.full(9,-1,dtype=np.int64);candidate_flow=np.full(9,-1,dtype=np.int64)
    for index,a in enumerate(view.actions[:-1]):
        if a not in packet_index:raise ValueError('candidate missing from complete public table')
        candidate_packet[index]=packet_index[a];candidate_flow[index]=packet_flow[packet_index[a]]
    ff,mask=features(model,obs,ctx,view,'B4');x=np.zeros((9,27));x[:len(ff)]=ff
    present=np.array([j<len(ff) for j in range(9)],dtype=bool);legal=np.zeros(9,dtype=bool);legal[:len(mask)]=mask
    assert np.isfinite(x).all() and np.isfinite(packet_base).all() and np.isfinite(flow_base).all()
    return dict(x=x,present=present,mask=legal,packet_base=packet_base,packet_present=packet_present,packet_flow=packet_flow,
        flow_base=flow_base,flow_present=flow_present,candidate_packet=candidate_packet,candidate_flow=candidate_flow)

def action_signature(data,index):
    # Complete shared table plus explicit action identity, independent of labels.
    return (data['x'][index].tobytes()+data['x'][data['present']].mean(0).tobytes()+data['packet_base'].tobytes()+
            data['packet_present'].tobytes()+data['packet_flow'].tobytes()+data['flow_base'].tobytes()+data['flow_present'].tobytes()+
            data['candidate_packet'][index:index+1].tobytes()+data['candidate_flow'][index:index+1].tobytes())
