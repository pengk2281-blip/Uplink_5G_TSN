"""Supervised diagnostics only. No simulator, policy, optimizer multiplier or PPO.

Inputs are constructed from public DTOs. Frozen teacher O coordinates never
enter features. EDF tie rank is a public semantic priority, not a flow-ID code.
"""
from dataclasses import replace
from fractions import Fraction as F
from time import perf_counter_ns
import hashlib
import json
import numpy as np
import torch
from torch import nn
from r20_6g_tsn.model.config import load_model_config
from r20_6g_tsn.structured_rl.contracts import load_settings

MODEL=load_model_config(require_verified_gates=False)
torch.set_num_threads(1)

def public_state(obs,ctx,depth=4,window_override=None,model=MODEL):
    """Cheap H and causal summaries; no exact rollout, DP, target or trace."""
    m=model
    if obs.tick!=ctx.tick:raise ValueError('stale state')
    if len(ctx.candidates)>8 or len(obs.packets)>16:raise ValueError('frozen input budget exceeded')
    if any(p.generation>ctx.tick for p in obs.packets):raise ValueError('future packet')
    if any(f.tick>ctx.tick for f in ctx.feedback_history):raise ValueError('future feedback')
    pp=tuple(p for p in obs.packets if not p.feedback_pending and p.route=='radio')
    maxD=max(ctx.tick,max((p.deadline for p in pp),default=ctx.tick))
    ops=tuple(q for q in m.opportunities(max(maxD,ctx.tick+2*m.calendar_period_ticks)) if q.start_tick>=ctx.tick)
    if window_override is not None:ops=tuple(window_override)
    if not ops or ops[0].start_tick!=ctx.tick:raise ValueError('not a public opportunity')
    if len(ops)>128:raise ValueError('calendar bound')
    dep=min(depth,len(ops));short=ops[:dep]
    end=max(max(m.optimistic_delivery(q.end_tick) for q in short),min(maxD,short[-1].start_tick+m.calendar_period_ticks))
    def h(p,start):
        if p.acknowledged or p.attempts>=m.max_attempts:return 0
        best=0
        for k in range(start,len(ops)):
            q=ops[k]
            if q.start_tick<p.ready or m.pdu_bits(p.payload)>q.budget_bits or m.optimistic_delivery(q.end_tick)>p.deadline:continue
            nready=q.end_tick+m.decode_ticks+m.feedback_ticks+m.preparation_ticks
            retry=p.attempts+1<m.max_attempts and any(r.start_tick>=nready and m.pdu_bits(p.payload)<=r.budget_bits and m.optimistic_delivery(r.end_tick)<=p.deadline for r in ops[k+1:])
            best=max(best,2 if retry else 1)
        return best
    hs={p.packet_id:(h(p,0),h(p,1)) for p in pp}
    ids={p.packet_id:p for p in pp}
    actions=tuple(p.packet_id for p in ctx.candidates)+('idle',)
    tiers={a:(0 if hs[a][0]>0 and hs[a][1]==0 else 1 if hs[a][0]==2 and hs[a][1]<2 else 2) for a in actions if a!='idle'}
    level=min(tiers.values(),default=2)
    mask=tuple((level==2 if a=='idle' else tiers[a]==level or level==2) for a in actions)
    rank={p.packet_id:k/max(1,len(pp)-1) for k,p in enumerate(sorted(pp,key=lambda p:(p.deadline,p.packet_id)))}
    ms=m.ticks_per_ms
    flowfeatures=[];counts=[];timemask=[]
    for v in obs.flows:
        pc=[p for p in pp if p.flow_id==v.contract.flow_id];hc=[hs[p.packet_id] for p in pc]
        safe=v.contract.has_time and v.time_opportunity_safe and not any(p.flow_id==v.contract.flow_id and p.feedback_pending for p in obs.packets)
        ds=[(p.deadline-ctx.tick)/ms for p in pc];rs=[(p.ready-ctx.tick)/ms for p in pc]
        fs=[len(pc),sum(p.acknowledged for p in pc),sum(not p.acknowledged for p in pc),
            min(ds,default=0),max(ds,default=0),min(rs,default=0),max(rs,default=0),
            sum(p.attempts for p in pc),sum(x for x,y in hc),sum(y for x,y in hc),
            sum(x>0 and y==0 for x,y in hc),sum(x==2 and y<2 for x,y in hc),
            sum(p.packet_id in obs.candidate_ids for p in pc),
            sum(p.flow_id==v.contract.flow_id and p.feedback_pending for p in obs.packets),
            float(v.contract.has_time),v.contract.period/ms,(v.contract.survival_ticks or 0)/ms,
            float(v.first_missed_deadline is not None),
            (ctx.tick-v.first_missed_deadline)/ms if v.first_missed_deadline is not None else 0,
            float(v.last_timely_delivery is not None),
            (ctx.tick-v.last_timely_delivery)/ms if v.last_timely_delivery is not None else 0,
            (ctx.tick-v.watermark)/ms,v.pending_intervals,float(safe),
            min((rank[p.packet_id] for p in pc),default=0),max((rank[p.packet_id] for p in pc),default=0)]
        flowfeatures.append(fs);counts.append(len(pc));timemask.append(safe)
    af=[]
    for a in actions:
        p=ids.get(a)
        if p is None:af.append([1.]+[0.]*16);continue
        v=next(v for v in obs.flows if v.contract.flow_id==p.flow_id)
        af.append([0.,(p.deadline-ctx.tick)/ms,(p.ready-ctx.tick)/ms,(p.deadline-m.optimistic_delivery(ctx.end_tick))/ms,
            (ctx.tick-p.generation)/ms,p.attempts,m.max_attempts-p.attempts,m.pdu_bits(p.payload)/max(1,ctx.budget_bits),
            *hs[a],rank[a],float(v.contract.has_time),v.contract.period/ms,tiers[a],float(p.acknowledged),
            float(p.predicted_delivery is not None),(p.predicted_delivery-ctx.tick)/ms if p.predicted_delivery is not None else 0.])
    glob=[len(obs.flows),len(pp),len(ctx.candidates),dep,(end-ctx.tick)/ms,
        (ctx.tick%m.calendar_period_ticks)/ms,obs.cqf_phase_ticks/ms,
        ((ctx.tick-obs.cqf_phase_ticks)%m.cqf_cycle_ticks)/m.cqf_cycle_ticks,
        float(m.tb_failure_probability),ctx.budget_bits/256.,len(ops)]
    return dict(flows=flowfeatures,actions=af,global_features=glob,action_ids=actions,
        flow_ids=tuple(v.contract.flow_id for v in obs.flows),
        action_flow=[next((j for j,v in enumerate(obs.flows) if p is not None and v.contract.flow_id==p.flow_id),-1) for p in (ids.get(a) for a in actions)],
        mask=mask,H=tuple(hs.get(a,(0,0)) for a in actions),counts=counts,time_masks=tuple(timemask),
        periods=[v.contract.period for v in obs.flows],end=end,depth=dep,
        Z=[float(v.Z) for v in obs.flows],Y_T=[float((v.Y or 0)/v.contract.period) for v in obs.flows])

def fingerprint(s):
    # Canonical physical geometry INCLUDING public priority ranks, excluding debt.
    d=[sorted(s['flows']),sorted(zip(s['actions'],s['mask'])),s['global_features']]
    return hashlib.sha256(json.dumps(d,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def samples(rows,target,with_labels=True):
    raw=[];y=[];groups=[];meta=[];pairs=[]
    for r in rows:
        s=r['features'];ff=np.asarray(s['flows'],dtype=np.float32);fd=ff.shape[1]
        if target!='O1':ff=np.column_stack([ff,s['Z'],s['Y_T']]).astype(np.float32)
        pad=np.zeros((8,ff.shape[1]),np.float32);pad[:len(ff)]=ff
        fm=np.zeros(8,np.float32);fm[:len(ff)]=1
        scores=r['G'] if with_labels else [0.]*len(s['actions']);indices={}
        for a,af in enumerate(s['actions']):
            targets=range(len(ff)) if target=='O1' else [None]
            for j in targets:
                own=ff[s['action_flow'][a]] if s['action_flow'][a]>=0 else np.zeros(ff.shape[1],np.float32)
                tf=ff[j] if j is not None else np.zeros(ff.shape[1],np.float32)
                z=np.array(af+s['global_features']+[float(j is not None and s['action_flow'][a]==j)],np.float32)
                local=np.concatenate([z,own,tf]);flat=np.concatenate([local,ff.mean(0),ff.sum(0),ff.max(0)])
                raw.append((pad,fm,local,flat));groups.append(r['group']);meta.append((r['id'],a,j))
                y.append((r['target'][a][j] if target=='O1' else [scores[a]]) if with_labels else ([0.,0.] if target=='O1' else [0.]))
                if target!='O1':indices[a]=len(y)-1
        if target=='O3' and with_labels:
            legal=[a for a,k in enumerate(s['mask']) if k]
            for ii,a in enumerate(legal):
                for b in legal[ii+1:]:
                    delta=scores[a]-scores[b]
                    if abs(delta)>1e-8:pairs.append((indices[a],indices[b],float(delta>0),delta))
    if not raw:raise ValueError('empty fitting dataset')
    return dict(pad=np.stack([v[0] for v in raw]),mask=np.stack([v[1] for v in raw]),
        local=np.stack([v[2] for v in raw]),flat=np.stack([v[3] for v in raw]),
        y=np.asarray(y,np.float32),groups=groups,meta=meta,pairs=pairs)

class SharedModel(nn.Module):
    def __init__(self,data,target,kind):
        super().__init__();out=2 if target=='O1' else 1;self.kind=kind
        if kind=='B1':self.net=nn.Sequential(nn.Linear(data['flat'].shape[1],64),nn.Tanh(),nn.Linear(64,32),nn.Tanh(),nn.Linear(32,out))
        else:
            self.enc=nn.Sequential(nn.Linear(data['pad'].shape[-1],16),nn.Tanh())
            self.net=nn.Sequential(nn.Linear(data['local'].shape[1]+32,32),nn.Tanh(),nn.Linear(32,out))
    def forward(self,d):
        if self.kind=='B1':return self.net(d['flat'])
        x=self.enc(d['pad'])*d['mask'][...,None];summed=x.sum(1);mean=summed/d['mask'].sum(1,keepdim=True).clamp(min=1)
        return self.net(torch.cat([d['local'],mean,summed],dim=1))

class Fitted:
    def __init__(self,data,target,kind):
        self.target=target;self.kind=kind;self.stats={};self.max_flows=max(int(sum(v)) for v in data['mask'])
        self.scale={}
        for k in ('flat','local','pad'):
            a=data[k];axis=(0,1) if k=='pad' else 0
            # Padded values excluded from encoder normalization statistics.
            base=a[data['mask'].astype(bool)] if k=='pad' else a
            mu=base.mean(0);sd=base.std(0);sd[sd<1e-5]=1
            self.scale[k]=(mu,sd)
        d=self.tensor(data);Y=torch.from_numpy(data['y']);torch.manual_seed(42)
        if kind=='B0':
            x=d['flat'].numpy().astype(np.float64)
            if target=='O3':
                pr=data['pairs'];x=np.array([x[a]-x[b] for a,b,_,v in pr]);yy=np.array([[v] for a,b,_,v in pr]);bias=False
            else:yy=data['y'].astype(np.float64);bias=True
            if bias:x=np.column_stack([x,np.ones(len(x))])
            if len(x)==0:raise ValueError('no ranking comparisons')
            reg=np.eye(x.shape[1]);self.coef=np.linalg.solve(x.T@x+reg,x.T@yy);self.bias=bias
            self.params=self.coef.size;self.net=None
        else:
            self.net=SharedModel(data,target,kind);opt=torch.optim.Adam(self.net.parameters(),lr=.002)
            pair=data['pairs'];ai=torch.tensor([a for a,b,y,v in pair]);bi=torch.tensor([b for a,b,y,v in pair]);py=torch.tensor([y for a,b,y,v in pair],dtype=torch.float32)
            losses=[]
            for step in range(240):
                opt.zero_grad();p=self.net(d)
                loss=nn.functional.binary_cross_entropy_with_logits((p[ai]-p[bi]).flatten(),py) if target=='O3' else nn.functional.mse_loss(p,Y)
                if not torch.isfinite(loss):raise ValueError('nonfinite supervised loss')
                loss.backward();opt.step()
                if step in (0,79,159,239):losses.append(float(loss.detach()))
            self.stats['losses']=losses;self.params=sum(p.numel() for p in self.net.parameters());self.net.eval()
        self.stats.update(parameters=self.params,supervised_updates=0 if kind=='B0' else 240,policy_updates=0)
    def tensor(self,data):
        out={'mask':torch.from_numpy(data['mask'])}
        for k in ('flat','local','pad'):
            mu,sd=self.scale[k];out[k]=torch.from_numpy(((data[k]-mu)/sd).astype(np.float32))
        return out
    def predict(self,data):
        d=self.tensor(data)
        if self.kind=='B0':
            x=d['flat'].numpy().astype(np.float64)
            if self.bias:x=np.column_stack([x,np.ones(len(x))])
            return x@self.coef
        with torch.no_grad():return self.net(d).numpy().astype(np.float64)
    def save_diagnostic(self,path):
        value=dict(target=self.target,kind=self.kind,scale=self.scale,params=self.params,stats=self.stats,
            max_flows=self.max_flows,
            coef=getattr(self,'coef',None),bias=getattr(self,'bias',None),
            weights=self.net.state_dict() if self.net else None,diagnostic_only=True,not_policy_checkpoint=True)
        torch.save(value,path)

    @classmethod
    def load_diagnostic(cls,path,shape_data):
        value=torch.load(path,weights_only=False,map_location='cpu')
        obj=object.__new__(cls);obj.target=value['target'];obj.kind=value['kind'];obj.scale=value['scale']
        obj.params=value['params'];obj.stats=value['stats'];obj.max_flows=value['max_flows'];obj.bias=value['bias'];obj.coef=value['coef']
        obj.net=SharedModel(shape_data,obj.target,obj.kind) if value['weights'] is not None else None
        if obj.net:obj.net.load_state_dict(value['weights']);obj.net.eval()
        return obj

def reconstruct(rows,data,pred,target):
    output={r['id']:np.zeros((len(r['features']['actions']),len(r['features']['flows']),2)) if target=='O1' else np.zeros(len(r['features']['actions'])) for r in rows}
    for (rid,a,j),v in zip(data['meta'],pred):
        if target=='O1':output[rid][a,j]=v
        else:output[rid][a]=v[0]
    for r in rows:
        if target!='O1':continue
        p=output[r['id']];s=r['features']
        # Physical output bounds, never true target clipping.
        p[:,:,0]=np.maximum(0,np.minimum(p[:,:,0],np.array(s['counts'])[None,:]))
        upper=np.array([(s['end']-r['tick'])/t for t in s['periods']])
        p[:,:,1]=np.maximum(0,np.minimum(p[:,:,1],upper[None,:]))
        p[:,np.logical_not(s['time_masks']),1]=0
    return output

def guidance(r,p,target):
    s=r['features']
    if target!='O1':return np.asarray(p,float)
    return p[:,:,0]@np.array(s['Z'])-p[:,:,1]@np.array(s['Y_T'])
