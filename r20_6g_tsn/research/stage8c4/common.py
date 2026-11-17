from dataclasses import asdict,is_dataclass
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2];REPO=ROOT.parent;OUT=ROOT/'artifacts/stage8c4'
PRE=ROOT/'artifacts/stage8c3c'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def encode(obj):
    if is_dataclass(obj):return encode(asdict(obj))
    if isinstance(obj,Fraction):return str(obj)
    if isinstance(obj,dict):return {str(k):encode(v) for k,v in obj.items()}
    if isinstance(obj,(tuple,list)):return [encode(v) for v in obj]
    if hasattr(obj,'detach'):return encode(obj.detach().tolist())
    if isinstance(obj,float) and not math.isfinite(obj):return None
    return obj
def write(name,data):
    p=OUT/name;p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(encode(data),ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def canonical(data):return json.dumps(encode(data),ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode('utf-8')

def public_scenario(scenario):
    from r20_6g_tsn.structured_rl.contracts import make_contract
    from r20_6g_tsn.model.traffic import PacketSpec
    return [make_contract(c['flow_id'],c['contract']) for c in scenario['contracts']],tuple(PacketSpec(**p) for p in scenario['packets'])

def simulate(scenario,actor,critic,*,greedy=True,forced=None):
    from rl_training.stage8c4_runtime import CollectionProxy
    from r20_6g_tsn.model.config import load_model_config
    from r20_6g_tsn.structured_rl.adapter import ReportedSimulator
    from time import perf_counter_ns
    contracts,packets=public_scenario(scenario)
    class Proxy(CollectionProxy):
        def action(self,out,O,greedy=False):
            selected=super().action(out,O,greedy=greedy);row=self.records[-1]
            tick=row['context'].tick
            if forced and tick in forced:
                selected=forced[tick]
                if not O.legal_mask[O.action_ids.index(selected)]:raise ValueError('illegal diagnostic intervention')
                row.update(action=selected,action_index=O.action_ids.index(selected))
            return selected
    proxy=Proxy(actor,critic)
    # Private outcomes belong ONLY to the executor, never the proxy inputs.
    sim=ReportedSimulator(load_model_config(require_verified_gates=False),contracts,proxy,
                          scenario['private_TB_outcomes'],greedy=greedy)
    sim.add_trace(packets);start=perf_counter_ns();sim.run();elapsed=perf_counter_ns()-start
    return sim,proxy.records,elapsed

def metrics(sim):
    counts=[]
    for fid,c in sorted(sim.observer.contracts.items()):
        f=sim.observer._flows[fid];ratio=f['M']/f['N'] if f['N'] else None
        u=f['U']/sim.tail_accounting_tick if c.has_time else None
        counts.append(dict(flow=fid,traffic_class=c.traffic_class,N=f['N'],M=f['M'],miss_rate=ratio,
            average_excess=max(0,ratio-float(c.epsilon)) if ratio is not None else None,
            U_ticks=f['U'],time_ratio=u,time_excess=max(0,u-float(c.eta_time)) if c.has_time else None,
            Z=f['Z'],Y=f['Y'],satisfied=(ratio is not None and ratio<=float(c.epsilon) and
                (not c.has_time or u<=float(c.eta_time)))))
    n=len(sim.packets);good=sum(p.on_time for p in sim.packets.values())
    avg=[c['average_excess'] for c in counts if c['N']];time=[c['time_excess'] for c in counts if c['traffic_class']=='A']
    rates=[1-c['miss_rate'] for c in counts if c['N']]
    delays=[p.delivery_tick-p.generation_tick for p in sim.packets.values() if p.delivered]
    return dict(generated=n,on_time=good,on_time_ratio=good/n,misses=n-good,
        worst_flow_miss=max(c['miss_rate'] for c in counts if c['N']),average_excess=sum(avg)/len(avg),
        time_excess=sum(time)/len(time) if time else None,satisfied_ratio=sum(c['satisfied'] for c in counts)/len(counts),
        Jain=sum(rates)**2/(len(rates)*sum(x*x for x in rates)) if any(rates) else 0,
        undelivered=sum(not p.delivered for p in sim.packets.values()),
        late=sum(p.delivered and not p.on_time for p in sim.packets.values()),
        attempts=sum(p.attempt_count for p in sim.packets.values()),retries=sum(max(0,p.attempt_count-1) for p in sim.packets.values()),
        mean_delay_ticks=sum(delays)/len(delays) if delays else None,max_delay_ticks=max(delays) if delays else None,
        flows=counts,accounting_tick=sim.tail_accounting_tick,final_release_tick=sim.now)

def behavior(records):
    from rl_training.stage8c4_runtime import finite_stats,torch
    multiple=[r for r in records if sum(r['O'].legal_mask)>1]
    active_idle=[r for r in records if r['action']=='idle' and any(a!='idle' and ok for a,ok in zip(r['O'].action_ids,r['O'].legal_mask))]
    legal=all(r['O'].legal_mask[r['action_index']] for r in records)
    u=[float(v) for r in multiple for v,ok in zip(r['out']['utility'],r['O'].legal_mask) if ok]
    g=[float(v) for r in multiple for v,ok in zip(r['out']['guidance'],r['O'].legal_mask) if ok]
    ranges=lambda key:[float(r['out'][key][r['out']['action_mask']].max()-r['out'][key][r['out']['action_mask']].min()) for r in multiple]
    return dict(decisions=len(records),multiple=len(multiple),active_idle=len(active_idle),H_legal=legal,
                utility=finite_stats(u),guidance=finite_stats(g),utility_range=finite_stats(ranges('utility')),
                guidance_range=finite_stats(ranges('guidance')),
                entropy=finite_stats([torch.distributions.Categorical(logits=r['out']['logits']).entropy() for r in records]),
                Y_visible_nonzero=sum(any(v.Y is not None and v.Y>0 for v in r['obs'].flows) for r in records),
                Y_time_channel_safe=sum(any(r['O'].time_masks) for r in records))
