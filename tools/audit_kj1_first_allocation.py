"""Read frozen deployment traces. Reproduce public views by executing only archived grants."""
from collections import Counter, defaultdict
import gzip
import json

import numpy as np
import torch

from tools import eval_kj1_paired_grant as study


base, policy, old = study.base, study.policy, study.old
SRC = study.OUT
OUT = SRC.with_name("industrial_paired_grant_first_allocation_20261116")
ARMS = ("vqPair", "noPair", "vq16")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def kind(action):
    return old.mode(action)


def first_difference(left, right):
    for a, b in zip(left["decisions"], right["decisions"], strict=False):
        assert a[:2] == b[:2]
        if a[2] != b[2]:
            assert a[3:5] == b[3:5]
            return tuple(a[:2]), a[2], b[2]
    assert left["decisions"] == right["decisions"]
    return None


def layout(block):
    plan = defaultdict(list)
    for ue, slot, rb, width, flag, pid, retry in block["grants"]:
        plan[slot // 2].append((ue, slot, width, retry))
    return {b: sorted(actions) for b, actions in plan.items()}


class Observations(policy.dyn.Public):
    def observe(self, tick, records):
        self.received = [(t, k, data) for t, (k, data) in records]
        super().observe(tick, records)


class ArchivedEpisode(policy.dyn.Episode):
    state_type = Observations


def predict(name, rep, raw, queues, mask):
    model = study.prefix.MODELS[rep, name]
    with torch.inference_mode():
        logits = model(*(torch.from_numpy(v[None]) for v in (raw, queues, mask)))[0]
    return int(logits[0].argmax())


def request(req):
    return [req.first_us, req.low_us, req.high_us]


def numbers(items):
    return {u: request(r) for u, r in items.items()}


class ArchivePolicy:
    def __init__(self, block, rep, arm, positions):
        self.actions = iter(block["decisions"])
        self.grants = old.original_grants(block)
        self.rep, self.arm, self.positions = rep, arm, positions
        self.views, self.candidates = {}, {}

    def choose(self, state):
        b, m = state.tick // old.CYCLE, len(state.issued)
        row = next(self.actions)
        grant = self.grants.get((b, m))
        assert row[:3] == [b, m, policy.action_id(grant)]
        if m == 0 or (b, m) in self.positions:
            history = policy.BatchHistory(state)
            menu, n = history.menu(state)
            assert row[2] in menu and row[3:5] == [n, len(menu)]
            if m == 0:
                self.candidates[b] = {g.ue for g in menu.values() if g and g.retry}
            if (b, m) in self.positions:
                raw, q, mask = policy.encode(state, history, menu)
                use_vq = self.arm.startswith("vq")
                assert predict(self.arm, self.rep, raw, q if use_vq else q*0, mask) == row[2]
                self.views[b, m] = dict(history=state.history_digest.hex(), cutoff_us=state.tick//old.US-state.clock.freeze_us,
                    received=state.received, issued=sorted(state.issued), pending=numbers(state.pending),
                    retry=numbers(state.retry_requests), event_inflight=[
                        [u, g.slot, int(g.retry), request(r)] for u, (g,r) in sorted(state.committed.items())],
                    state_inflight=state.periodic_inflight_at_start, obligations=history.debt,
                    menu=sorted(menu), free_prb=[51-x for x in state.prbs_used],
                    masked_pick=predict(self.arm,self.rep,raw,q*0,mask) if use_vq else row[2])
        return grant


def replay(source, block, rep, arm, positions):
    ctrl = ArchivePolicy(block,rep,arm,positions)
    data, clock, radio = source
    ep = ArchivedEpisode(base.PROFILE,data,ctrl,clock,radio)
    while not ep.complete:
        ep.step()
    journal = ep.result()
    assert next(ctrl.actions,None) is None and set(positions) == set(ctrl.views)
    rows = [[m.ue,m.seq,m.born,m.due,t,int(ok),ep.runtime.egress.always_open.get(m)]
            for m,(t,ok) in sorted(journal.items())]
    assert rows == block["messages"] and dict(ep.runtime.resource) == block["cost"]
    assert list(map(list,ep.runtime.attempts)) == block["attempts"]
    base.verify_contract(rows)
    old.audit.recompute_egress(rows, block["decoded"])
    return ctrl


class Ledger:
    def __init__(self, block, candidates):
        self.rows = {tuple(r[:2]):r for r in block["messages"]}
        self.attempts = defaultdict(list)
        self.slot_attempt = {}
        self.counts = defaultdict(Counter)
        self.stats = Counter()
        self.early_failures = {}
        self.plans = layout(block)
        for batch in self.plans.values():
            for ue,slot,_,_ in batch:
                self.counts[slot]["state" if ue<12 else "event_reserved"] += 1
        for t in block["attempts"]:
            slot,ue,_,_,_,n,seq,ok = t
            self.slot_attempt[slot,ue] = t
            if n:
                self.attempts[ue,seq].append(t)
                self.counts[slot]["event_actual"] += 1
                if ok and self.rows[ue,seq][5]:
                    self.counts[slot]["timely"] += 1
        for identity, attempts in self.attempts.items():
            self.stats["attempts"] += len(attempts)
            first = attempts[0]
            assert len(attempts)<=2 and first[5]==1 and (len(attempts)==1 or attempts[1][5]==2)
            if first[7] or first[0]%2 or first[2]:
                continue
            self.stats["early_failed_fresh"] += 1
            next_batch = first[0]//2+1
            legal = first[1] in candidates.get(next_batch,set())
            self.stats["next_legal"] += int(legal)
            used = len(attempts)>1 and attempts[1][0]//2 == next_batch
            self.early_failures[(*identity,first[0])] = (legal, used)
            if used:
                assert legal
                self.stats["next_used"] += 1
                self.stats["next_timely"] += self.rows[identity][5]
        self.on = sum(r[5] for r in block["messages"][1200:])
        self.on_open = sum(r[6] is not None and r[6]<=r[3]*1000 for r in block["messages"][1200:])
        self.actual = block["cost"]["dg_actual_prb_symbols"]
        self.locked = block["cost"]["dg_reserved_prb_symbols"]
        self.grants = len(block["grants"])
        assert self.actual == self.stats["attempts"]*180+sum(c["state"] for c in self.counts.values())*108
        assert self.on == sum(c["timely"] for c in self.counts.values())

    def path(self, k):
        t = self.attempts.get(k,[])
        if not t:
            return "unsent"
        if not t[-1][7]:
            return "undecoded"
        if not self.rows[k][5]:
            return "late"
        if len(t)==1:
            return "first_attempt"
        return "next_retry" if t[1][0]//2 == t[0][0]//2+1 else "later_retry"

    def endpoint(self, key):
        return dict(message=self.rows[key], attempts=self.attempts.get(key,[]), path=self.path(key))

    def chosen_message(self, b, a):
        if a==policy.STOP:
            return None
        if kind(a)=="state":
            u=policy.FLEX[a//2]
            return (u,b//2)
        u=old.ue_of(a)
        t=self.slot_attempt[2*b+a%2,u]
        return (u,t[6]) if t[6] is not None else None


def sign(number):
    return "more" if number>0 else "less" if number<0 else "equal"


def allocations(x,y):
    result=Counter()
    result["net"] = x.on-y.on
    result["open_net"] = x.on_open-y.on_open
    result["actual"] = x.actual-y.actual
    result["locked"] = x.locked-y.locked
    result["event_attempts"] = x.stats["attempts"]-y.stats["attempts"]
    result["grants"] = x.grants-y.grants
    for field in ("early_failed_fresh","next_legal","next_used","next_timely"):
        for label,obj in (("left",x),("right",y)):
            result[label+"_"+field]=obj.stats[field]
    for k in x.early_failures.keys() & y.early_failures.keys():
        left,right=x.early_failures[k],y.early_failures[k]
        result["shared_early_fail"]+=1
        if left[0] and right[0]:
            pattern=("left" if left[1] else "")+("right" if right[1] else "") or "neither"
            result["both_legal_"+pattern]+=1
            result["both_legal_"+pattern+"_net"]+=x.rows[k[:2]][5]-y.rows[k[:2]][5]
    for basis,units in (("event",(x.stats["attempts"],y.stats["attempts"])),("dynamic",(x.actual,y.actual))):
        a,b = units
        volume = (a-b)*(x.on/a+y.on/b)/2
        productivity = (a+b)*(x.on/a-y.on/b)/2
        assert abs(volume+productivity-result["net"])<1e-10
        result[basis+"_volume"],result[basis+"_yield"] = volume,productivity
    resource_equal = (x.actual,x.locked,x.grants)==(y.actual,y.locked,y.grants)
    result["equal_episode"]=int(resource_equal)
    result["equal_episode_net"]=int(resource_equal)*result["net"]
    for slot in sorted(x.counts.keys()|y.counts.keys()):
        l,r=x.counts[slot],y.counts[slot]
        match=all(l[f]==r[f] for f in ("state","event_reserved","event_actual"))
        group="equal_slot" if match else "other_slot"
        delta=l["timely"]-r["timely"]
        result[group+"_net"]+=delta
        result[group+"_up"]+=max(0,delta)
        result[group+"_down"]+=max(0,-delta)
    assert result["equal_slot_net"]+result["other_slot_net"]==result["net"]
    return result


def compare(key, name, blocks, ledgers, controllers, stream):
    left,right="vqPair",name
    x,y=ledgers[left],ledgers[right]
    result=allocations(x,y)
    first=first_difference(blocks[left],blocks[right])
    view=None
    if first:
        (b,m),a,c=first
        v,w=(controllers[n].views[b,m] for n in (left,right))
        assert {k:t for k,t in v.items() if k!="masked_pick"}=={k:t for k,t in w.items() if k!="masked_pick"}
        phys=next((j for j in range(b,205) if x.plans.get(j)!=y.plans.get(j)),None)
        chosen={}
        for label,k in ((left,x.chosen_message(b,a)),(right,y.chosen_message(b,c))):
            chosen[label]=None if k is None else {n:obj.endpoint(k) if k[0]>=12 else {"message":obj.rows[k]}
                                                  for n,obj in ((left,x),(right,y))}
        view=dict(batch=b,micro=m,actions=[a,c],kinds=[kind(a),kind(c)],first_different_layout=phys,
                  layout_at_first=[x.plans.get(b,[]),y.plans.get(b,[])],public=v,right_masked=w["masked_pick"],chosen=chosen)
    assert x.rows.keys()==y.rows.keys()
    for k,row in x.rows.items():
        other=y.rows[k]
        assert row[:4]==other[:4]
        if k[0]<12 or row[5]==other[5]:
            continue
        step=row[5]-other[5]
        winner,loser=(x,y) if step>0 else (y,x)
        result["saved" if step==1 else "displaced"]+=1
        result["winpath_"+winner.path(k)]+=step
        result["loser_"+loser.path(k)]+=step
        price=sign(len(x.attempts.get(k,[]))-len(y.attempts.get(k,[])))
        result["message_"+price+"_net"]+=step
        result["message_"+price+("_up" if step>0 else "_down")]+=1
        old.write_line(stream,[key,name,k,x.endpoint(k),y.endpoint(k)])
    assert result["saved"]-result["displaced"]==result["net"]
    return dict(key=key,right=name,first=view,counts=dict(result))


def group(rows):
    totals=Counter()
    resources=defaultdict(Counter)
    first=Counter()
    transitions=Counter()
    for row in rows:
        c=row["counts"]
        totals.update(c)
        for tag in ("actual_"+sign(c["actual"]), "matched_all_costs" if c["equal_episode"] else "unmatched_all_costs"):
            resources[tag].update(episodes=1, net=c["net"], saved=c.get("saved",0), displaced=c.get("displaced",0))
        v=row["first"]
        if v is None:
            continue
        first["different"]+=1
        first["same_layout"]+=int(v["batch"]!=v["first_different_layout"])
        transitions["/".join(v["kinds"])]+=1
        p=v["public"]
        first["old_event_inflight"]+=int(any(a[1]//2<v["batch"] for a in p["event_inflight"]))
        first["state_inflight"]+=int(bool(p["state_inflight"]))
        first["pending_retry"]+=int(bool(p["retry"]))
        first["mask_changes_vq"]+=int(p["masked_pick"]!=v["actions"][0])
        first["mask_agrees_right"]+=int(p["masked_pick"]==v["actions"][1])
        for label,periodic in (("state",True),("event",False)):
            first["chosen_"+label+"_changed_delivery"]+=int(any(
                o and (o["vqPair"]["message"][0]<12)==periodic and
                o["vqPair"]["message"][5]!=o[row["right"]]["message"][5] for o in v["chosen"].values()))
    return dict(n=len(rows),totals=dict(totals),episode_cost_groups=dict(resources),
                first=first,first_action_types=transitions)


def main():
    study.setup()
    OUT.mkdir(exist_ok=True)
    receipt=read(SRC/"run.json")
    assert receipt["status"]=="complete"
    training=read(SRC/"training.json")
    for bank,root in (("inputs",base.ROOT),("files",SRC)):
        for path,digest in training[bank].items():
            if path.endswith(".pt"):
                assert base.checksum(root/path)==digest
    rows=[]
    with gzip.open(OUT/"changed_messages.jsonl.gz","wt",encoding="utf-8") as details:
        for seed,n,_,digest in receipt["business"]:
            path=SRC/f"new_{seed}.jsonl.gz"
            assert base.checksum(path)==digest
            archives={tuple(key[1:]):block for key,block in old.items(path) if key[-1] in ARMS}
            for lag in base.CLOCKS:
                source=base.inputs(seed,lag)
                for rep in base.REPLICAS:
                    blocks={name:archives[lag,rep,name] for name in ARMS}
                    positions=defaultdict(set)
                    for name in ARMS[1:]:
                        p=first_difference(blocks["vqPair"],blocks[name])
                        if p:
                            for side in ("vqPair",name):
                                positions[side].add(p[0])
                    ctrls={a:replay(source,b,rep,a,positions[a]) for a,b in blocks.items()}
                    ledgers={a:Ledger(b,ctrls[a].candidates) for a,b in blocks.items()}
                    for name in ARMS[1:]:
                        rows.append(compare([seed,lag,rep],name,blocks,ledgers,ctrls,details))
    base.save(OUT/"paired_episodes.json",rows)
    result={}
    for name in ARMS[1:]:
        cohort=[r for r in rows if r["right"]==name]
        result[name]={"all":group(cohort)}
        for lag in base.CLOCKS:
            result[name][str(lag)]=group([r for r in cohort if r["key"][1]==lag])
        fields=("net","event_volume","event_yield","dynamic_volume","dynamic_yield","equal_slot_net","other_slot_net")
        rng=np.random.default_rng(4096)
        ix=rng.integers(24,size=(10000,24))
        intervals={}
        for field in fields:
            vals=np.array([r["counts"].get(field,0) for r in sorted(cohort,key=lambda r:r["key"])]).reshape(24,2,2).mean(2)
            contrasts={"overall":vals.mean(1),"fast":vals[:,0],"slow":vals[:,1],"fast_minus_slow":vals[:,0]-vals[:,1]}
            intervals[field]={k:[v.mean(),*np.quantile(v[ix].mean(1),[.025,.975])] for k,v in contrasts.items()}
        result[name]["paired_intervals"]=intervals
    prior=read(SRC/"audit.json")
    for name in ARMS[1:]:
        verified=result[name]["all"]["totals"]
        official=prior["pairs"]["vqPair/"+name]
        assert [verified["saved"],verified["displaced"]]==[official["saved"],official["lost"]]
        assert abs(verified["actual"]/96-official["actual"]["mean"])<1e-8
    base.save(OUT/"summary.json",result)


if __name__=="__main__":
    main()
