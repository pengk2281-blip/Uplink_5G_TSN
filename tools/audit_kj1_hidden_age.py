"""Validate early-layout tensors against the live public controller and audit saved business outcomes."""
from collections import Counter,defaultdict
import numpy as np

from tools import kj1_conditional_age_training as age
from tools import eval_kj1_hidden_age as evaluate

OUT,base,trial = age.OUT,age.base,age.trial


class PrefixChecked(Exception):
    pass


class Inspect(age.batch.LayoutActor):
    def __init__(self,case,which,tensors):
        super().__init__(None,"bc",case,case["plans"][which])
        self.which,self.tensors,self.checked = which,tensors,0

    def choose(self,st):
        b,m = st.tick//trial.old.CYCLE,len(st.issued)
        if b>self.entry["anchor"]:
            raise PrefixChecked
        if b==self.entry["anchor"]:
            from copy import deepcopy
            book = deepcopy(self.book)
            book.advance(b)
            hist = age.policy.BatchHistory(st) if m==0 else self.history
            menu = book.menu(hist.menu(st)[0])
            raw,q,mask = age.encode(st,hist,book,menu)
            for key,item in zip(("x","q","m","a"),(raw,q,mask,self.plan[m])):
                assert np.array_equal(item,self.tensors[f"{key}{self.which}"][m])
            self.checked += 1
        return super().choose(st)


def labels():
    groups = age.read(OUT/"labels.json")["groups"]
    counter = Counter()
    by_arm = {}
    for g in groups:
        if g.get("absent"):
            counter["absent"]+=1
            continue
        k=g["group"]
        case=age.read(OUT/f"prefix_{k}.json")
        assert abs(g["gap"]-sum(s["diff"] for s in g["samples"])/4)<1.e-10
        counter["positions"]+=1
        x=[s["diff"] for s in g["samples"]]
        counter["sign_flip"]+=int(min(x)<0<max(x))
        counter["zero_world"]+=x.count(0)
        counter["positive"]+=int(g["gap"]>0)
        counter["negative"]+=int(g["gap"]<0)
        counter["tie"]+=int(g["gap"]==0)
        counter["event_to_state"]+=int(g["pair"][0]>=12>g["pair"][1])
        counter["check_branches"]+=len(x)*2
        with np.load(OUT/f"steps_{k}.npz") as tensors:
            for side in (0,1):
                msgs,clock,radio = base.inputs(g["seed"],g["lag"])
                ctrl = Inspect(case,side,tensors)
                ep=age.Episode(base.PROFILE,msgs,ctrl,clock,radio)
                try:
                    while not ep.complete:
                        ep.step()
                except PrefixChecked:
                    pass
                assert ctrl.checked==4
                counter["live_step_matches"]+=ctrl.checked
    for arm in trial.ARMS:
        result=Counter()
        for rep in trial.REPS:
            log=age.read(OUT/f"train_{arm}_{rep}.json")
            for g,old,new in zip(groups,log["bc_margin"],log["trained_margin"]):
                if not g.get("absent") and g["gap"]:
                    lab="positive" if g["gap"]>0 else "negative"
                    result[lab]+=1
                    result[lab+"_correct_change"]+=int((new-old)*g["gap"]>0)
        by_arm[arm]=dict(result)
    return dict(coverage=counter,margins=by_arm)


def business():
    reg=age.read(OUT/"evaluation.json")
    assert reg["status"]=="complete" and reg["summary"]==base.checksum(OUT/"summary.json")
    detail = defaultdict(Counter)
    flips = Counter()
    for src in reg["sources"]:
        path = OUT/f"business_{src['seed']}.jsonl.gz"
        assert src["file"]==base.checksum(path)
        table={(c,r,n):(m,f) for c,r,n,m,f in src["rows"]}
        masks={}
        for (s,c,r,n),block,met,flows in trial.old.items(path):
            assert s==src["seed"]
            assert table[c,r,n]==({k:met[k] for k in evaluate.METRICS},flows)
            rows=block["messages"]
            assert base.verify_contract(rows)==flows
            assert trial.trace_hash([m[:4] for m in rows])==src["source"]
            assert met["on"]==sum(m[5] for m in rows[1200:])
            assert met["grants"]==len(block["grants"])<=trial.CAP[0]
            assert met["actual"]<=met["locked"]<=trial.CAP[1]
            flips["gate_lost"]+=met["gate_lost"]
            flips["gate_saved"]+=met["gate_saved"]
            flips["state_gate_flips"]+=met["state_gate_flips"]
            flips["rollouts"]+=1
            masks[c,r,n]=np.array([m[5] for m in rows[1200:]],dtype=bool)
        assert len(masks)==50
        for c in base.CLOCKS:
            for new,ref in evaluate.PAIRS:
                reps=base.REPLICAS if ref in evaluate.EXTRA else trial.REPS
                for r in reps:
                    a,b=masks[c,r,new],masks[c,0 if ref=="deadline" else r,ref]
                    tag=f"{c}_{new}-{ref}"
                    detail[tag].update(n=1,saved=int((a&~b).sum()),lost=int((b&~a).sum()))
    assert flips["rollouts"]==1200
    return dict(paired_identity=detail,gate=flips)


if __name__=="__main__":
    base.save(OUT/"audit.json",dict(**labels(),**business()))
