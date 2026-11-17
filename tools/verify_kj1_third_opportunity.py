"""Independent, evaluator-only check with the disclosed next SR, actual head and native menus."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from tools import review_kj1_third_opportunity as work


class Observer(work.trial.Actor):
    def __init__(self,rep,site,side):
        super().__init__(work.parent.MODELS[rep],vq=True)
        self.site,self.side=site,side

    def choose(self,st):
        self.st=st
        return super().choose(st)

    def emit(self,b,m,a,menu,n):
        if [b,m]==self.site["pos"]:
            assert self.site["prefix"]==self.st.history_digest.hex()
            a=self.site["actions"][self.side]
        if [b,m]==[self.site["pos"][0]+1,0]:
            self.menu=menu
            raise work.Done
        return super().emit(b,m,a,menu,n)


def one(job):
    seed,items=job
    facts=work.parent.archive(seed)
    branches=dict(work.swap.read_gz(work.swap.OUT/f"source_{seed}.jsonl.gz"))
    output=[]
    for row,anchor in items:
        _,lag,rep=row["key"]
        cutoff_batch=row["site"][0]
        roots=set(map(tuple,row["known_heads"]))
        two=[]
        for i,block in enumerate((facts[lag,rep][0],branches[row["id"]])):
            obs=Observer(rep,anchor["site"],i)
            src,clock,radio=work.base.inputs(seed,lag)
            ep=work.policy.dyn.Episode(work.base.PROFILE,src,obs,clock,radio)
            try:
                while not ep.complete:
                    ep.step()
            except work.Done:
                assert block["decisions"][:len(obs.picks)]==obs.picks
            messages={(r[0],r[1]):r for r in block["messages"]}
            possible={}
            for g in obs.menu.values():
                if not g or g.ue not in row["third"]:
                    continue
                # Determine the payload actually available to this fresh/regrant from the
                # pre-existing UE buffer or its live application arrival at the future TX.
                # Looking up actual birth is limited to this after-the-fact check.
                u=g.ue
                tb=ep.runtime.tx[u].buffers.get(g.pid) if g.retry else None
                if tb:
                    seq=tb.private_refs[0][0].seq
                else:
                    start=g.interval[0]//work.air.US
                    sent_before={m.seq for m in ep.runtime.sent if m.ue==u}
                    seqs=[seq for terminal,seq in roots if terminal==u and seq not in sent_before and
                          messages[u,seq][2]<=start<messages[u,seq][3]]
                    if not seqs:
                        continue
                    seq,=seqs
                if (u,seq) not in roots:
                    continue
                off=g.slot%2
                if work.finish(cutoff_batch+1,off)<=messages[u,seq][3]*work.air.US:
                    possible.setdefault((u,seq),set()).add(off)
            # Direct native legal-menu access above neither uses projected candidate
            # identities nor discards a native action on the basis of a predicted mask.
            approx=row["actual"][i]["slots"]
            for (u,_),slots in possible.items():
                assert slots.issubset(approx.get(str(u),[]))
            observed=[r for r in block["attempts"] if r[0]//2==cutoff_batch+1 and (r[1],r[6]) in roots]
            two.append(dict(true_slots=sorted([u,seq,sorted(v)] for (u,seq),v in possible.items()),
                            actual_next_attempts=observed,third_results=[
                                [u,seq,messages[u,seq][4],messages[u,seq][5]] for u,seq in sorted(roots)]))
        output.append(dict(id=row["id"],key=row["key"],set=row["set"],sides=two))
    return output


def main():
    receipt=work.swap.age.read(work.OUT/"receipt.json")
    assert receipt["files"]["opportunities.jsonl.gz"]==work.base.checksum(work.OUT/"opportunities.jsonl.gz")
    rows=work.swap.read_gz(work.OUT/"opportunities.jsonl.gz")
    sites={j["id"]:j for j in work.swap.read_gz(work.swap.OUT/"anchors.jsonl.gz")}
    jobs=[(s,[(r,sites[r["id"]]) for r in rows if r["key"][0]==s]) for s in sorted({r["key"][0] for r in rows})]
    with ProcessPoolExecutor(max_workers=4,initializer=work.parent.setup) as pool:
        checks=[r for part in pool.map(one,jobs) for r in part]
    assert len(checks)==56
    path=work.OUT/"actual_heads.jsonl.gz"
    work.parent.dump(path,checks)
    work.base.save(work.OUT/"verification.json",dict(n=len(checks),code=work.base.checksum(Path(__file__)),
        actual=work.base.checksum(path),receipt=work.base.checksum(work.OUT/"receipt.json"),
        differences=[r["id"] for r in checks if r["sides"][0]["true_slots"]!=r["sides"][1]["true_slots"]]))


if __name__=="__main__":
    main()
