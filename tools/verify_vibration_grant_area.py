"""Recompute all phase area totals from the compact ledgers and frozen link tables."""
import csv
import gzip
import hashlib

import numpy as np

from tools.replay_vibration_grant_cost import SEEDS, ROOT, old, previous


WIRE=np.dtype([("batch","<i4"),("order","u1"),("gateway","u1"),("pos","u1"),
               ("flags","u1"),("mcs","u1"),("width","u1"),("minimum","u1"),
               ("used","<u2"),("cap","<u2")])


def artifact_digest(path):
    h=hashlib.sha256()
    with path.open("rb") as stream:
        while chunk:=stream.read(1<<20):
            h.update(chunk)
    return h.hexdigest()


def verify(seed,arm,caps,end):
    folder=ROOT/str(seed)/arm
    summary=previous.load(folder/"manifest.json")
    assert all(artifact_digest(folder/p)==h for p,h in summary["artifacts"].items())
    sums=np.zeros((4,7),dtype="int64")
    table_keys=np.array((100,44341*200,(end+4999999)//5000000))
    phases=("startup","discovery","validation","drain")
    with gzip.open(folder/"widths.bin.gz","rb") as stream:
        while data:=stream.read(262144*WIRE.itemsize):
            rows=np.frombuffer(data,dtype=WIRE)
            r=rows["gateway"]<2
            m=rows["mcs"]
            w=rows["width"].astype("i4")
            idx=rows["minimum"].astype("i4")
            used=rows["used"]
            assert ((w>0)&(w<=106)&(idx<=w)&(rows["gateway"]<17)&(m<=28)).all()
            assert ((rows["order"]<2)&(rows["pos"]<2)&(rows["flags"]<64)).all()
            expected=caps[r.astype(int),m,w]
            assert np.array_equal(expected,rows["cap"])
            assert np.all(caps[r.astype(int),m,idx] >= used)
            assert np.all((idx==0)==(used==0))
            assert np.all((idx<=1)|(caps[r.astype(int),m,np.maximum(0,idx-1)]<used))
            stage=np.searchsorted(table_keys,rows["batch"],side="right")
            for i in np.unique(stage):
                p=stage==i
                empty=p & (used==0)
                nonempty=p & ~empty
                sums[i]+=(p.sum(),empty.sum(),12*w[p].sum(),12*w[empty].sum(),
                          12*(w[nonempty]-idx[nonempty]).sum(),12*idx[p].sum(),int(used[p].sum()))
    fields=("grants","empty_grants","PUSCH_PRB_symbols_granted","empty_area",
            "nonempty_excess_area","nonempty_minimum_area","used_IP_B")
    with (ROOT/"absolute_area.csv").open(encoding="utf-8",newline="") as stream:
        for row in csv.DictReader(stream):
            if int(row["seed"])==seed and row["arm"]==arm and row["phase"] in phases:
                assert np.array_equal(sums[phases.index(row["phase"])], [int(row[k]) for k in fields])
    return int(sums[:,0].sum())


if __name__=="__main__":
    model=old.local.base.prior.previous.width
    caps=np.array([[[0]+[max(0,model.net_capacity(w,m)-fee) for w in range(1,107)]
                    for m in range(29)] for fee in (0,5)])
    assert np.all(np.diff(caps,axis=2)>=0)
    end=previous.load(ROOT/"inputs.json")["source_end_exclusive_ns"]
    rows={f"{seed}/{arm}":verify(seed,arm,caps,end) for seed in SEEDS
          for arm in ("calendar","last_issue","public_fit")}
    old.json_file(ROOT/"area_validation.json",dict(verified_grants=rows,
                  checks=["same modeled MCS and monitor overhead table","minimum legal width",
                          "all seven area/traffic totals by cutoff","artifact digests"]))
