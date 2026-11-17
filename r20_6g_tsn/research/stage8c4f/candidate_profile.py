"""Separate candidate count from known-cohort size; no learned fitting."""
from dataclasses import replace
from time import perf_counter_ns
from statistics import mean
import tracemalloc
from r20_6g_tsn.structured_rl.opportunity import JointOpportunity
from r20_6g_tsn.research.stage8c3c.test_structured import fixture
from rl_training.stage8c4f_approximator import MODEL,public_state,samples,Fitted
from .experiment import build_row,rows_pred
from .common import *

def main():
    d=read(OUT/'dataset.json');fit=Fitted.load_diagnostic(OUT/'supervised_O1_diagnostic.pt',samples(d['development']+d['teacher']+d['supplement'],'O1'));rows=[]
    for nf in (4,8):
        for n in (1,2,4,8):
            if n>nf:continue
            ob,ct,_=fixture(deadlines=(245760,)*nf,z=(1,)*nf)
            # All packets are already generated. Later-generated known packets
            # are not ready at the root, but can compete in subsequent windows.
            pp=tuple(p if j<n else replace(p,generation=1000,ready=1000+MODEL.preparation_ticks) for j,p in enumerate(ob.packets))
            ids=tuple(p.packet_id for p in pp[:n]);ob=replace(ob,packets=pp,candidate_ids=ids);ct=replace(ct,candidates=ct.candidates[:n])
            calc=JointOpportunity(MODEL);ns=[]
            for _ in range(3):t=perf_counter_ns();op=calc.calculate(ob,ct);ns.append(perf_counter_ns()-t)
            r=build_row('candidate-profile','candidate-profile',ob,ct,op);nn=[];hh=[]
            for _ in range(10):
                t=perf_counter_ns();s=public_state(ob,ct);hh.append(perf_counter_ns()-t)
                t=perf_counter_ns();rows_pred(fit,[dict(r,features=s)],'O1');nn.append(perf_counter_ns()-t)
            tracemalloc.start();rows_pred(fit,[r],'O1');peak=tracemalloc.get_traced_memory()[1];tracemalloc.stop()
            rows.append(dict(flows=nf,candidates=n,depth=4,exact_ns=stats(ns),H_features_ns=stats(hh),
                approximation_pack_forward_ns=stats(nn),approximation_peak_python_bytes=peak,
                branches=op.branches,nodes=op.nodes,no_accuracy_claim=True))
    write('candidate_scaling.json',dict(rows=rows,production_limits_unchanged=True,
        memory_scope='tracemalloc Python allocations; excludes native torch allocator and full process RSS'))
    print('Independent candidate-count profiling:',len(rows),'cells, no fits',flush=True)

if __name__=='__main__':main()
