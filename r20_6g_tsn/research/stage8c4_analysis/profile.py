from copy import deepcopy
from dataclasses import replace
from time import perf_counter_ns
import tracemalloc
from r20_6g_tsn.structured_rl.opportunity import JointOpportunity,OpportunityBudgetError
from r20_6g_tsn.structured_rl.contracts import load_settings
from r20_6g_tsn.research.stage8c3c.test_structured import fixture
from r20_6g_tsn.model.config import load_model_config
from .common import *

def main():
    rows=[];model=load_model_config(require_verified_gates=False)
    for n in (1,2,4,8):
        obs,ctx,_=fixture(deadlines=(245760,)*n,z=(1,)*n)
        for depth in (2,4,6):
            for attempts in (1,2):
                cfg=deepcopy(load_settings());cfg['opportunity']['depth']=depth;m=replace(model,max_attempts=attempts)
                calc=JointOpportunity(m,cfg);ns=[];peaks=[];out=None;error=None
                try:
                    for _ in range(3):
                        t=perf_counter_ns();out=calc.calculate(obs,ctx);ns.append(perf_counter_ns()-t)
                    tracemalloc.start();out=calc.calculate(obs,ctx);_,peak=tracemalloc.get_traced_memory();tracemalloc.stop();peaks.append(peak)
                except OpportunityBudgetError as exc:
                    if tracemalloc.is_tracing():tracemalloc.stop()
                    error=str(exc)
                rows.append(dict(flows=n,candidates=n,depth=depth,max_attempts=attempts,status='budget_reject' if error else 'ok',error=error,time_ns=stats(ns),python_peak_bytes=max(peaks) if peaks else None,nodes=out.nodes if out else None,branches=out.branches if out else None))
    write('opportunity_scaling.json',dict(grid=rows,scope='Synthetic extended 8ms diagnostic deadlines; no frozen business/model/production-O change. Three repeats plus one Python-only memory probe. Native memory not counted.',approximation_trained=False))
    print('Profile complete',len(rows),'cells')

if __name__=='__main__':main()
