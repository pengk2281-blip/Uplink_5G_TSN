from dataclasses import asdict
from pathlib import Path
from time import monotonic, perf_counter_ns
from unittest.mock import patch
import numpy as np
from . import run as primary
from .run import evaluate,history_packets,safety,engine,choose,exact_values,summarize
from .review import OUT as PARENT
from ..g8_three_arm_mvp_v1.core import BASE, ROOT, read, write, sha
from ..g8_three_arm_mvp_v1.run import verify,seal

OUT=BASE/'artifacts/g8_public_arrival_factorial_v1'
PROTO=BASE/'docs/G8_PUBLIC_ARRIVAL_CONTINUOUS_FACTORIAL_V1_PROTOCOL.md'


class Scheduler:
    name='causal forecast factorial';complexity='frozen 4/8 opportunity forecast'
    def __init__(self,observer,nominal,mode):self.observer,self.nominal,self.mode=observer,nominal,mode;self.rows=[]
    def select(self,ctx):
        begin=perf_counter_ns();obs=self.observer.refresh(ctx);observed=perf_counter_ns()-begin
        start=perf_counter_ns();view=safety(self.nominal,obs,ctx,use_dominance=False)
        legal=[a for a,ok in zip(view.actions,view.h_mask) if ok];problem=None;vectors=None;history=[]
        if len(legal)==1:action=legal[0]
        else:
            if self.mode=='A4':history=history_packets(self.observer.packets.values(),ctx.tick)
            problem,vectors,action,_=evaluate(self.nominal,obs,ctx,history,self.mode)
        elapsed=perf_counter_ns()-start
        self.rows.append(dict(tick=ctx.tick,action=action,actions=view.actions,legal=view.h_mask,H=view.H,
            observation=engine.rational(asdict(obs)),context=engine.rational(asdict(ctx)),forecast_history=history,
            forecasts=problem.forecasts if problem else [],forecast_sources=problem.forecast_sources if problem else [],
            expected_vectors=engine.rational(vectors) if vectors else None,end=problem.end if problem else None,
            nodes=problem.calls if problem else 0,forecast_packet_count=len(problem.pp) if problem else 0,
            online_ns=elapsed,observation_ns=observed))
        return choose(ctx,next((p for p in ctx.candidates if p.packet_id==action),None),self.mode)


def trial(tape,p,mode):
    with patch.object(primary,'Scheduler',lambda observer,nominal:Scheduler(observer,nominal,mode)):
        tr=primary.trial(tape,p)
    tr['method']=mode;return tr


def main():
    assert not OUT.exists();frozen=dict(read(PARENT/'delivery_manifest.json')['bindings']);verify(frozen)
    for path in (PARENT/'delivery_manifest.json',PROTO,Path(__file__)):
        frozen[path.relative_to(ROOT).as_posix()]=sha(path)
    write(OUT/'entry.json',dict(bindings=frozen,new_modes=['A4','C8'],primary_remains='A8',
        posthoc_development_attribution=True,new_training=False,G8_original=False))
    start=monotonic();executions=0
    try:
        bundles=read(engine.DRIFT/'private_tapes.json');all_rows={p:{} for p in ('1/10','1/5')};costs={}
        for mode in ('A4','C8'):
            mode_start=monotonic();times=[];queries=[]
            for p in all_rows:
                rows=[]
                for i,bundle in enumerate(bundles):
                    assert monotonic()-mode_start<900,'registered per-arm abnormal wall protection'
                    tr=trial(bundle['worlds'][p],p,mode);executions+=1
                    write(OUT/'runs'/mode/p.replace('/','_')/f'tape{i}.json',tr);rows.append(exact_values(tr))
                    times.extend(r['online_ns'] for r in tr['actions']);queries.extend(r['online_ns'] for r in tr['actions'] if r['nodes'])
                    if (i+1)%10==0:print(dict(mode=mode,world=p,completed=i+1,total=executions,seconds=monotonic()-start),flush=True)
                all_rows[p][mode]=rows
            stat=lambda v:dict(count=len(v),mean_ms=float(np.mean(v)/1e6),median_ms=float(np.median(v)/1e6),
                p95_ms=float(np.quantile(v,.95)/1e6),maximum_ms=max(v)/1e6)
            costs[mode]=dict(all_decisions=stat(times),model_queries=stat(queries))
        reports={};pairs={}
        for p in all_rows:
            all_rows[p]['C4']=[exact_values(read(engine.OUT/'runs'/p.replace('/','_')/'EC'/f'tape{i}.json')) for i in range(40)]
            all_rows[p]['A8']=[exact_values(read(primary.OUT/'runs'/p.replace('/','_')/f'tape{i}.json')) for i in range(40)]
            reports[p]={m:{part:summarize(a,b) for part,a,b in (
                ('all',all_rows[p]['C4'],rows),('first_half',all_rows[p]['C4'][:20],rows[:20]),
                ('second_half',all_rows[p]['C4'][20:],rows[20:]))} for m,rows in all_rows[p].items()}
            pairs[p]={f'{a}_minus_{b}':summarize(all_rows[p][b],all_rows[p][a])
                for a,b in (('A4','C4'),('A8','C8'),('C8','C4'),('A8','A4'))}
        write(OUT/'analysis.json',dict(vs_C4=reports,factor_pairs=pairs));write(OUT/'online_cost.json',costs)
        gates={m:all(reports['1/5'][m][part]['joint_mean'] for part in ('all','first_half','second_half'))
            and reports['1/10'][m]['all']['all_metrics_nonworse'] for m in ('A4','C8','A8')}
        write(OUT/'decision.json',dict(execution_passed=True,new_complete_trajectories=executions,reused_complete_trajectories=160,
            frozen_primary='A8',joint_development_criteria=gates,posthoc_development_attribution=True,
            new_training=False,seconds=monotonic()-start,G8_original=False))
        print(read(OUT/'decision.json'),flush=True)
        print({p:{m:{k:v['candidate_mean'] for k,v in r['all'].items() if k in engine.KEYS} for m,r in mm.items()} for p,mm in reports.items()},flush=True)
    except BaseException as exc:write(OUT/'failure.json',dict(error=repr(exc),complete_executions=executions));raise
    finally:seal(OUT,frozen)


if __name__=='__main__':main()
