from dataclasses import replace
from fractions import Fraction as F
from time import perf_counter_ns
from .common import *
from ..stage8c4h.runtime import LeanReportedSimulator,RuleScheduler,rule_action,guidance
from ..stage8c4j.runtime import metrics
from ..stage8c4n.runtime import run as student_run, summary as student_summary
from ..stage8c4n.analyze import ni
from ...structured_rl.comparators import replace_average_signal
from ...baselines.base_scheduler import choose
from ...model.config import load_model_config

class Scheduler(RuleScheduler):
    def select(self,ctx):
        d=super().select(ctx);ob,O,_=self.last
        if self.kind in ('EWMA_O','Cumulative_O'):
            alt=replace_average_signal(ob,'EWMA' if self.kind=='EWMA_O' else 'cumulative')
            action=rule_action('B4',alt,O,ctx);self.audit[-1]['action']=action
            d=choose(ctx,next((p for p in ctx.candidates if p.packet_id==action),None),self.kind)
        return d

def main():
    assert not integrity();config=read(CONFIG)
    # First semantic access occurs only after the separately frozen entry and Gated seal.
    write('access_receipt.json',dict(first_semantic_access_utc=__import__('datetime').datetime.now(__import__('datetime').timezone.utc).isoformat(),
        trace_sha=sha(TRACES),Gated_already_sealed=True,policy_updates=0))
    traces=read(TRACES);assert len(traces)==6;rows=[]
    from rl_training.stage8c4n_learning import Learner,torch,phash
    torch.set_num_threads(1);learners={(v,seed):Learner.load(ROOT/f'artifacts/stage8c4n/{v}/seed{seed}/checkpoint6.pt') for v in config['learned'] for seed in config['seeds']}
    for s0 in traces:
        horizon=max(p['generation_tick']+p['deadline_duration_ticks'] for p in s0['packets'])
        s=dict(s0,horizon_ticks=horizon);cc,pp=public_scenario(s);model=load_model_config(require_verified_gates=False)
        refs={}
        for name in config['rules']:
            path=OUT/'runs'/f"{s['id']}_{name}.json"
            if path.exists():r=read(path)
            else:
                kind={'Teacher':'B4','H':'B1','RawVQ':'B3'}.get(name,name)
                sim=LeanReportedSimulator(model,cc,s['private_TB_outcomes'],kind,horizon=horizon,mirror=name=='Teacher')
                if name in ('EWMA_O','Cumulative_O'):sim.scheduler=Scheduler(sim.observer,model,name)
                sim.add_trace(pp);start=perf_counter_ns();sim.run();elapsed=perf_counter_ns()-start
                m=metrics(sim);audit=sim.scheduler.audit
                r=dict(config=s['id'],method=name,seed=None,metrics=m,full_FLUSH=True,
                    horizon_ticks=horizon,collection_ns=elapsed,policy_updates=0,
                    action_H_errors=sum(not q['mask'][q['actions'].index(q['action'])] for q in audit),
                    causal_DTO_checks=sim.scheduler.mirror_checks,online_O_calls=len(audit),
                    trace_sha=sha(TRACES),private_outcome_binding=__import__('hashlib').sha256(canonical(s['private_TB_outcomes'])).hexdigest(),
                    action_hash=__import__('hashlib').sha256(canonical([(q['tick'],q['action']) for q in audit])).hexdigest())
                write(path.relative_to(OUT).as_posix(),r)
            refs[name]=r['metrics'];rows.append(r);print(s['id'],name,'OT',r['metrics']['on_time'],'/',r['metrics']['generated'],flush=True)
        for v in config['learned']:
            for seed in config['seeds']:
                path=OUT/'runs'/f"{s['id']}_{v}_seed{seed}.json"
                if path.exists():r=read(path)
                else:
                    before=phash(learners[v,seed].policy)
                    sim,records,elapsed=student_run(s,v,learners[v,seed]);summary=student_summary(sim,records,elapsed)
                    assert before==phash(learners[v,seed].policy),'frozen checkpoint changed in memory'
                    r=dict(config=s['id'],method='Frozen_RL' if v=='B4' else 'Frozen_BC',variant=v,seed=seed,
                        **summary,NI=ni(summary['metrics'],refs['Teacher'],config),policy_updates=0,policy_hash_unchanged=True,
                        checkpoint_sha=sha(ROOT/f'artifacts/stage8c4n/{v}/seed{seed}/checkpoint6.pt'),trace_sha=sha(TRACES),
                        private_outcome_binding=__import__('hashlib').sha256(canonical(s['private_TB_outcomes'])).hexdigest())
                    write(path.relative_to(OUT).as_posix(),r)
                rows.append(r);print(s['id'],r['method'],seed,'NI',r['NI'],flush=True)
    write('run_index.json',dict(rows=[dict(config=r['config'],method=r['method'],seed=r['seed']) for r in rows],runs=len(rows),
        family_count=6,learned_seeds=config['seeds'],policy_updates=0,held_out_now_evaluated=True))

if __name__=='__main__':
    import sys
    if sys.argv[1]=='freeze':freeze()
    elif sys.argv[1]=='run':main()
    else:raise ValueError(sys.argv[1])
