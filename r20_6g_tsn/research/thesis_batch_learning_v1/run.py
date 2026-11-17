"""Prepared 16-episode experiment. Default invocation only runs preflight.

--execute is reserved for a later explicitly authorized training request.
No resume, implicit install, fallback policy or automatic extra experiment.
"""
import time
PROCESS_START=time.monotonic()
from pathlib import Path
from threading import Timer
import argparse
import hashlib
import json
import os
import sys
import traceback

import numpy as np
import torch

from .data import ROOT, SPEC_PATH, spec, scenario, ForecastPlanner
from .learning import Learner, rollout, parameter_sha
from .analysis import evaluate, generalization, key
from ..thesis_batch_service_v1.runtime import BatchSimulator, make_config, edf, paced_edf, value_greedy

OUT=ROOT/'artifacts/thesis_batch_learning_v1'
PREP=ROOT/'artifacts/thesis_batch_learning_v1_preparation/prepared.json'
PROTOCOL=ROOT/'docs/THESIS_BATCH_LEARNING_V1_PROTOCOL.md'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x',encoding='utf-8') as file:
        json.dump(value,file,ensure_ascii=False,indent=2,allow_nan=False)


class Budget:
    def __init__(self):
        OUT.mkdir(exist_ok=False)
        self.started=self.completed=self.failed=self.updates=0
        self.current=None;self.constructed=False;self.physical_complete=False
        self.ledger=(OUT/'executions.jsonl').open('x',encoding='utf-8',buffering=1)
        self.timer=Timer(max(.001,spec()['budget']['seconds']-(time.monotonic()-PROCESS_START)),self.timeout)
        self.timer.daemon=True;self.timer.start()

    def snapshot(self):
        return {'pid':os.getpid(),'started':self.started,'completed':self.completed,'failed':self.failed,
                'optimizer_updates':self.updates,'elapsed_seconds':time.monotonic()-PROCESS_START,
                'active':self.current,'physical_complete':self.physical_complete,
                'cap_starts':800,'cap_seconds':1800}

    def timeout(self):
        # A hard stop also covers a native numerical call that never returns.
        try:
            write(OUT/'watchdog_stop.json',{'reason':'1800-second hard stop','budget':self.snapshot()})
        finally:
            os._exit(124)

    def check(self):
        if time.monotonic()-PROCESS_START>=spec()['budget']['seconds']:
            raise RuntimeError('wall-time stop')

    def begin(self,name):
        self.check()
        if self.started>=spec()['budget']['start_cap_including_failures']:
            raise RuntimeError('800-start budget stop')
        self.started+=1;self.current=name;self.constructed=False;self.physical_complete=False
        self.ledger.write(json.dumps({'event':'begin',**self.snapshot()},ensure_ascii=False)+'\n')
        self.ledger.flush()

    def factory(self,config,outcomes,policy=edf):
        self.check()
        if self.current is None or self.constructed:
            raise RuntimeError('each scenario construction requires a newly charged job')
        self.constructed=True
        return BatchSimulator(config,outcomes,policy)

    def complete(self):
        if not self.constructed or self.physical_complete:
            raise RuntimeError('completion accounting invariant')
        self.completed+=1;self.physical_complete=True
        self.ledger.write(json.dumps({'event':'physical_complete',**self.snapshot()},ensure_ascii=False)+'\n')

    def note_update(self):
        self.check();self.updates+=1

    def finish(self):
        self.timer.cancel();self.ledger.close()


def execute():
    cfg=spec()
    prep=json.loads(PREP.read_text(encoding='utf-8'))
    source={p.name:sha(p) for p in Path(__file__).parent.glob('*.py')}
    if not prep['passed'] or prep['source_sha256']!=source or prep['spec_sha256']!=sha(SPEC_PATH) or prep['protocol_sha256']!=sha(PROTOCOL):
        raise RuntimeError('prepared code/specification changed; forward-only preflight required')
    if any(sha(ROOT.parent/rel)!=expected for rel,expected in prep['dependencies_sha256'].items()):
        raise RuntimeError('prepared physical or public interface dependency changed')
    if sha(ROOT/'configs/thesis_batch_service_v1.json')!=cfg['base_sha256']:
        raise RuntimeError('frozen physical business specification changed')
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    budget=Budget();records={};models={}
    write(OUT/'entry.json',{'pid':os.getpid(),'source_sha256':source,'spec_sha256':sha(SPEC_PATH),
                           'protocol_sha256':sha(PROTOCOL),'prepared_receipt_sha256':sha(PREP),
                           'runtime':{'python':sys.version,'torch':torch.__version__,'numpy':np.__version__},
                           'budget':budget.snapshot()})
    def save_record(name,record):
        records[name]=record
        write(OUT/'records'/f'{name}.json',record)

    def model_job(seed,arm,namespace,session,greedy,quota=1,collect=False):
        mode='greedy' if greedy else 'sampled'
        name=key(seed,arm,namespace,session,mode,quota)
        budget.begin(name)
        packets,outcomes=scenario(namespace,session)
        result=rollout(models[(seed,arm)].model,arm,make_config(quota),packets,outcomes,
                       greedy=greedy,stream=(namespace,session,seed),budget=budget,collect=collect)
        save_record(name,result.record)
        return result

    def rule_job(rule,namespace,session,quota=1):
        name=key('rule',rule,namespace,session,'greedy',quota)
        budget.begin(name)
        packets,outcomes=scenario(namespace,session);config=make_config(quota)
        policy={'batch_EDF':edf,'paced_EDF':paced_edf,'forecast_two_window':ForecastPlanner(config),
                'myopic_VQ':value_greedy(config)}[rule]
        durations=[]
        def timed(obs,actions):
            budget.check();start=time.perf_counter();action=policy(obs,actions)
            durations.append(time.perf_counter()-start)
            return action
        sim=budget.factory(config,outcomes,timed);sim.add_trace(packets)
        obs,reward=sim.finish_reports();budget.complete()
        flow={}
        for f in ('A0','A1','B0','B1','E1'):
            rows=[r for r in obs.reports if r.flow_id==f]
            flow[f]=None if not rows else sum(r.on_time for r in rows)/len(rows)
        record={'P_s':float(reward),'generated':len(obs.packets),'on_time':sum(r.on_time for r in obs.reports),
                'flow':flow,'signature':[(d['tick'],tuple(sorted(x for x in d['chosen'] if x is not None))) for d in sim.decisions],
                'attempts':len(obs.sent),'RB_symbols':len(obs.sent)*24,'report_payload_bytes':len(obs.reports)*24,
                'final_tick':obs.tick,'inference_mean_seconds':float(np.mean(durations)),
                'inference_max_seconds':max(durations)}
        save_record(name,record)

    try:
        # Every arm uses the same 16 training scenarios for a given seed.
        for seed in cfg['seeds']:
            initial=None
            for arm in cfg['arms']:
                learner=Learner(seed);models[(seed,arm)]=learner
                digest=parameter_sha(learner.model)
                if initial is None:initial=digest
                if digest!=initial:raise RuntimeError('arm initialization mismatch')
                for episode,session in enumerate(cfg['datasets']['train_ids_by_seed'][str(seed)]):
                    trajectory=model_job(seed,arm,'train',session,False,collect=True)
                    update=learner.update(trajectory,budget)
                    write(OUT/'updates'/str(seed)/arm/f'{episode+1:02d}.json',update)
                checkpoint=OUT/'checkpoints'/str(seed)/f'{arm}.pt'
                checkpoint.parent.mkdir(parents=True,exist_ok=True)
                with checkpoint.open('xb') as file:
                    torch.save({'state_dict':learner.model.state_dict(),'optimizer':learner.optimizer.state_dict(),
                                'seed':seed,'arm':arm,'episodes':16,'source_sha256':source,
                                'parameter_sha256':parameter_sha(learner.model)},file)
        # Fixed greedy training replay is a diagnostic, not a new update.
        for seed in cfg['seeds']:
            for arm in cfg['arms']:
                for session in cfg['datasets']['train_ids_by_seed'][str(seed)][:2]:
                    model_job(seed,arm,'train',session,True)
                for session in cfg['datasets']['development_ids']:
                    for greedy in (True,False):model_job(seed,arm,'development',session,greedy)
        for rule in cfg['rules']:
            for session in cfg['datasets']['development_ids']:rule_job(rule,'development',session)
        for seed in cfg['seeds']:
            for arm in cfg['arms']:
                for session in cfg['datasets']['development_ids']:
                    model_job(seed,arm,'development',session,True,quota=2)
        for rule in cfg['rules']:
            for session in cfg['datasets']['development_ids']:rule_job(rule,'development',session,quota=2)
        development=evaluate(records,'development')
        write(OUT/'development_gate.json',development)
        confirmation=None
        if development['development_gate']:
            for seed in cfg['seeds']:
                for arm in cfg['arms']:
                    for session in cfg['datasets']['confirmation_ids']:
                        for greedy in (True,False):model_job(seed,arm,'confirmation',session,greedy)
            for rule in cfg['rules']:
                for session in cfg['datasets']['confirmation_ids']:rule_job(rule,'confirmation',session)
            confirmation=evaluate(records,'confirmation',development['locked_rule'])
            write(OUT/'confirmation.json',confirmation)
        result={'development':development,'confirmation':confirmation,
                'generalization_diagnostic':generalization(records,has_confirmation=confirmation is not None),
                'budget':budget.snapshot(),'stop_reason':'fixed 16-episode protocol completed' if confirmation else 'development gate failed; confirmation never materialized',
                'old_stops_preserved':True,'no_extension':True}
        write(OUT/'result.json',result)
    except BaseException:
        if budget.current is not None and not budget.physical_complete:
            budget.failed+=1
        write(OUT/'failure.json',{'traceback':traceback.format_exc(),'budget':budget.snapshot(),
                                'stop_reason':'execution failure, no retry or resume'})
        raise
    finally:
        write(OUT/'budget.json',budget.snapshot())
        budget.finish()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--execute',action='store_true',help='run ONLY after explicit user authorization of this frozen pilot')
    args=parser.parse_args()
    if args.execute:
        execute()
    else:
        from .preflight import run
        run()


if __name__=='__main__':
    main()
