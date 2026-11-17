"""292 missing evaluations, immutable snapshots and an append-only budget ledger."""
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from threading import RLock, Timer
from time import monotonic
import hashlib
import json
import os
import sys
import traceback

import numpy as np
import torch

from ..g8_thesis_representation_p1_v1 import core
from ..g8_relation_table_v1_1.model import Policy

BASE, ROOT = core.BASE, core.ROOT
PARENT = BASE / 'artifacts/g8_thesis_representation_p1_v1'
OUT = BASE / 'artifacts/g8_thesis_representation_p1_eval_complete_v1'
SPEC = BASE / 'configs/g8_thesis_representation_p1_frozen_20261016.json'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as stream:
        json.dump(core.engine.plain(value), stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')


class Budget:
    def __init__(self, parent_stop):
        self.begin_time = monotonic(); self.start_utc = datetime.now(timezone.utc).isoformat()
        self.base = parent_stop['budget']; self.new_started = self.new_completed = self.new_failed = 0
        self.new_queries = 0; self.active = None; self.categories = Counter()
        self.completed_categories = Counter(); self.seen = set(); self.finished = False
        self.lock = RLock()
        self.journal = (OUT / 'executions.jsonl').open('x', encoding='utf-8', buffering=1)
        self.event('evaluation_completion_started')
        self.timer = Timer(5400 - self.base['elapsed_seconds'], self.timeout)
        self.timer.daemon = True; self.timer.start()

    def snapshot(self):
        elapsed = monotonic() - self.begin_time
        return dict(pid=os.getpid(), start_utc=self.start_utc, completion_elapsed_seconds=elapsed,
            prior_elapsed_seconds=self.base['elapsed_seconds'], elapsed_seconds=self.base['elapsed_seconds'] + elapsed,
            prior_paid_starts=1897, new_started=self.new_started, started=1897 + self.new_started,
            prior_complete=1896, new_completed=self.new_completed, completed=1896 + self.new_completed,
            prior_charged_incomplete=1, new_failed=self.new_failed, failed=1+self.new_failed,
            teacher_queries=7552+self.new_queries, new_teacher_queries=self.new_queries,
            new_category_starts=dict(self.categories),new_category_completed=dict(self.completed_categories),
            active=self.active, cap_starts=2200,cap_seconds=5400)

    def event(self, kind, **extra):
        # Never replace an existing status file: readers cannot block a rename.
        self.journal.write(json.dumps(dict(event=kind,budget=self.snapshot(),**extra),ensure_ascii=False)+'\n')
        self.journal.flush()

    def check(self):
        assert self.snapshot()['elapsed_seconds'] < 5400, 'cumulative 90-minute cap'

    def teacher_query(self):
        with self.lock:
            self.check(); assert 7552+self.new_queries < 8320
            self.new_queries += 1

    def begin(self, job, category):
        with self.lock:
            self.check(); assert self.active is None and job not in self.seen
            assert self.new_started < 292 and 1897+self.new_started < 2200
            self.new_started += 1; self.categories[category] += 1; self.seen.add(job)
            self.active = dict(id=job,category=category)
            self.event('start',job=job,category=category)

    def end(self, success):
        with self.lock:
            assert self.active is not None
            if success:
                self.new_completed += 1;self.completed_categories[self.active['category']] += 1
            else:
                self.new_failed += 1
            self.event('complete' if success else 'failed',job=self.active['id'],category=self.active['category'])
            self.active = None

    def timeout(self):
        with self.lock:
            if self.finished:return
            write(OUT/'watchdog_stop.json',dict(reason='cumulative_90_minute_cap',budget=self.snapshot()))
            self.journal.flush()
        os._exit(124)

    def finish(self):
        with self.lock:
            self.finished = True;self.timer.cancel();self.event('process_finished');self.journal.close()


class EvaluationModel:
    """Loads a sealed actor only. No optimizer, critic, loss, or update method."""
    def __init__(self, seed, arm, seal):
        path=PARENT/f'models/{seed}/{arm}/checkpoint100.pt'
        assert sha(path)==seal['weights'][f'{seed}/{arm}']['checkpoint_sha256']
        state=torch.load(path,map_location='cpu',weights_only=True)
        assert state['episode']==100 and state['seed']==seed and state['arm']==arm
        assert state['policy_steps']==400
        self.config=state['config'];self.arm=arm
        self.policy=Policy(seed,mode='public_table')
        self.policy.load_state_dict(state['policy']);self.policy.eval();self.policy.requires_grad_(False)
        self.action_rng=torch.Generator().manual_seed(seed+840401)
        assert core.engine.parameter_hash(self.policy)==seal['weights'][f'{seed}/{arm}']['policy_hash']


def expected_jobs():
    jobs=[]
    for kind in ('V','A0','teacher','recent'):jobs.append((f'technical/{kind}','technical'))
    for i in range(32):jobs.append((f'demo/{i}','teacher_demonstrations'))
    for ep in range(1,101):
        for seed in (42,43,44):
            for arm in ('A0','S','V'):jobs.append((f'train/{seed}/{arm}/{ep}','RL_training'))
    for i in range(32):
        for a in ('teacher','recent'):jobs.append((f'validation/{a}/{i}','teacher_and_recent_validation'))
        for seed in (42,43,44):
            for arm in ('A0','S','V','C'):
                for mode,repeat in (('greedy',0),('sample',0),('sample',1)):
                    jobs.append((f'validation/{seed}/{arm}/{mode}/{i}/{repeat}',
                        'BC_validation_greedy_and_two_samples' if arm=='C' else 'RL_validation_greedy_and_two_samples'))
    for i in (0,25,50,75):
        for seed in (42,43,44):
            for arm in ('A0','S','V'):jobs.append((f'train_reuse/{seed}/{arm}/{i}','RL_final_greedy_training_reuse'))
    assert len(jobs)==2188 and len({j for j,c in jobs})==2188
    return jobs


def metadata(job):
    parts=job.split('/')
    if parts[0]=='validation':
        if parts[1] in ('teacher','recent'):
            return dict(arm=parts[1],mode='greedy',index=int(parts[2]))
        return dict(seed=int(parts[1]),arm=parts[2],mode=parts[3],index=int(parts[4]),repeat=int(parts[5]))
    if parts[0]=='train_reuse':return dict(seed=int(parts[1]),arm=parts[2],mode='greedy',index=int(parts[3]))
    if parts[0]=='train':return dict(seed=int(parts[1]),arm=parts[2],episode=int(parts[3]))
    return {}


def load_dataset(path):
    with np.load(path,allow_pickle=False) as z:
        return dict(data={k:torch.from_numpy(z[k]) for k in z.files if k!='target'},
                    target=torch.from_numpy(z['target']))


def main():
    assert sys.argv[1:]==['--execute'] and not OUT.exists(), 'one explicitly authorized evaluation completion only'
    entry=read(PARENT/'entry.json');stop=read(PARENT/'stop.json');seal=read(PARENT/'final_weights_seal.json')
    spec=read(SPEC);assert sha(SPEC)==entry['frozen_spec_sha256']
    for path,h in {**entry['source_bindings'],**entry['runner_bindings']}.items():assert sha(ROOT/path)==h,path
    ledger=[json.loads(s) for s in (PARENT/'executions.jsonl').read_text(encoding='utf-8').splitlines()]
    successful={r['id'] for r in ledger if r['event']=='complete'}
    assert len(successful)==1896 and stop['budget']['started']==1897 and stop['budget']['completed']==1896
    jobs=expected_jobs();assert successful<=set(j for j,c in jobs)
    missing=[(j,c) for j,c in jobs if j not in successful];assert len(missing)==292
    assert dict(Counter(c for j,c in missing))==dict(RL_validation_greedy_and_two_samples=181,
        BC_validation_greedy_and_two_samples=63,teacher_and_recent_validation=12,RL_final_greedy_training_reuse=36)
    assert not any(j.startswith(('train/','demo/','technical/')) for j,c in missing)
    protected={p.relative_to(ROOT).as_posix():sha(p) for p in
        (PARENT/'stop.json',PARENT/'failure.json',PARENT/'executions.jsonl',PARENT/'final_weights_seal.json',
         PARENT/'demonstrations.npz',PARENT/'private_tapes/training.json',PARENT/'private_tapes/validation.json')}
    own={p.relative_to(ROOT).as_posix():sha(p) for p in Path(__file__).parent.glob('*.py')}
    OUT.mkdir(parents=True);budget=Budget(stop)
    try:
        torch.set_num_threads(1)
        write(OUT/'entry.json',dict(authorization='User: evaluation-only292 completion, minimal state I/O fix; cumulative2200 starts/90min, failures charged',
            parent_entry_sha256=sha(PARENT/'entry.json'),frozen_spec_sha256=sha(SPEC),runner_bindings=own,
            predecessor_protected=protected,prior_paid_starts=1897,prior_complete=1896,prior_seconds=911.265,
            new_environment_budget=292,planned_cumulative_starts=2189,maximum_cumulative_starts=2200,
            state_IO_fix='append-only ledger and immutable snapshots; no temp replace or status overwrite; no retry',
            training_updates_allowed=0,new_scenario_generation_allowed=0,criterion_changes=False,
            missing_teacher_state_notice='Previous26 teacher trajectories did not persist per-state input; do not rerun or fabricate3328 rows. Full accuracy remains unknown unless independently recoverable.',
            G8_original=False,G8_claims_closure=True,old_branches_stopped=True))
        write(OUT/'missing_jobs.json',[dict(job=j,category=c) for j,c in missing])
        with (OUT/'entry.json').open('r',encoding='utf-8') as reader:
            budget.event('IO_probe_with_snapshot_reader',snapshot_open=True)
            assert json.load(reader)['training_updates_allowed']==0
        cfg=dict(spec['learning']['PPO'],accounting_horizon_ticks=1966080)
        models={(s,a):EvaluationModel(s,a,seal) for s in (42,43,44) for a in ('A0','S','V','C')}
        train=read(PARENT/'private_tapes/training.json');val=read(PARENT/'private_tapes/validation.json')
        partition=read(PARENT/'partition_check.json')
        def content_hash(t):
            return hashlib.sha256(json.dumps({k:t[k] for k in ('contracts','packets','private_TB_outcomes','horizon_ticks')},sort_keys=True).encode()).hexdigest()
        assert sorted(map(content_hash,train))==partition['content_hashes']['training']
        assert sorted(map(content_hash,val))==partition['content_hashes']['validation']
        rows=[]
        for job,category in jobs:
            if job in successful:
                tr=read(PARENT/'runs'/(job+'.json'))
                rows.append(dict(job=job,category=category,**metadata(job),values=tr['values'],
                                 source=(PARENT/'runs'/(job+'.json')).relative_to(ROOT).as_posix()))
        teacher_tables=[];teacher_targets=[];teacher_indices=[]
        print(json.dumps(dict(stage='eval_completion_started',pid=os.getpid(),budget=budget.snapshot())),flush=True)
        for job,category in missing:
            m=metadata(job);teacher= m.get('arm')=='teacher';kind='teacher' if teacher else 'recent' if m.get('arm')=='recent' else 'student'
            learner=models[m['seed'],m['arm']] if kind=='student' else None
            tape=val[m['index']] if job.startswith('validation/') else train[m['index']]
            greedy=m.get('mode')=='greedy'
            if learner is not None and not greedy:
                token=f"g8-thesis-repr-p1-v1|{m['seed']}|{m['index']}|{m['repeat']}"
                learner.action_rng.manual_seed(int.from_bytes(hashlib.sha256(token.encode('ascii')).digest()[:8],'big')%(2**63-1))
            try:
                budget.begin(job,category)
                sim,records,tr=core.run(tape,learner,kind,budget,cfg,greedy=greedy)
                if learner is not None:
                    assert core.engine.parameter_hash(learner.policy)==seal['weights'][f"{m['seed']}/{m['arm']}"]['policy_hash']
                tr['job']=job;write(OUT/'runs'/(job+'.json'),tr)
                rows.append(dict(job=job,category=category,**m,values=tr['values'],
                                 source=(OUT/'runs'/(job+'.json')).relative_to(ROOT).as_posix()))
                if teacher:
                    teacher_tables.extend(r['table'] for r in records)
                    teacher_targets.extend(r['target'] for r in records);teacher_indices.append(m['index'])
            except BaseException:
                if budget.active is not None:budget.end(False)
                raise
            budget.end(True)
            del sim,records,tr
            if budget.new_completed in (64,128,192,256,292):
                print(json.dumps(dict(stage='evaluation_progress',budget=budget.snapshot())),flush=True)
        assert budget.new_started==budget.new_completed==292 and budget.new_failed==0 and budget.new_queries==768
        assert len(rows)==2188 and len({r['job'] for r in rows})==2188
        write(OUT/'records.json',rows)
        demos=load_dataset(PARENT/'demonstrations.npz')
        available=core.dataset(teacher_tables,teacher_targets)
        assert teacher_indices==[26,27,28,29,30,31] and len(teacher_targets)==768
        with (OUT/'validation_teacher_states_available.npz').open('xb') as f:
            np.savez_compressed(f,**{k:v.numpy() for k,v in available['data'].items()},target=available['target'].numpy())
        fits={}
        for seed in (42,43,44):
            budget.check()
            fits[str(seed)]=dict(demo=core.fit(models[seed,'C'].policy,demos),
                validation_teacher=dict(multiple_accuracy=None,reason='3328 original per-state inputs not persisted',
                                        rows_planned=4096,rows_available=768),
                validation_teacher_available_subset=core.fit(models[seed,'C'].policy,available),
                available_indices=teacher_indices)
        write(OUT/'BC_fit.json',fits)
        from .analysis import analyze
        budget.check();result=analyze(OUT,spec,budget.snapshot());budget.check()
        for (s,a),l in models.items():
            assert core.engine.parameter_hash(l.policy)==seal['weights'][f'{s}/{a}']['policy_hash']
        for path,h in {**entry['source_bindings'],**entry['runner_bindings'],**own,**protected}.items():assert sha(ROOT/path)==h,path
        assert sha(SPEC)==entry['frozen_spec_sha256']
        write(OUT/'stop.json',dict(reason='authorized_292_evaluations_complete',execution_complete=True,
            full32_performance_and_RL_generalization_complete=True,BC_full_validation_fit_unknown=True,
            budget=budget.snapshot(),training_updates=0,weights_unchanged=True,source_and_fixed_data_unchanged=True,
            scientific_decision=result['decision'],G8_original=False,G8_claims_closure=True,old_branches_stopped=True))
        print(json.dumps(dict(stage='finished',decision=result['decision'],budget=budget.snapshot())),flush=True)
    except BaseException as exc:
        write(OUT/'failure.json',dict(error=repr(exc),traceback=traceback.format_exc(),budget=budget.snapshot()))
        if not (OUT/'stop.json').exists():write(OUT/'stop.json',dict(reason='first_technical_error',execution_complete=False,
            budget=budget.snapshot(),error=repr(exc),no_retry=True,training_updates=0,old_branches_stopped=True))
        print(json.dumps(dict(stage='STOP_first_technical_error',error=repr(exc),budget=budget.snapshot())),flush=True)
        raise
    finally:
        budget.finish()


if __name__=='__main__':main()
