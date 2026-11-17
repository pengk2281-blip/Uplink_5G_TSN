"""Frozen two-trajectory audit followed by eight paired complete timings. No learner."""
import time
PROCESS_START = time.perf_counter()
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import statistics as S
import traceback

from ..thesis_message_service_v1 import engine as E,controls as C,projection as V
from ..thesis_message_service_v1_io_v1.storage import Journal,ProgressView,atomic_json
from .control import choose

ROOT = Path(__file__).resolve().parents[3]
ART = ROOT/'r20_6g_tsn/artifacts/thesis_ue_decomposition_v1'
PRIOR = ROOT/'r20_6g_tsn/artifacts/thesis_message_service_v1_eval_complete_v1'
PROTOCOL = ROOT/'r20_6g_tsn/docs/THESIS_UE_DECOMPOSITION_V1_PROTOCOL_20261018.md'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Stop(RuntimeError):
    pass


class Budget:
    def __init__(self, prior):
        self.data = copy.deepcopy(prior)
        self.initial = copy.deepcopy(prior)
        self.current = None
        self.journal = Journal(ART/'ledger')
        self.progress = ProgressView(ART)
        self.last_save = time.perf_counter()
        self.stage = 'preflight'
        self.save('initial')

    def elapsed(self):
        return self.initial['compute_seconds']+time.perf_counter()-PROCESS_START

    def save(self, kind='snapshot', outcome=None):
        self.data['compute_seconds'] = self.elapsed()
        if self.data['completed']+self.data['failed']+int(self.current is not None)!=self.data['starts']:
            raise RuntimeError('ledger count invariant')
        item = {'budget':copy.deepcopy(self.data),'active_execution':self.current,
                'stage':self.stage,'confirmation_unsealed':False,'outcome':outcome,'pid':os.getpid()}
        self.journal.append(kind,item)
        self.progress.write(item)
        self.last_save = time.perf_counter()

    def check(self):
        if time.perf_counter()-PROCESS_START>=1498 or self.elapsed()>=7198:
            raise Stop('new 1500s or cumulative 7200s cap; two-second reserve')
        if time.perf_counter()-self.last_save>=15:
            self.save()

    def node(self,kind,n=1):
        self.check()
        if kind!='model':
            raise RuntimeError('unexpected non-model computation')
        self.data['model_transitions'] += n
        if self.data['model_transitions']-self.initial['model_transitions']>2_000_000:
            raise Stop('2M new model-transition cap')

    def start(self,name):
        self.check()
        if self.current is not None:
            raise RuntimeError('active execution already exists')
        if self.data['starts']-self.initial['starts']>=18 or self.data['starts']>=1100:
            raise Stop('18 new / 1100 cumulative starts cap')
        self.data['starts'] += 1
        self.current = {'start':self.data['starts'],'name':name}
        self.save('start')

    def finish(self,error=None):
        if self.current is None:
            return
        outcome = {**self.current,'error':error}
        self.data['failed' if error is not None else 'completed'] += 1
        self.current = None
        self.save('finish',outcome)


def clear_caches():
    for fn in (E.knowledge,E.legal_actions,V.state_projection,V.action_projection):
        fn.cache_clear()


def execute(budget,stage,namespace,env_id,method):
    budget.start(f'{stage}/{namespace}/{env_id}/{method}')
    begin = time.perf_counter()
    clear_caches()
    env_seconds = action_seconds = controller_seconds = 0.
    control_times,decisions,actions_total,recomputed,commands = [],0,0,0,0
    max_error = raw_mismatch = compatible_mismatch = 0
    action_hash = hashlib.sha256()
    try:
        t = time.perf_counter()
        messages = E.fixture() if namespace=='technical' else E.input_messages('development',env_id)
        key = E.SPEC['technical']['fixture_key'] if namespace=='technical' else f'development:{env_id}'
        env = E.Environment(messages,key=key)
        env_seconds += time.perf_counter()-t
        while not env.done:
            budget.check()
            obs = env.observation
            t = time.perf_counter()
            actions = E.legal_actions(obs)
            action_seconds += time.perf_counter()-t
            t = time.perf_counter()
            info = None
            if method=='original':
                action = C.completion_marginal(obs,actions)
            else:
                action,info = choose(obs,actions,audit=stage=='audit')
            duration = time.perf_counter()-t
            control_times.append(duration)
            controller_seconds += duration
            actions_total += len(actions)
            if info is not None:
                recomputed += info['recomputed'];commands += info['local_commands']
                if stage=='audit':
                    max_error = max(max_error,info['max_score_error'])
                    raw_mismatch += info['raw_action_mismatch']
                    compatible_mismatch += info['compatible_action_mismatch']
                    info.update(index=obs.index,tick=obs.tick,
                        observation_sha256=hashlib.sha256(repr(obs).encode()).hexdigest(),
                        selected_action=repr(action))
                    with (ART/'equivalence_observations.jsonl').open('a',encoding='utf-8') as out:
                        out.write(json.dumps(info,ensure_ascii=False,allow_nan=False)+'\n')
                    if not info['equivalence_passed']:
                        raise RuntimeError('score/action equivalence failed: '+repr({k:v for k,v in info.items() if k!='score_rows'}))
            action_hash.update(repr((obs.index,action)).encode())
            t = time.perf_counter()
            env.step(action)
            env_seconds += time.perf_counter()-t
            decisions += 1
        metrics = env.metrics()
        event_hash = hashlib.sha256(repr(env.log).encode()).hexdigest()
        seconds = time.perf_counter()-begin
        times = sorted(control_times)
        row = {'stage':stage,'namespace':namespace,'environment':env_id,'method':method,
            'seconds':seconds,'controller_seconds':controller_seconds,'action_generation_seconds':action_seconds,
            'environment_seconds':env_seconds,'other_seconds':seconds-controller_seconds-action_seconds-env_seconds,
            'controller_per_decision_p50':S.median(times),'controller_per_decision_p95':times[math.ceil(.95*len(times))-1],
            'controller_per_decision_max':max(times),'decisions':decisions,'candidate_actions_total':actions_total,
            'recomputed_actions':recomputed,'local_commands':commands,'max_score_error':max_error,
            'raw_action_mismatches':raw_mismatch,'compatible_action_mismatches':compatible_mismatch,
            'action_sha256':action_hash.hexdigest(),'event_sha256':event_hash,'metrics':metrics}
        with (ART/'results.jsonl').open('a',encoding='utf-8') as out:
            out.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')
        budget.finish()
        return row
    except BaseException as error:
        budget.finish(repr(error))
        raise


def summarize(rows, reference):
    pairs = []
    for env_id in range(2000,2008):
        matches = {r['method']:r for r in rows if r['stage']=='timing' and r['environment']==env_id}
        if set(matches)!={'original','decomposed'}:
            continue
        a,b = matches['original'],matches['decomposed']
        pairs.append({'environment':env_id,'original_seconds':a['seconds'],'decomposed_seconds':b['seconds'],
            'total_speedup':a['seconds']/b['seconds'],'controller_speedup':a['controller_seconds']/b['controller_seconds'],
            'action_hash_equal':a['action_sha256']==b['action_sha256'],
            'event_hash_equal':a['event_sha256']==b['event_sha256'],'metrics_equal':a['metrics']==b['metrics']})
    aggregates = {}
    for method in ('original','decomposed'):
        rs = [r for r in rows if r['stage']=='timing' and r['method']==method]
        if not rs:
            continue
        perflow = {f:S.mean(v) if (v:=[r['metrics']['per_flow'][f] for r in rs if r['metrics']['per_flow'][f] is not None]) else None for f in E.flow_ids()}
        ps = S.mean(r['metrics']['P_s'] for r in rs)
        aggregates[method] = {'count':len(rs),'P_s':ps,'per_flow':perflow,
            'failed_flows':[f for f,v in perflow.items() if v is None or v<reference['per_flow'][f]-.01],
            'overall_boundary_pass':ps>=reference['P_s']-.005,
            'mean_seconds':S.mean(r['seconds'] for r in rs),
            'mean_controller_seconds':S.mean(r['controller_seconds'] for r in rs),
            'mean_action_generation_seconds':S.mean(r['action_generation_seconds'] for r in rs),
            'mean_environment_seconds':S.mean(r['environment_seconds'] for r in rs),
            'controller_per_decision_max':max(r['controller_per_decision_max'] for r in rs)}
    complete = len(pairs)==8
    a,b = aggregates.get('original'),aggregates.get('decomposed')
    speed = a['mean_seconds']/b['mean_seconds'] if a and b else None
    control_speed = a['mean_controller_seconds']/b['mean_controller_seconds'] if a and b else None
    return {'pairs':pairs,'aggregates':aggregates,'timing_complete':complete,
        'total_ratio':speed,'controller_ratio':control_speed,
        'median_paired_speedup':S.median(x['total_speedup'] for x in pairs) if pairs else None,
        'clear_acceleration':bool(complete and speed>=2 and control_speed>=2 and all(x['total_speedup']>1 for x in pairs)),
        'scope':'same eight development environments, one alternating-order pair each; no hardware/real-time generalization'}


def main():
    ART.mkdir(exist_ok=False)
    prior = json.loads((PRIOR/'stop_record.json').read_text(encoding='utf-8'))['budget']
    budget = None
    rows,guard = [],{}
    status,error = 'preflight_failed',None
    try:
        old = json.loads((PRIOR/'execution_freeze.json').read_text(encoding='utf-8'))
        guard = dict(old['guard'])
        for p in PRIOR.rglob('*'):
            if p.is_file() and '__pycache__' not in p.parts:
                guard[p.relative_to(ROOT).as_posix()] = digest(p)
        for p in Path(__file__).parent.glob('*.py'):
            guard[p.relative_to(ROOT).as_posix()] = digest(p)
        guard[PROTOCOL.relative_to(ROOT).as_posix()] = digest(PROTOCOL)
        if any(digest(ROOT/p)!=h for p,h in guard.items()):
            raise RuntimeError('frozen source/evidence mismatch')
        if prior['starts']!=436 or abs(prior['compute_seconds']-2760.9021136999945)>1e-6:
            raise RuntimeError('inherited budget mismatch')
        raw = json.loads((PRIOR/'state.json').read_text(encoding='utf-8'))
        reference = raw['reference']
        original_records = {r['environment']:r for r in raw['records'] if r['purpose']=='reference_development' and r['control']=='completion_marginal'}
        if len(original_records)!=8:
            raise RuntimeError('frozen original development grid incomplete')
        atomic_json(ART/'freeze.json',{'date':'2026-10-18','pid':os.getpid(),'guard':guard,'inherited_budget':prior,
            'new_limits':{'starts':18,'seconds':1500,'model_transitions':2_000_000},
            'cumulative_limits':{'starts':1100,'seconds':7200},
            'audit_inputs':['technical fixture','development:2000'],
            'timing_inputs':list(range(2000,2008)),'methods':['original','decomposed'],
            'reference':reference,'protocol':str(PROTOCOL),'confirmation_unsealed':False,
            'training_or_BC_or_optimizer':False})
        budget = Budget(prior);E.BUDGET = budget
        print(json.dumps({'pid':os.getpid(),'planned_starts':18,'new_minutes_cap':25,'inherited_minutes':prior['compute_seconds']/60}),flush=True)
        budget.stage = 'equivalence_audit'
        for namespace,env_id in (('technical',None),('development',2000)):
            row = execute(budget,'audit',namespace,env_id,'decomposed')
            rows.append(row)
            print(json.dumps({'stage':'audit','input':namespace,'decisions':row['decisions'],
                'max_error':row['max_score_error'],'raw_action_mismatches':row['raw_action_mismatches'],
                'compatible_action_mismatches':row['compatible_action_mismatches'],'minutes':budget.elapsed()/60}),flush=True)
        atomic_json(ART/'equivalence_gate.json',{'passed':True,'trajectories':len(rows),
            'decisions':sum(r['decisions'] for r in rows),'max_error':max(r['max_score_error'] for r in rows),
            'raw_action_mismatches':sum(r['raw_action_mismatches'] for r in rows),'compatible_action_mismatches':0})
        budget.stage = 'paired_complete_timing'
        for env_id in range(2000,2008):
            order = ('original','decomposed') if env_id%2==0 else ('decomposed','original')
            pair = {}
            for method in order:
                row = execute(budget,'timing','development',env_id,method)
                rows.append(row);pair[method] = row
                if method=='original':
                    frozen = original_records[env_id]
                    if any(row['metrics'][k]!=frozen[k] for k in row['metrics']):
                        raise RuntimeError('original reproduction differs from frozen development metrics')
            a,b = pair['original'],pair['decomposed']
            if a['action_sha256']!=b['action_sha256'] or a['event_sha256']!=b['event_sha256'] or a['metrics']!=b['metrics']:
                raise RuntimeError('paired action/event/metric mismatch')
            print(json.dumps({'stage':'timing_pair','environment':env_id,
                'original_seconds':a['seconds'],'decomposed_seconds':b['seconds'],
                'speedup':a['seconds']/b['seconds'],'minutes':budget.elapsed()/60}),flush=True)
        status = 'completed_no_learning_confirmation_sealed'
    except Stop as ex:
        status,error = 'budget_stopped',str(ex)
    except BaseException as ex:
        status,error = 'verification_failed',repr(ex)
        traceback.print_exc()
    finally:
        if budget is not None:
            if budget.current is not None:
                budget.finish(error or 'interrupted')
            budget.save()
            data = copy.deepcopy(budget.data)
        else:
            data = copy.deepcopy(prior)
            data['compute_seconds'] += time.perf_counter()-PROCESS_START
        changed = [p for p,h in guard.items() if digest(ROOT/p)!=h]
        if changed:
            status,error = 'source_guard_failed',str(changed)
        if 'reference' in locals():
            atomic_json(ART/'analysis.json',summarize(rows,reference))
        stop = {'date':'2026-10-18','status':status,'error':error,'budget':data,
            'new_starts':data['starts']-prior['starts'],'new_completed':data['completed']-prior['completed'],
            'new_failed':data['failed']-prior['failed'],'new_training_steps':0,'new_optimizer_constructions':0,
            'confirmation_unsealed':False,'source_changes':changed,'completed_records':len(rows),
            'original_16_episode_gate':'not_evaluated','progress_write_failures':len(budget.progress.failures) if budget else 0}
        if budget is not None:
            budget.save();stop['budget'] = copy.deepcopy(budget.data)
        atomic_json(ART/'stop_record.json',stop)
        print(json.dumps({'status':status,'new_starts':stop['new_starts'],'minutes':stop['budget']['compute_seconds']/60,'error':error},ensure_ascii=False),flush=True)


if __name__=='__main__':
    main()
