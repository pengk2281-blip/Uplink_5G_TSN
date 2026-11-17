"""One-shot evaluation completion. Timer precedes heavy imports; no training."""
import time
BEGIN = time.perf_counter()
import copy
import hashlib
import json
import os
from pathlib import Path
import re
import traceback
import torch
from ..thesis_bc_rl_vq_controlled_v1 import run as K
from ..thesis_message_service_v1_io_v1.storage import Journal, ProgressView, atomic_json, atomic_bytes

P = K.P
ROOT = Path(__file__).resolve().parents[3]
OLD = ROOT/'r20_6g_tsn/artifacts/thesis_bc_rl_vq_controlled_v1'
ART = ROOT/'r20_6g_tsn/artifacts/thesis_bc_rl_vq_eval_complete_v2'
PREVIOUS = ROOT/'r20_6g_tsn/artifacts/thesis_bc_rl_vq_eval_complete_v1'
PROTOCOL = ROOT/'r20_6g_tsn/docs/THESIS_BC_RL_VQ_EVAL_COMPLETE_V2_PROTOCOL_20261018.md'


def read(p): return json.loads(p.read_text(encoding='utf-8'))
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def blocked(*args, **kwargs): raise RuntimeError('evaluation only: forbidden learning, labels, projection or unregistered input')
class Stop(RuntimeError): pass


class Budget:
    def __init__(self):
        self.initial = read(PREVIOUS/'stop_record.json')['budget']
        self.data = copy.deepcopy(self.initial)
        self.data['run_count'] += 1
        self.current = None
        self.stage = 'freeze'
        self.last = BEGIN
        self.cost = {'new_updates': 0, 'new_optimizer_constructions': 0, 'new_teacher_queries': 0,
                     'new_vq_projections': 0, 'inherited_training_cost': read(OLD/'stop_record.json')['cost']}
        self.journal = Journal(ART/'ledger')
        self.progress = ProgressView(ART)
        if self.journal.latest is not None: raise RuntimeError('existing ledger; no reset/retry')
        self.save('open')

    def elapsed(self): return self.initial['compute_seconds'] + time.perf_counter()-BEGIN

    def save(self, kind='snapshot'):
        self.data['compute_seconds'] = self.elapsed()
        if self.data['completed']+self.data['failed']+int(self.current is not None) != self.data['starts']:
            raise RuntimeError('ledger invariant')
        item = {'budget': copy.deepcopy(self.data), 'active_execution': self.current,
                'stage': self.stage, 'pid': os.getpid(), 'confirmation_unsealed': False}
        self.journal.append(kind, item)
        self.progress.write(item)
        self.last = time.perf_counter()

    def check(self):
        if self.elapsed()-5600.6445133999805 >= 295 or self.elapsed() >= 7195: raise Stop('time cap; 5s commit reserve')
        if time.perf_counter()-self.last >= 15: self.save()

    def node(self, *args, **kwargs): blocked()

    def start(self, name):
        self.check()
        if self.current is not None: raise RuntimeError('unclosed execution')
        if self.data['starts']-self.initial['starts'] >= 101 or self.data['starts'] >= 1100: raise Stop('start cap')
        self.data['starts'] += 1
        self.current = {'name': name, 'start': self.data['starts']}
        self.save('start')

    def finish(self, error=None):
        if self.current is None: return
        self.data['failed' if error else 'completed'] += 1
        self.current = None
        self.save('failed' if error else 'completed')


def freeze(b, records):
    inherited = read(OLD/'freeze.json')
    guard = copy.deepcopy(inherited['guard'])
    exceptions = []
    for name, h in list(guard.items()):
        current = sha(ROOT/name)
        if current == h: continue
        if name != 'goals.md': raise RuntimeError('frozen source changed: '+name)
        raw = (ROOT/name).read_bytes()
        matches = list(re.finditer('(?m)^结果\\r?$'.encode('utf-8'), raw))
        if len(matches) != 1: raise RuntimeError('unexpected goals change')
        pos = matches[0].start()
        if hashlib.sha256(raw[:pos]+raw[pos+6:]).hexdigest() != h: raise RuntimeError('goals has additional changes')
        exceptions.append({'path': name, 'prior_sha256': h, 'current_sha256': current,
                           'change': 'external standalone 结果 insertion only; no file modification by this run'})
        guard[name] = current
    for directory in (OLD, PREVIOUS, Path(__file__).parent.with_name('thesis_bc_rl_vq_eval_complete_v1')):
        for path in directory.rglob('*'):
            if path.is_file() and '__pycache__' not in path.parts:
                guard[path.relative_to(ROOT).as_posix()] = sha(path)
    for path in (Path(__file__), Path(__file__).with_name('__init__.py'), PROTOCOL):
        guard[path.relative_to(ROOT).as_posix()] = sha(path)
    if b.initial['starts'] != 751 or abs(b.initial['compute_seconds']-5606.174934499955) > 1e-8:
        raise RuntimeError('exact inherited budget mismatch')
    if P.REF != inherited['reference']['per_flow'] or P.REF_P != inherited['reference']['P_s']:
        raise RuntimeError('reference changed')
    prior_dev = [r for r in records if r['purpose'] == 'final_dev']
    key = lambda r: (r['method'], r['seed'], r['environment'], r['stream'])
    done = {key(r) for r in prior_dev}
    expected = [tuple(k) for k in inherited['development_keys']]
    if len(records) != 235 or len(prior_dev) != 139 or len(done) != 139 or not done <= set(expected):
        raise RuntimeError('prior completed grid differs')
    if sum(r['purpose'] == 'continue' for r in records) != 96: raise RuntimeError('prior training rows differ')
    missing = [k for k in expected if k not in done]
    fixed = [('BV',67,2005,1),('BV',67,2006,0),('BV',67,2006,1),('BV',67,2007,0),('BV',67,2007,1)]
    fixed += [(m,s,e,q) for m in ('R','RV') for s in K.SEEDS for e in range(2000,2008) for q in (0,1)]
    if missing != fixed or len(missing) != 101: raise RuntimeError('missing grid differs')
    manifest = read(OLD/'stop_record.json')['complete_checkpoint']
    if sha(OLD/manifest['path']) != manifest['sha256']: raise RuntimeError('sealed checkpoint changed')
    doc = {'date': '2026-10-18', 'pid': os.getpid(), 'guard': guard,
           'external_non_scientific_changes': exceptions, 'prior_budget': b.initial,
           'planned_keys': missing, 'reused_development_tasks': 139, 'weight_bundle': manifest,
           'caps': {'new_starts':101,'new_seconds':300,'total_starts':1100,'total_seconds':7200},
           'reference': inherited['reference'], 'comparison_signal': inherited['comparison_signal'],
           'new_updates':0, 'deployment':'original history, categorical tau=1, original evaluation-policy keys',
           'old_gates_and_stops_unchanged': True, 'confirmation_unsealed':False}
    atomic_json(ART/'freeze.json', doc)
    return doc


def run():
    ART.mkdir(exist_ok=False)
    b = Budget()
    frozen = None
    records = []
    status = 'not_started'
    error = None
    changes = []
    try:
        records = [json.loads(x) for x in (OLD/'results.jsonl').read_text(encoding='utf-8').splitlines()]
        frozen = freeze(b, records)
        b.check()
        P.ART = ART
        K.ART = ART
        P.E.BUDGET = b
        torch.set_num_threads(1)
        torch.set_grad_enabled(False)
        torch.optim.Adam = torch.optim.AdamW = torch.optim.SGD = blocked
        torch.Tensor.backward = blocked
        for name in ('new_learner','warm','step_optimizer','continue_update','add_labels','clone','teacher','run','checkpoint'):
            if hasattr(P,name): setattr(P,name,blocked)
        def forbid_projection(fn):
            def wrapped(*args, **kwargs): return blocked(*args, **kwargs)
            wrapped.cache_clear = fn.cache_clear
            return wrapped
        P.V.state_projection = forbid_projection(P.V.state_projection)
        P.V.action_projection = forbid_projection(P.V.action_projection)
        # Interface-only check; no environment or projection is executed.
        P.clear()
        original_input = P.E.input_messages
        def registered_input(namespace, env_id):
            if namespace != 'development' or env_id not in range(2000,2008): blocked()
            return original_input(namespace,env_id)
        P.E.input_messages = registered_input
        state = torch.load(OLD/frozen['weight_bundle']['path'], map_location='cpu', weights_only=True)
        probes = read(OLD/'probes.json')
        model_audit = []
        grouped = {}
        for method,seed,env_id,stream in frozen['planned_keys']:
            grouped.setdefault((method,seed),[]).append((env_id,stream))
        for (method,seed), tasks in grouped.items():
            b.stage = f'evaluate/{method}/{seed}'
            b.check()
            item = state['learners'][f'{method}/{seed}']
            if (item['warm_steps'],item['continue_steps'],item['episodes']) != (256,8,8):
                raise RuntimeError('sealed model cursor differs')
            model = P.F.Policy(seed)
            model.load_state_dict(item['model'])
            model.eval()
            before = P.tensor_sha(model)
            if before != probes[f'{method}/{seed}']['model_sha256']: raise RuntimeError('model hash mismatch')
            for env_id,stream in tasks:
                P.execute(b,records,'final_dev','development',env_id,method,seed,model,stream)
            after = P.tensor_sha(model)
            if after != before: raise RuntimeError('evaluation modified model')
            model_audit.append({'method':method,'seed':seed,'tasks':len(tasks),'sha256':before,'unchanged':True})
            print(json.dumps({'completed_model':f'{method}/{seed}','new_completed':b.data['completed']-b.initial['completed']},ensure_ascii=False),flush=True)
        b.stage = 'unified_analysis'
        b.check()
        atomic_json(ART/'model_audit.json',model_audit)
        atomic_bytes(ART/'unified_results.jsonl', ''.join(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n' for r in records).encode('utf-8'))
        K.analyze(records,probes,b)
        b.check()
        changes = [p for p,h in frozen['guard'].items() if sha(ROOT/p) != h]
        if changes: raise RuntimeError('source changed during evaluation: '+repr(changes))
        status = 'completed_evaluation_only'
    except BaseException as exc:
        b.finish(repr(exc))
        error = repr(exc)
        status = 'stopped_budget' if isinstance(exc,Stop) else 'stopped_error'
        atomic_json(ART/'error.json',{'error':error,'traceback':traceback.format_exc()})
    finally:
        b.stage = status
        b.save('close')
        new_dev = [r for r in records[235:] if r['purpose'] == 'final_dev']
        if frozen is not None:
            changes = [p for p,h in frozen['guard'].items() if sha(ROOT/p) != h]
        elapsed = b.elapsed()
        b.data['compute_seconds'] = elapsed
        result = {'status':status,'error':error,'pid':os.getpid(),'budget':b.data,'cost':b.cost,
                  'new_starts':b.data['starts']-b.initial['starts'],
                  'new_completed':b.data['completed']-b.initial['completed'],
                  'new_failed':b.data['failed']-b.initial['failed'],
                  'new_compute_seconds':elapsed-b.initial['compute_seconds'],
                  'evaluation_completion_total_starts':b.data['starts']-750,
                  'evaluation_completion_total_seconds':elapsed-5600.6445133999805,
                  'new_actual_updates':b.data['training_updates']-b.initial['training_updates'],
                  'new_optimizer_constructions':b.data['optimizer_constructions']-b.initial['optimizer_constructions'],
                  'completed_new_development_tasks':len(new_dev),'remaining_development_tasks':101-len(new_dev),
                  'reused_development_tasks':139,'source_changes_during_run':changes,
                  'external_non_scientific_changes':[] if frozen is None else frozen['external_non_scientific_changes'],
                  'old_gates_and_stops_unchanged':not changes,'confirmation_unsealed':False,
                  'bounds_met':b.data['starts']<=1100 and elapsed<=7200 and b.data['starts']-b.initial['starts']<=101 and elapsed-5600.6445133999805<=300}
        atomic_json(ART/'stop_record.json',result)
        print(json.dumps({'status':status,'starts':b.data['starts'],'minutes':elapsed/60,'error':error}),flush=True)


if __name__ == '__main__': run()
