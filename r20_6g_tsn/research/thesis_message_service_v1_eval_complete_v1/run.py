"""No optimizer, training, replay, checkpoint selection or confirmation execution."""
import time
PROCESS_START = time.perf_counter()
import copy
import hashlib
import io
import json
import os
from pathlib import Path
import traceback

import torch

from ..thesis_message_service_v1_pilot import run as P
from ..thesis_message_service_v1_io_v1.runtime import Budget, BudgetStop
from ..thesis_message_service_v1_io_v1.storage import atomic_json

ROOT = Path(__file__).resolve().parents[3]
OLD = ROOT/'r20_6g_tsn/artifacts/thesis_message_service_v1_pilot'
IO = ROOT/'r20_6g_tsn/artifacts/thesis_message_service_v1_io_v1'
ART = ROOT/'r20_6g_tsn/artifacts/thesis_message_service_v1_eval_complete_v1'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def key(row):
    return (row['arm'],row['seed'],row['environment'],row['stream'])


def forbidden(*args, **kwargs):
    raise RuntimeError('evaluation-only: optimizer/training/checkpoint/confirmation forbidden')


def main():
    ART.mkdir(exist_ok=False)
    prior = json.loads((IO/'verification_stop.json').read_text(encoding='utf-8'))['budget']
    budget = state = None
    status,error = 'preflight_failed',None
    pending,finished,guard = [],[],{}
    try:
        torch.set_num_threads(1)
        torch.set_grad_enabled(False)
        for name in ('Adam','AdamW','SGD'):
            setattr(torch.optim,name,forbidden)
        torch.Tensor.backward = forbidden
        P.update_model = P.run = P.main = P.checkpoint = forbidden
        freeze = json.loads((IO/'freeze.json').read_text(encoding='utf-8'))
        guard = copy.deepcopy(freeze['guard'])
        for p in IO.rglob('*'):
            if p.is_file() and '__pycache__' not in p.parts:
                guard[p.relative_to(ROOT).as_posix()] = sha(p)
        for p in (ROOT/'r20_6g_tsn/research/thesis_message_service_v1_io_v1').glob('*.py'):
            guard[p.relative_to(ROOT).as_posix()] = sha(p)
        source_hashes = {p.relative_to(ROOT).as_posix():sha(p) for p in Path(__file__).parent.glob('*.py')}
        guard.update(source_hashes)
        if any(sha(ROOT/p)!=h for p,h in guard.items()):
            raise RuntimeError('frozen evidence/source mismatch')
        if prior['starts']!=312 or abs(prior['compute_seconds']-2244.146131799993)>1e-6:
            raise RuntimeError('inherited audited budget mismatch')
        raw = json.loads((OLD/'state.json').read_text(encoding='utf-8'))
        prior_rows = [json.loads(x) for x in (OLD/'results.jsonl').read_text(encoding='utf-8').splitlines()]
        if raw['records'] != prior_rows or len(prior_rows)!=276:
            raise RuntimeError('inherited completed-row mismatch')
        existing = [r for r in prior_rows if r['purpose']=='development' and r['episode']==8]
        all_keys = [(a,s,e,q) for a in P.ARMS for s in P.SEEDS for e in range(2000,2008) for q in range(2)]
        existing_keys = [key(r) for r in existing]
        if len(existing_keys)!=20 or len(set(existing_keys))!=20 or not set(existing_keys)<=set(all_keys):
            raise RuntimeError('existing development keys differ from frozen 20/144')
        pending = [k for k in all_keys if k not in existing_keys]
        if len(pending)!=124:
            raise RuntimeError('missing-task count is not 124')
        expected = {(x['arm'],x['seed']):x['after_sha256'] for x in raw['updates'] if x['episode']==8}
        models,weight_hashes = {},{}
        for arm in P.ARMS:
            for seed in P.SEEDS:
                path = OLD/'weights'/f'{arm}_{seed}_08.pt'
                model = P.Policy(seed)
                model.load_state_dict(torch.load(io.BytesIO(path.read_bytes()),weights_only=True,map_location='cpu'))
                if P.model_sha(model)!=expected[(arm,seed)]:
                    raise RuntimeError('checkpoint model/update hash mismatch')
                models[(arm,seed)] = model
                weight_hashes[path.relative_to(ROOT).as_posix()] = sha(path)
        atomic_json(ART/'execution_freeze.json',{'date':'2026-10-18','pid':os.getpid(),
            'scope':'only 124 missing CP8 development keys; fixed sampling; no training/replay/optimizer/confirmation',
            'inherited_budget':prior,'guard':guard,'source_hashes':source_hashes,'weight_sha256':weight_hashes,
            'existing_keys':existing_keys,'planned_keys':pending,
            'caps':{'total_starts':1100,'total_seconds':7200,'new_starts':124,'new_training_steps':0},
            'evaluation':'original fixed two quantile streams, same input/radio domains and metrics',
            'analysis':'per-seed/arm, ten-flow margins, paired differences and leave-one-environment-out; descriptive development only',
            'formal_gate_at16_unchanged':True,'confirmation_unsealed':False,
            'stop':'any error, unexpected key, source/weight change, new-start cap or cumulative cap; no automatic retry'})
        budget = Budget(ART,prior)
        budget.begin = PROCESS_START  # Include imports, preflight and model loading.
        budget.stage = 'development8_evaluation_completion'
        budget.save()
        P.ART,P.atomic_json,P.E.BUDGET = ART,atomic_json,budget
        state = P.State(budget)
        state.records = copy.deepcopy(prior_rows)
        state.updates = copy.deepcopy(raw['updates'])
        for name in ('reference','reference_name','gate'):
            setattr(state,name,copy.deepcopy(raw[name]))
        state.chosen = copy.deepcopy(raw['chosen_checkpoints'])
        state.save()
        original_inputs = P.input_messages
        def development_inputs(namespace,env_id):
            if namespace!='development' or not 2000<=env_id<=2007:
                raise RuntimeError('only frozen development input permitted')
            return original_inputs(namespace,env_id)
        P.input_messages = development_inputs
        print(json.dumps({'pid':os.getpid(),'planned_missing':len(pending),'starts':prior['starts'],
                          'inherited_minutes':prior['compute_seconds']/60}),flush=True)
        for arm,seed,env_id,stream in pending:
            if budget.data['starts']-prior['starts']>=124:
                raise BudgetStop('124 new-start ceiling')
            row,traj,signals = P.execute(state,'development','development',env_id,arm,seed,8,stream,
                                         model=models[(arm,seed)],collect=False)
            if key(row)!=(arm,seed,env_id,stream) or traj:
                raise RuntimeError('unexpected evaluation output/trajectory collection')
            finished.append(key(row))
            state.save()
            if stream==1 and env_id==2007:
                print(json.dumps({'completed_model':f'{arm}/{seed}','new_completed':len(finished),
                                  'starts':budget.data['starts'],'minutes':budget.elapsed()/60}),flush=True)
        all_dev = [r for r in state.records if r['purpose']=='development' and r['episode']==8]
        if len(all_dev)!=144 or set(map(key,all_dev))!=set(all_keys):
            raise RuntimeError('completed development grid mismatch')
        if budget.data['training_updates']!=72 or budget.data['optimizer_constructions']!=9:
            raise RuntimeError('training/optimizer counters changed')
        if any(P.model_sha(models[k])!=expected[k] for k in models):
            raise RuntimeError('model parameters changed during evaluation')
        status = 'evaluation_completion_finished_confirmation_sealed'
    except BudgetStop as ex:
        status,error = 'budget_stopped',str(ex)
    except BaseException as ex:
        error = type(ex).__name__+': '+str(ex)
        status = 'evaluation_failed'
        traceback.print_exc()
    finally:
        if budget is not None:
            if budget.current is not None:
                budget.finish(error or 'interrupted before outcome')
            if state is not None:
                state.save()
            budget.save()
            data = copy.deepcopy(budget.data)
        else:
            data = copy.deepcopy(prior)
            data['compute_seconds'] += time.perf_counter()-PROCESS_START
        changed = [p for p,h in guard.items() if sha(ROOT/p)!=h]
        if changed:
            status,error = 'source_guard_failed',str(changed)
        stop = {'date':'2026-10-18','status':status,'error':error,'pid':os.getpid(),'budget':data,
            'new_starts':data['starts']-prior['starts'],'new_completed':len(finished),
            'new_failed':data['failed']-prior['failed'],'remaining_keys':[k for k in pending if k not in finished],
            'source_changes':changed,'new_training_updates':0,'new_optimizer_constructions':0,
            'formal_development_gate_at16':'not_evaluated','confirmation_unsealed':False,
            'original_stop_states_unchanged':not changed}
        atomic_json(ART/'stop_record.json',stop)
        if state is not None:
            try:
                from .analyze import summarize
                summarize(ART)
            except BaseException as ex:
                atomic_json(ART/'analysis_error.json',{'error':repr(ex)})
                stop['analysis_error'] = repr(ex)
        if budget is not None:
            budget.save()
            stop['budget'] = copy.deepcopy(budget.data)
        else:
            stop['budget']['compute_seconds'] = prior['compute_seconds']+time.perf_counter()-PROCESS_START
        atomic_json(ART/'stop_record.json',stop)
        print(json.dumps({'status':status,'starts':stop['budget']['starts'],
                          'minutes':stop['budget']['compute_seconds']/60,'new_completed':len(finished)},ensure_ascii=False),flush=True)


if __name__=='__main__':
    main()
