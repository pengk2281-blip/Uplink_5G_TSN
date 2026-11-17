"""Bounded I/O verification and read-only recovery audit. Never runs an environment."""
import time
START = time.perf_counter()  # Imports are charged.
import copy
import ctypes
from ctypes import wintypes
import hashlib
import io
import json
import os
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[3]
ART = ROOT/'r20_6g_tsn/artifacts/thesis_message_service_v1_io_v1'
OLD = ROOT/'r20_6g_tsn/artifacts/thesis_message_service_v1_pilot'
FREEZE = json.loads((ART/'freeze.json').read_text(encoding='utf-8'))
HISTORY = ART/'verification_runs.jsonl'
PRIOR_RUNS = [json.loads(x) for x in HISTORY.read_text(encoding='utf-8').splitlines()] if HISTORY.exists() else []
CHARGED = sum(x['seconds'] for x in PRIOR_RUNS)
CHECKS = []


def check(name, condition):
    if CHARGED+time.perf_counter()-START >= FREEZE['test_compute_cap_seconds']:
        raise RuntimeError('180s cumulative repair-verification cap')
    if not condition:
        raise AssertionError(name)
    CHECKS.append(name)


def must_raise(name, fn, kind):
    try:
        fn()
    except kind:
        check(name, True)
        return
    raise AssertionError(name+' did not reject')


def locked_target(path):
    """Windows sharing lock denies deletion/rename while allowing reads/writes."""
    api = ctypes.WinDLL('kernel32', use_last_error=True)
    api.CreateFileW.argtypes = [wintypes.LPCWSTR,wintypes.DWORD,wintypes.DWORD,
                               ctypes.c_void_p,wintypes.DWORD,wintypes.DWORD,wintypes.HANDLE]
    api.CreateFileW.restype = wintypes.HANDLE
    api.CloseHandle.argtypes = [wintypes.HANDLE]
    handle = api.CreateFileW(str(path),0x80000000,3,None,3,0,None)
    if handle == ctypes.c_void_p(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    class Lock:
        def __enter__(self):
            return handle
        def __exit__(self, *_):
            api.CloseHandle(handle)
    return Lock()


def main():
    import numpy as np
    import torch
    from . import runtime as R
    from .storage import atomic_bytes, atomic_json, Journal
    from ..thesis_message_service_v1_pilot import run as P
    torch.set_num_threads(1)
    source_hashes = FREEZE['guard']
    check('102 original source/evidence hashes unchanged before tests',
          all(hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h for p,h in source_hashes.items()))

    # Any accidental physical execution, backward or Adam update is an immediate test failure.
    def forbidden(*args, **kwargs):
        raise AssertionError('NO environment, replay, backward or optimizer step authorized')
    P.execute = forbidden
    P.update_model = forbidden
    P.Environment = forbidden
    P.input_messages = forbidden
    torch.optim.Adam.step = forbidden
    torch.Tensor.backward = forbidden
    work = ART/f'test_fixture_{len(PRIOR_RUNS)+1:02d}'
    work.mkdir(exist_ok=False)

    target = work/'critical.json'
    atomic_json(target, {'old':True})
    before = target.read_bytes()
    with locked_target(target):
        must_raise('actual Windows rename denial fails critical write closed',
                   lambda:atomic_json(target, {'new':True}), PermissionError)
        check('locked critical record remains byte-identical',target.read_bytes()==before)
    atomic_json(target, {'after_unlock':True})
    check('critical write succeeds after releasing sharing lock',json.loads(target.read_bytes())=={'after_unlock':True})
    attempts = []
    def intermittent(src,dst):
        attempts.append(1)
        if len(attempts)<3:
            raise PermissionError('synthetic sharing collision')
        os.replace(src,dst)
    atomic_bytes(target,b'bounded-retry',replace=intermittent)
    check('retry is bounded and succeeds on third attempt',len(attempts)==3 and target.read_bytes()==b'bounded-retry')
    check('unique temporary files cleaned',not list(work.glob('*.tmp')))

    # These are fake reservations in a test fixture, never project execution starts.
    b = R.Budget(work/'binding',FREEZE['inherited'])
    with locked_target(b.directory/'progress.json'):
        b.start('SYNTHETIC_NO_ENVIRONMENT')
        check('locked progress does not cancel durable reservation',b.current is not None and len(b.progress.failures)==1)
        b.finish('SYNTHETIC_FAILURE')
        check('single failed reservation accounted once',b.data['failed']==2 and b.data['starts']==313)
        old_data = copy.deepcopy(b.data)
        check('duplicate finish is harmless',not b.finish('duplicate') and b.data==old_data)
    reloaded = Journal(b.directory/'ledger')
    check('immutable ledger independently reconstructs counts',reloaded.latest['payload']['budget']==b.data)
    real_append = b.journal.append
    b.journal.append = lambda *a,**k: (_ for _ in ()).throw(PermissionError('synthetic critical disk failure'))
    must_raise('critical ledger error prevents starting work',lambda:b.start('DO_NOT_START'),PermissionError)
    check('critical reservation failure leaves counters unchanged',b.data==old_data and b.current is None)
    b.journal.append = real_append
    b.start('SYNTHETIC_SUCCESS_NO_ENVIRONMENT')
    b.finish()
    check('completed plus failed equals starts after synthetic outcomes',b.data['starts']==b.data['completed']+b.data['failed'])

    old_state = json.loads((OLD/'state.json').read_text(encoding='utf-8'))
    state = P.State(b)
    for field in ('records','updates','reference','reference_name','gate'):
        setattr(state,field,old_state[field])
    state.chosen = old_state['chosen_checkpoints']
    learners = {}
    for arm in P.ARMS:
        for seed in P.SEEDS:
            model = P.Policy(seed)
            path = OLD/'weights'/f'{arm}_{seed}_08.pt'
            weights = torch.load(io.BytesIO(path.read_bytes()),weights_only=True,map_location='cpu')
            check(f'{arm}/{seed}: legacy file contains only model tensors',
                  set(weights)==set(model.state_dict()) and all(isinstance(v,torch.Tensor) for v in weights.values()))
            model.load_state_dict(weights)
            optimizer = torch.optim.Adam(model.parameters(),lr=P.PPO['learning_rate'])
            # Arbitrary explicit test moments: not reconstructed or claimed as the historical Adam.
            for i,p in enumerate(model.parameters()):
                optimizer.state[p] = {'step':torch.tensor(8.),
                    'exp_avg':torch.full_like(p,(i+1)*.001),
                    'exp_avg_sq':torch.full_like(p,(i+1)*.002)}
            update = next(x for x in old_state['updates'] if x['arm']==arm and x['seed']==seed and x['episode']==8)
            learners[f'{arm}/{seed}'] = {'model':model,'optimizer':optimizer,
                'episodes':8,'updates':8,'multipliers':copy.deepcopy(update['multipliers'])}
            check(f'{arm}/{seed}: retained weight matches logged update hash',P.model_sha(model)==update['after_sha256'])
    session = R.Session(P,state,learners,b.directory,source_hashes,origin='synthetic_fixture_not_resumable')
    session.next_task = {'purpose':'development','arm':'history','seed':43,'episode':8,'environment':2002,'stream':0}
    original_art, original_io = P.ART,P.atomic_json
    with session.install():
        receipt = P.checkpoint(learners['history/19']['model'],'history',19,8)
        check('original checkpoint entry routes to full state',Path(receipt['path']).exists())
    check('binding restores original module destination and I/O',P.ART==original_art and P.atomic_json is original_io)
    must_raise('synthetic checkpoint cannot resume a research run by default',
               lambda:R.FullStateStore.read(receipt['path'],source_hashes),RuntimeError)
    full = R.FullStateStore.read(receipt['path'],source_hashes,allow_synthetic_fixture=True)
    check('all nine learners and Adam states stored together',len(full['learners'])==9 and all(len(x['optimizer']['state'])>0 for x in full['learners'].values()))
    check('reference cursor budget and completed evaluations retained',
          full['state']['records']==old_state['records'] and full['budget']==b.data and
          full['cursor']['next_task']==session.next_task and full['cursor']['pending_batch']==[])
    for learner in learners.values():
        for p in learner['model'].parameters():
            with torch.no_grad():
                p.add_(.1)
        for s in learner['optimizer'].state.values():
            s['exp_avg'].zero_()
    must_raise('synthetic restoration requires explicit fixture-only flag',
               lambda:R.FullStateStore.restore_into(full,learners),RuntimeError)
    R.FullStateStore.restore_into(full,learners,allow_synthetic_fixture=True)
    check('all model parameters and Adam hyperparameters/moments restore exactly',
          all(R._tree_equal(x['model'].state_dict(),full['learners'][k]['model']) and
              R._tree_equal(x['optimizer'].state_dict(),full['learners'][k]['optimizer']) for k,x in learners.items()))
    rng = R.rng_state()
    a = (R.random.random(),np.random.rand(),torch.rand(4))
    R.restore_rng(rng)
    c = (R.random.random(),np.random.rand(),torch.rand(4))
    check('Python NumPy Torch random states roundtrip',a[:2]==c[:2] and torch.equal(a[2],c[2]))
    invalid = copy.deepcopy(full)
    invalid['runtime']['torch'] = 'unmatched'
    must_raise('runtime mismatch rejected before restoration',lambda:R.FullStateStore.restore_into(invalid,learners,allow_synthetic_fixture=True),RuntimeError)
    legacy = OLD/'weights/history_19_08.pt'
    must_raise('legacy weights rejected with no optimizer reset fallback',lambda:R.FullStateStore.read(legacy,source_hashes),RuntimeError)
    must_raise('source mismatch rejected',lambda:R.FullStateStore.read(receipt['path'],{},allow_synthetic_fixture=True),RuntimeError)
    orphan = Path(receipt['path']).parent/'orphan.pt'
    orphan.write_bytes(Path(receipt['path']).read_bytes())
    must_raise('uncommitted bundle rejected',lambda:R.FullStateStore.read(orphan,source_hashes),RuntimeError)
    old_commits = session.store.commits.sequence
    true_append = session.store.commits.append
    session.store.commits.append = lambda *a,**k: (_ for _ in ()).throw(PermissionError('synthetic commit failure'))
    must_raise('commit failure does not publish new full checkpoint',lambda:session.save_boundary(session.next_task),PermissionError)
    session.store.commits.append = true_append
    check('last committed full checkpoint remains loadable',session.store.commits.sequence==old_commits and R.FullStateStore.read(receipt['path'],source_hashes,allow_synthetic_fixture=True)['schema']==full['schema'])
    key = 'history/19'
    saved_state = learners[key]['optimizer'].state
    learners[key]['optimizer'].state = {}
    must_raise('missing optimizer moments cannot be checkpointed as complete',lambda:session.save_boundary(session.next_task),RuntimeError)
    learners[key]['optimizer'].state = saved_state

    updates = json.loads((OLD/'updates.json').read_text(encoding='utf-8'))
    check('update logs have scalar diagnostics but no full gradient or Adam arrays',
          len(updates)==18 and all(set(x)==set(updates[0]) for x in updates) and
          not any('optimizer' in x or 'gradients' in x or 'exp_avg' in x for x in updates))
    rows = [json.loads(x) for x in (OLD/'results.jsonl').read_text(encoding='utf-8').splitlines()]
    train = [x for x in rows if x['purpose']=='training']
    estimates = {arm:sum(x['seconds'] for x in train if x['arm']==arm) for arm in P.ARMS}
    model_keys = {f'{a}/{s}' for a in P.ARMS for s in P.SEEDS}
    per_model = {key:{'episodes':8,'actual_steps':8,'direct_exact_Adam_recovery':False,
                      'missing':['exp_avg','exp_avg_sq','full_gradients_or_cached_batches']} for key in sorted(model_keys)}
    audit = {'direct_exact_recovery':False,'model_only_checkpoints':len(list((OLD/'weights').glob('*.pt'))),
        'reason':'No Adam moments/full gradients/batches saved; scalar norms and weight hashes are insufficient.',
        'models':per_model,'replay_not_executed':True,'replay_can_be_exact':'unknown until bitwise checkpoint and update-log matching',
        'minimal_candidate_replay':{'environment_executions':72,'actual_Adam_steps':72,
            'historical_rollout_seconds_only':sum(estimates.values()),'by_arm_seconds':estimates,
            'excludes':'optimizer computation, imports, checkpoint I/O and verification overhead'},
        'remaining_original_tasks':{'training':72,'development8':124,'development16':144,'train_probe':144,'conditional_confirmation':276},
        'without_recovery_total_starts':1072,'with_replay_to_development_gate_total_starts':868,
        'with_replay_and_full_confirmation_total_starts':1144,'excess_over_start_cap':44,
        'with_replay_and_remaining_training_actual_Adam_steps':216,'frozen_actual_Adam_step_cap':144,
        'confirmation_sealed':True,'no_resume_scheduler_executed':True}
    atomic_json(ART/'recovery_audit.json',audit)
    check('all old sources weights logs and stop records unchanged after tests',
          all(hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h for p,h in source_hashes.items()))


if __name__ == '__main__':
    result = {'passed':False,'checks':CHECKS,'environment_starts':0,'optimizer_steps':0,
              'synthetic_fixture_only':True}
    try:
        if CHARGED>=FREEZE['test_compute_cap_seconds']:
            raise RuntimeError('repair-verification cap already spent')
        main()
        result['passed'] = True
    except BaseException as error:
        result['error'] = repr(error)
        raise
    finally:
        result['seconds'] = time.perf_counter()-START
        with HISTORY.open('a',encoding='utf-8') as out:
            out.write(json.dumps(result,ensure_ascii=False)+'\n')
        budget = copy.deepcopy(FREEZE['inherited'])
        budget['compute_seconds'] += CHARGED+result['seconds']
        budget['repair_verification_seconds'] = CHARGED+result['seconds']
        budget['repair_verification_failed_runs'] = sum(not x['passed'] for x in PRIOR_RUNS)+int(not result['passed'])
        final = {'status':'io_repaired_not_resumed' if result['passed'] else 'repair_verification_failed',
                 'budget':budget,'new_environment_starts':0,'new_training_updates':0,
                 'confirmation_unsealed':False,'old_stop_states_unchanged':result['passed'],
                 'verification':result}
        final['repair_source_sha256'] = {p.name:hashlib.sha256(p.read_bytes()).hexdigest()
             for p in Path(__file__).parent.glob('*.py')}
        # Final critical accounting never uses the optional progress pointer.
        tmp = ART/'verification_stop.json.tmp'
        tmp.write_text(json.dumps(final,ensure_ascii=False,indent=2),encoding='utf-8')
        os.replace(tmp,ART/'verification_stop.json')
        print(json.dumps({'status':final['status'],'checks':len(CHECKS),'new_seconds':result['seconds'],
                          'starts':budget['starts'],'cumulative_minutes':budget['compute_seconds']/60},ensure_ascii=False))
