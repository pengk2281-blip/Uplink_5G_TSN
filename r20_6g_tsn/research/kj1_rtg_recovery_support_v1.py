"""Explicit registered initial-state import; exact same-call feature reuse."""
import copy,time
from collections import Counter
from r20_6g_tsn.research import kj1_td_vq_pair_v1 as P
from r20_6g_tsn.research.kj1_td_vq_runner_v1 import TDRunner,TDSession
from r20_6g_tsn.research.kj1_td_vq_public_v1 import PublicDebtAdapter

class FastAdapter(PublicDebtAdapter):
    def features(self,actions=None):
        actions=tuple(self.menu() if actions is None else actions)
        representatives=[];indices=[];seen={}
        for a in actions:
            # Only RB placement is omitted. Geometry, mode, PID, NDI, UE and
            # kind remain exact. No state can change during this pure query.
            key=(a.kind,a.ue_ids,tuple((k,v) for k,v in a.payload if k!='rb'))
            if key not in seen:seen[key]=len(representatives);representatives.append(a)
            indices.append(seen[key])
        values=super().features(representatives)
        self.debt_cost['logical_feature_rows']+=len(actions)
        self.debt_cost['reused_equal_geometry_rows']+=len(actions)-len(values)
        return tuple(values[i] for i in indices)

class FastSession(TDSession):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        if type(self.runner.public) is PublicDebtAdapter:self.runner.public.__class__=FastAdapter
        if type(self.runner.public) is not FastAdapter:raise ValueError('unbound adapter')

def migrate_initial(state,*,source_identity,target_identity):
    if state['training_identity']!=source_identity:raise ValueError('unregistered initial identity')
    if state['updates'] or state['completed_episode_updates'] or state['started_replays'] or state['update_cursor'] is not None or state['optimizer']['state']:
        raise ValueError('only untouched initial model and Adam permitted')
    mapped=copy.deepcopy(state);mapped['training_identity']=target_identity
    return mapped

def import_train0(folder,receipt,*,learner,guard,protocol):
    folder=folder.resolve();arm=receipt['binding']['arm']
    if arm not in ('no_vq','vq') or folder!=P.OUT/(arm+'_TRAIN0'):raise ValueError('unregistered source arm/path')
    if receipt['binding']['role']!='TRAIN/0' or receipt['tick']!=30873600 or not receipt['loop']['complete']:raise ValueError('complete TRAIN0 required')
    path=folder/receipt['file'];registered=protocol['inputs'].get(path.relative_to(P.ROOT).as_posix())
    if registered!=receipt['sha256'] or P.sha(path)!=registered:raise ValueError('unregistered checkpoint hash')
    source=P.make_learner(protocol,guard,arm=arm,updates=False)
    session,fees=FastSession.restore(folder,receipt,binding=receipt['binding'],learner=source,guard=guard)
    state=source.snapshot()
    if source.parameter_digest()!=receipt['binding']['behavior_policy_digest']:raise ValueError('initial behavior mismatch')
    expected='KJ1_TD_VQ_PAIRED_DEV_E1_20261031/'+arm
    if learner.training_identity!='KJ1_RTG_VQ_PAIRED_DEV_E1_20261101/'+arm:raise ValueError('unregistered target')
    mapped=migrate_initial(state,source_identity=expected,target_identity=learner.training_identity)
    learner.restore_snapshot(mapped)  # Original permission check stays active.
    after=learner.snapshot()
    for k in ('model','optimizer','generator','updates','completed_episode_updates','started_replays','update_cursor'):
        if not P.same_state(state[k],after[k]):raise ValueError('migration changed '+k)
    session.learner=learner
    session.binding=dict(session.binding,training_identity=learner.training_identity)
    return session,fees
