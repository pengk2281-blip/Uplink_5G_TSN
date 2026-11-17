"""Exercise the repaired controller on frozen public states; no engine or update."""
from copy import deepcopy
from unittest.mock import patch
from collections import Counter
import json
import numpy as np
import torch
from .common import *
from . import runtime
from .learn import algebra_checks
from .audit import audit_trace
from ..g8_rl_public_expansion_v1.model import PublicExpansion
from ..g8_rl_public_expansion_v1.common import request
from ..g8_rl_real_interface_v1.runtime import PublicRequest,validate,accepted
from ..g8_relation_table_v1_2.run import restore
from ...model.config import load_model_config

OLD=BASE/'artifacts/g8_rl_exploratory_learning_v1'


def run(budget):
    model=load_model_config(require_verified_gates=False);counts=Counter();negative={}
    snapshots=[];first=None
    for i in range(32):
        budget.check();tr=load(OLD/'runs/baseline/train'/f'tape{i}.json.gz')
        contexts=[restore(r['observation'],r['context'])[1] for r in tr['actions']]
        for arm in ARMS:
            class FrozenInner:
                def __init__(self,*a,**kw):self.rows=[]
                def select(self,ctx):
                    row=deepcopy(tr['actions'][len(self.rows)])
                    row['actions']=tuple(row['actions']);row['legal']=tuple(row['legal'])
                    self.rows.append(row)
            nets=Networks(42);before=parameter_hash(nets.actor);cbefore=parameter_hash(nets.critic)
            with patch.object(runtime,'BASE_SCHEDULER',FrozenInner):
                c=runtime.Controller(None,model,64*model.ticks_per_ms,nets,arm,True)
                for j,ctx in enumerate(contexts):
                    c.select(ctx);assert c.rows[-1]['action']==tr['actions'][j]['action']
                    counts['controller_calls']+=1
            assert len(c.learning)==12 and before==parameter_hash(nets.actor) and cbefore==parameter_hash(nets.critic)
            replay=dict(tr,actions=c.rows,learning=c.learning,intervention_start=c.start)
            tape=read(OLD/'private_train_tapes.json')[i]
            audit_trace(replay,tape,model,arm)
            for r in c.learning:
                row=c.rows[r['decision']];ev=r['event'];obs,ctx=restore(row['observation'],row['context'])
                assert ev['independent_H_equal'] and ev['candidate_coverage_complete']
                assert np.isfinite(r['x']).all() and np.isfinite(r['state']).all()
                counts['callbacks']+=1;counts['multi_H']+=sum(row['legal'])>1
                counts['single_H']+=sum(row['legal'])==1;counts['idle_selected']+=row['action']=='idle'
                counts['pending']+=bool(ev['pending_ids']);counts['new_arrivals']+=bool(ev['newly_observed']) and row['decision']>c.start
                counts['window_last']+=row['decision']==c.start+11
                counts['idle_legal']+=any(a=='idle' and b for a,b in zip(row['actions'],row['legal']))
                if first is None:first=(tr,c.start)
            snapshots.append(dict(index=i,arm=arm,callbacks=12,initial_greedy_identical=True))
        if (i+1)%8==0:print(dict(phase='interface_integration',baseline_traces=i+1,cumulative_seconds=budget.elapsed()),flush=True)
    tr,start=first;data=request(tr['actions'][start],start,start,64*model.ticks_per_ms)
    data=PublicRequest(json.dumps(data)).data();last=tr['actions'][start+11]['tick']
    def rejects(label,fn):
        try:fn()
        except (AssertionError,ValueError,KeyError):negative[label]=True
        else:raise AssertionError('negative accepted: '+label)
    bad=deepcopy(data);bad['private_future']=[];rejects('private_field',lambda:validate(bad))
    bad=deepcopy(data);bad['history'].append(dict(generation=bad['tick']+1));rejects('future_history',lambda:validate(bad))
    bad=deepcopy(data);bad['legal'][0]=not bad['legal'][0];rejects('forged_H',lambda:PublicExpansion(model).update(bad,last))
    bad=deepcopy(data);bad['actions']=bad['actions'][1:];bad['legal']=bad['legal'][1:]
    rejects('missing_candidate',lambda:PublicExpansion(model).update(bad,last))
    rejects('illegal_action',lambda:accepted(data,'__not_a_public_action__'))
    seed_checks=[]
    for seed in SEEDS:
        nets=Networks(seed)
        for arm in ARMS:
            obs,ctx,view,_,_=PublicExpansion(model).update(data,last)
            x,s=features(obs,ctx,view,data['history'],data['baseline_action'],0,arm)
            p=nets.probabilities(torch.tensor(x),torch.tensor(view.h_mask))
            assert view.actions[int(p.argmax())]==data['baseline_action']
            seed_checks.append(dict(seed=seed,arm=arm,passed=True))
    result=dict(passed=True,counts=dict(counts),negative_tests=negative,seed_checks=seed_checks,
        algebra=algebra_checks(),new_environment_executions=0,optimizer_updates=0,
        snapshot_coverage_gaps=[k for k in ('multi_H','single_H','idle_legal','pending','new_arrivals','window_last') if not counts[k]],
        public_replay_is_not_counterfactual_execution=True,cumulative_seconds=budget.elapsed())
    write(OUT/'integration.json',result);print(dict(INTERFACE_GATE=True,counts=dict(counts)),flush=True)
    return result
