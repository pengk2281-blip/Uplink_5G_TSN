"""Forward-only preparation checks; no simulator, random scenario or optimizer."""
from dataclasses import replace
from fractions import Fraction as F
from io import BytesIO
from pathlib import Path
import hashlib
import json
import math
import sys
import time

import numpy as np
import torch

from . import data,learning
from .data import ROOT,SPEC_PATH,spec,ForecastPlanner,registered_arrivals,shared_forecast,next_opportunities
from .analysis import contrast,flow_difference
from .learning import Policy,encode,parameter_sha,ppo_objective,return_targets
from ..thesis_batch_service_v1 import runtime
from ..thesis_batch_service_v1.runtime import Observation,PublicPacket,Sent,Ack,Report,make_config
from ...model.resources import Opportunity

OUT=ROOT/'artifacts/thesis_batch_learning_v1_preparation'
PROTOCOL=ROOT/'docs/THESIS_BATCH_LEARNING_V1_PROTOCOL.md'


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def restore_observation(raw):
    return Observation(raw['tick'],tuple(PublicPacket(**p) for p in raw['packets']),
                       tuple(Sent(**s) for s in raw['sent']),tuple(Ack(**a) for a in raw['acks']),
                       tuple(Report(**r) for r in raw['reports']),
                       tuple(Opportunity(**{**o,'rb_indices':tuple(o['rb_indices'])}) for o in raw['opportunities']))


def run():
    start=time.perf_counter();checks={}
    OUT.mkdir(parents=True,exist_ok=True)
    def check(name,ok,detail=None):
        checks[name]={'pass':bool(ok),'detail':detail}
        if not ok:raise AssertionError(name)
    def forbidden(*args,**kwargs):raise AssertionError('preparation attempted a scenario, simulator or learner')
    # Hard guards make the zero-execution scope executable rather than a promise.
    data.scenario=forbidden
    runtime.BatchSimulator.__init__=forbidden
    learning.Learner.__init__=forbidden
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    cfg=spec();config=make_config(1)
    check('physical_configuration_hash',sha(ROOT/'configs/thesis_batch_service_v1.json')==cfg['base_sha256'])
    old=ROOT/'artifacts/thesis_batch_service_v1/attempt_1_K1_EDF_decisions.json'
    snapshots=json.loads(old.read_text(encoding='utf-8'))
    first=restore_observation(snapshots[0]['observation'])
    actions=runtime.legal_actions(first,config)
    check('original_actions_unchanged',actions==tuple(tuple(a) for a in snapshots[0]['actions']))
    planner=ForecastPlanner(config)
    root=max(planner.scores(first,actions))
    check('public_forecast_preserves_certified_pair_value',root==F(1809,1000),str(root))
    late=next(restore_observation(d['observation']) for d in snapshots
              if any(p['flow_id']=='E1' for p in d['observation']['packets'])
              and d['tick']%30720==config.windows[2].start_tick)
    future=registered_arrivals(late,next_opportunities(late,config)[0].start_tick)
    check('forecast_uses_registered_periodic_only',bool(future) and all(p.flow_id!='E1' and p.generation>late.tick for p in future),
          {'tick':late.tick,'predicted':[(p.packet_id,p.generation) for p in future]})
    # Actual runtime observations must remain free of predicted future packets.
    check('forecast_not_actionable_current_packet',not any(p.packet_id in set(x for a in runtime.legal_actions(late,config) for x in a) for p in future))
    f=shared_forecast(late,config)
    check('shared_forecast_shape_and_bounds',len(f)==8 and 0<=f[6]<=1)
    # Changing caller-inaccessible future randomness is unnecessary: the API has
    # no outcome-table/future-trace parameter, only this immutable observation.
    late_scores=planner.scores(late,runtime.legal_actions(late,config))
    check('forecast_planner_finite',all(isinstance(s,F) and s>=0 for s in late_scores))
    counts=[];initial=[];forward_times=[];pipeline_times=[]
    for arm in cfg['arms']:
        model=Policy(42);before=parameter_sha(model)
        initial.append(before);counts.append(sum(p.numel() for p in model.parameters()))
        for obs in (first,late):
            legal=runtime.legal_actions(obs,config)
            encoded=encode(obs,legal,config,arm)
            check(f'{arm}_{obs.tick}:input_dimensions',encoded[0].shape[1]==17 and encoded[1].shape==(15,)
                  and encoded[2].shape[0]==len(legal))
            with torch.no_grad():
                t=time.perf_counter();logits,value=model(encoded);forward_times.append(time.perf_counter()-t)
            check(f'{arm}_{obs.tick}:forward_finite',logits.shape==(len(legal),)
                  and torch.isfinite(logits).all().item() and torch.isfinite(value).item())
        buffer=BytesIO();torch.save(model.state_dict(),buffer);buffer.seek(0)
        restored=Policy(42);restored.load_state_dict(torch.load(buffer,weights_only=True))
        check(f'{arm}:checkpoint_roundtrip',parameter_sha(restored)==before)
        check(f'{arm}:no_parameter_update',parameter_sha(model)==before)
        for d in snapshots[::16]:
            obs=restore_observation(d['observation'])
            start_pipeline=time.perf_counter()
            legal=runtime.legal_actions(obs,config)
            with torch.no_grad():model(encode(obs,legal,config,arm))
            pipeline_times.append(time.perf_counter()-start_pipeline)
        check(f'{arm}:benchmark_no_parameter_update',parameter_sha(model)==before)
    check('arms_equal_capacity_and_initialization',len(set(counts))==len(set(initial))==1,
          {'parameters_per_model':counts[0],'initial_sha256':initial[0]})
    logits=[torch.tensor([math.log(.75),math.log(.25)],dtype=torch.float64)]
    positive,_=ppo_objective(logits,[math.log(.5)],[0],[1.])
    negative,_=ppo_objective(logits,[math.log(.5)],[0],[-1.])
    check('PPO_positive_advantage_clip',abs(positive.item()+1.2/128)<1e-12)
    check('PPO_negative_advantage_clip',abs(negative.item()-1.5/128)<1e-12)
    check('MC_potential_return_identity',torch.allclose(return_targets([.2,-.1,.7]),torch.tensor([.8,.6,.7],dtype=torch.float64)))
    constant,_=ppo_objective([torch.zeros(2,dtype=torch.float64)]*2,[math.log(.5)]*2,[0,1],[1.,1.])
    check('terminal_return_not_canceled_by_centering',abs(constant.item()+2/128)<1e-12)
    train=set(sum(cfg['datasets']['train_ids_by_seed'].values(),[]));dev=set(cfg['datasets']['development_ids']);confirm=set(cfg['datasets']['confirmation_ids'])
    check('datasets_disjoint_complete',len(train)==48 and len(dev)==8 and len(confirm)==16
          and not(train&dev or train&confirm or dev&confirm))
    b=cfg['budget']
    planned=sum(b[k] for k in ('train','training_greedy_diagnostic','development_models','development_rules','K2_control','confirmation_models','confirmation_rules'))
    check('budget_sum_and_failure_headroom',planned==b['planned_executions']==794 and b['start_cap_including_failures']-planned==6)
    zero=contrast(np.zeros((3,16)))
    check('statistics_zero_gain_rejected',not zero['pointwise_pass'] and not zero['joint_pass'])
    positive=contrast(np.full((3,16),.01),min_effect=.005)
    check('statistics_uniform_positive_passes',positive['pointwise_pass'] and positive['joint_pass'])
    fragile=np.zeros((3,16));fragile[:,0]=.16
    single=contrast(fragile,min_effect=.005)
    check('statistics_single_session_dependence_rejected',single['leave_one_session_min']==0 and not single['pointwise_pass'])
    contrary=contrast(np.repeat(np.array([-.001,.01,.01])[:,None],16,axis=1),min_effect=.005)
    check('statistics_negative_seed_rejected',contrary['effect']>0 and not contrary['all_seeds_nonnegative'] and not contrary['pointwise_pass'])
    harmed=contrast(np.full((3,16),.01),flow_deltas={'B0':-.02})
    check('statistics_flow_harm_rejected',not harmed['flow_protection'] and not harmed['pointwise_pass'])
    check('session_average_not_packet_pooled',abs(np.mean([1/2,9/10])-.7)<1e-12 and abs(.7-10/12)>.1)
    na={'flow':{flow:None for flow in ('A0','A1','B0','B1','E1')}}
    check('zero_event_session_is_NA',flow_difference([na],[na])=={})
    # Hash inherited physical interfaces and immutable scientific evidence.
    original=json.loads((ROOT/'artifacts/thesis_batch_service_v1/attempt_1_freeze.json').read_text(encoding='utf-8'))['old_files_sha256']
    check('old_frozen_inputs_unchanged',all(sha(ROOT.parent/rel)==v for rel,v in original.items()))
    dependencies={str(p.relative_to(ROOT.parent)):sha(p) for p in (
        list((ROOT/'model').glob('*.py'))+list((ROOT/'evaluation').glob('*.py'))+
        list((ROOT/'research/thesis_batch_service_v1').glob('*.py'))+
        [ROOT/'configs/study_profile.json',ROOT/'configs/thesis_batch_service_v1.json'])}
    result={'passed':True,'date':'2026-10-17','checks':checks,
            'source_sha256':{p.name:sha(p) for p in Path(__file__).parent.glob('*.py')},
            'spec_sha256':sha(SPEC_PATH),'protocol_sha256':sha(PROTOCOL),
            'dependencies_sha256':dependencies,'frozen_snapshot_sha256':sha(old),
            'runtime':{'python':sys.version,'torch':torch.__version__,'numpy':np.__version__},
            'environment_starts':0,'scenario_materializations':0,'training_updates':0,
            'confirmation_data_accessed':False,'prepared_execution_authorized':False,
            'wall_seconds':time.perf_counter()-start,
            'forward_only_seconds':{'mean':float(np.mean(forward_times)),'max':max(forward_times)},
            'historical_snapshot_pipeline_seconds':{'n':len(pipeline_times),'mean':float(np.mean(pipeline_times)),
                'p95':float(np.quantile(pipeline_times,.95)),'max':max(pipeline_times)},
            'limitations':['no gradient or optimizer step was executed','no random scenario or real rollout was executed',
                           'forward timing excludes feature building and legal action enumeration; no real-time certification',
                           'first two train-session replays are only a generalization diagnostic']}
    path=OUT/'prepared.json'
    # Preparation may be rerun; retain each immutable receipt and replace pointer.
    receipt=OUT/f'prepared_{time.time_ns()}.json'
    receipt.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    path.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'passed':True,'checks':len(checks),'parameters':counts[0],
                      'environment_starts':0,'training_updates':0,'planned_executions':794,
                      'wall_seconds':result['wall_seconds']},ensure_ascii=False))


if __name__=='__main__':run()
