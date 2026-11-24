"""Pre-generated training/calibration separate from frozen evaluation suite."""
from dataclasses import asdict
import json
from pathlib import Path
import random
from ..model.config import load_model_config
from ..model.traffic import PacketSpec
from ..rl.interfaces import load_rl_config
from ..scenarios.scenario_trace import Scenario
from ..verification.stage7_integrity import ROOT,WORKSPACE,sha,write

PACK=WORKSPACE/'artifacts/stage8'
CONFIG=WORKSPACE/'configs/stage8_vq.json'
DATA=PACK/'training/dataset.json'
CALIBRATION=PACK/'calibration/dataset.json'


def dataset(seed,episodes,prefix):
    c=load_model_config();rng=random.Random(seed);records=[]
    for i in range(episodes):
        phase=768 if i%6==2 else 0
        specs=[PacketSpec(f'{prefix}{i}:p{j}',j*c.traffic_period_ticks+phase,c.deadline_ticks,20,'main','ue0') for j in range(4)]
        if i%4!=0:
            # 1 ms and 2 ms competitors, only before the final main release.
            for j in range(3):
                specs.append(PacketSpec(f'{prefix}{i}:z{j}',j*c.traffic_period_ticks+phase,
                    c.deadline_ticks*(1 if i%4==1 else 2),20,'competing','ue1'))
        outcomes={p.packet_id:[rng.random()>=.1 for _ in range(2)] for p in specs}
        records.append({'name':prefix+str(i),'scope':'registered training counterexamples, not modified study_profile',
            'packets':[asdict(p) for p in specs],'outcomes':outcomes})
    return {'profile_sha256':c.profile_sha256,'seed':seed,'episodes':records,
            'evaluation_trace_used':False,'sampling':'packet_attempt_iid_p0.1_before_policy'}


def scenarios(path):
    data=json.loads(Path(path).read_text(encoding='utf-8'))
    return tuple(Scenario(i['name'],i['scope'],tuple(PacketSpec(**p) for p in i['packets']),
        tuple((pid,tuple(seq)) for pid,seq in sorted(i['outcomes'].items()))) for i in data['episodes'])


def create():
    recipe={'id':'G8-VQ-PROBE-v1','route':'existing_predictive_service_plus_explicit_candidate_proxy_debt',
        'variants':['A','A_pad','B','C','C_calibrated'],'training_seeds':[42,7,19],
        'epsilon':'0.1','update_weight':'1','service_coefficient':'1','initial_debt':'0',
        'penalty_coefficient':'1','calibrated_confidence':'loaded_from_independent_calibration',
        'training_episodes':24,'expected_UL_steps_per_episode':26,'sanity_episodes':2,
        'training_trace_seed':314159,'calibration_trace_seed':271828,'calibration_episodes':6,
        'numerical_configuration':load_rl_config(),'evaluation_suite':'configs/stage7_experiment.json',
        'evaluation_suite_sha256':sha(WORKSPACE/'configs/stage7_experiment.json'),
        'evaluation_trace_sha256':sha(WORKSPACE/'scenarios/stage7_evaluation.json'),
        'sensitivity':{'weight':['0.5','1','2'],'service_coefficient':['0.5','1','2'],'initial':['0','1'],
            'penalty_coefficient':['0','0.5','1','2'],'training_seed':42},
        'new_parameter_sources':'research assumptions; mathematical intent registered in STAGE8_VIRTUAL_QUEUE_DESIGN.md',
        'success_rule':'technical correctness is insufficient; original G8 also requires stable, attributable research increment',
        'official_or_6G_parameter_claim':False}
    for path,value in ((CONFIG,recipe),(DATA,dataset(314159,24,'g8train')),(CALIBRATION,dataset(271828,6,'g8cal'))):
        if path.exists() and json.loads(path.read_text(encoding='utf-8'))!=value:
            raise ValueError('protocol/dataset revision must be explicit')
        if not path.exists():write(path,value)
    write(PACK/'precommit.json',{'config_sha256':sha(CONFIG),'training_data_sha256':sha(DATA),
        'calibration_data_sha256':sha(CALIBRATION),'evaluation_sha256':recipe['evaluation_trace_sha256'],
        'chosen_before_training_results':True,'evaluation_results_used_to_choose_parameters':False})


def settings():
    result=json.loads(CONFIG.read_text(encoding='utf-8'))
    if result['numerical_configuration']!=load_rl_config():raise ValueError('pure PPO contract changed')
    pre=json.loads((PACK/'precommit.json').read_text(encoding='utf-8'))
    if sha(CONFIG)!=pre['config_sha256'] or sha(DATA)!=pre['training_data_sha256'] or sha(CALIBRATION)!=pre['calibration_data_sha256']:
        raise ValueError('precommitted Stage8 inputs changed')
    result['calibrated_confidence']=json.loads((PACK/'calibration/review.json').read_text(encoding='utf-8'))['confidence']
    return result


def runtime_bindings():
    from rl_training.train_ppo import bindings
    old=bindings(DATA)
    paths=['r20_6g_tsn/mechanisms/virtual_service.py','r20_6g_tsn/mechanisms/vq_environment.py',
        'r20_6g_tsn/experiments/stage8_protocol.py','rl_training/stage8_vq_runtime.py',
        'rl_training/train_stage8.py']
    old.update(stage8_config_sha256=sha(CONFIG),calibration_sha256=sha(PACK/'calibration/review.json'),
        stage8_runtime_hashes={p:sha(ROOT/p) for p in paths})
    return old


if __name__=='__main__':create()
