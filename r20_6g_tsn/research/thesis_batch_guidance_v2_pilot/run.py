"""One-shot authorized frozen trial. Hard stops; no resume/retry or variants."""
import time
PROCESS_START = time.monotonic()
from dataclasses import asdict
from fractions import Fraction as F
from io import BytesIO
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

from .data import CONFIG,spec,ids,digest,uniform,policy_uniform,Scenarios
from .learning import Learner,Trajectory,ppo_terms
from .analysis import key,clusters,mean,quality,contrast,stage,FLOW_IDS
from ..thesis_batch_guidance_v2.runtime import (ROOT,make_config,legal_actions,ServiceVQ,
    BatchSimulator,BatchEnvironment,Observation,PublicPacket,Sent,Ack,Report,terminal_reward)
from ..thesis_batch_guidance_v2.interfaces import (Policy,features,policy_action,parameter_sha,
                                                  terminal_signals,multiplier_step)
from ..thesis_batch_guidance_v2.controls import rule,sample
from ...model.resources import Opportunity

OUT = ROOT/'artifacts/thesis_batch_guidance_v2_pilot'
PREP = ROOT/'artifacts/thesis_batch_guidance_v2_pilot_preparation/freeze.json'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def portable(value):
    if isinstance(value,F):
        return str(value)
    if hasattr(value,'__dataclass_fields__'):
        return portable(asdict(value))
    if isinstance(value,dict):
        return {str(k):portable(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):
        return [portable(v) for v in value]
    if isinstance(value,np.generic):
        return value.item()
    return value


def write(path,value):
    path = Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x',encoding='utf-8') as stream:
        json.dump(portable(value),stream,ensure_ascii=False,allow_nan=False,separators=(',',':'))


class Budget:
    def __init__(self):
        OUT.mkdir(parents=True,exist_ok=False)
        self.started,self.completed = 54,53
        self.updates,self.optimizer_constructions,self.failed_new = 0,0,0
        self.active,self.constructed,self.physical_complete = None,False,False
        self.ledger = (OUT/'executions.jsonl').open('x',encoding='utf-8',buffering=1)
        self.timer = Timer(max(.001,7200-self.elapsed()),self.timeout)
        self.timer.daemon = True
        self.timer.start()
        self.persist()

    def elapsed(self):
        return 40+time.monotonic()-PROCESS_START

    def state(self):
        return {'pid':os.getpid(),'started':self.started,'physical_completed':self.completed,
                'new_started':self.started-54,'new_physical_completed':self.completed-53,
                'prior_expected_rejections':1,'new_job_errors':self.failed_new,
                'optimizer_updates':self.updates,'optimizer_constructions':self.optimizer_constructions,
                'elapsed_seconds_including_prior40':self.elapsed(),'cap_starts':1500,'cap_seconds':7200,
                'active':self.active,'active_physically_complete':self.physical_complete}

    def persist(self):
        path = OUT/'budget.json'
        temporary = OUT/f'budget.{os.getpid()}.tmp'
        temporary.write_text(json.dumps(self.state(),ensure_ascii=False,allow_nan=False),encoding='utf-8')
        os.replace(temporary,path)

    def timeout(self):
        try:
            write(OUT/'watchdog_stop.json',{'reason':'cumulative 7200-second hard stop','budget':self.state()})
        finally:
            os._exit(124)

    def check(self):
        if self.elapsed() >= 7200:
            raise RuntimeError('cumulative elapsed cap')

    def begin(self,name):
        self.check()
        if self.started >= 1500:
            raise RuntimeError('cumulative 1500-start cap')
        if self.active is not None:
            raise RuntimeError('previous job not closed')
        self.started += 1
        self.active,self.constructed,self.physical_complete = name,False,False
        legal_actions.cache_clear()
        self.persist()
        self.ledger.write(json.dumps({'event':'begin',**self.state()},ensure_ascii=False)+'\n')

    def factory(self,config,outcomes,policy):
        self.check()
        if self.active is None or self.constructed:
            raise RuntimeError('one charged construction per job')
        self.constructed = True
        return BatchSimulator(config,outcomes,policy)

    def complete(self):
        self.check()
        if not self.constructed or self.physical_complete:
            raise RuntimeError('physical completion accounting')
        self.completed += 1
        self.physical_complete = True
        self.ledger.write(json.dumps({'event':'physical_complete',**self.state()},ensure_ascii=False)+'\n')
        self.persist()

    def end(self):
        if not self.physical_complete:
            raise RuntimeError('cannot close incomplete job')
        self.ledger.write(json.dumps({'event':'job_end',**self.state()},ensure_ascii=False)+'\n')
        self.active = None
        self.persist()

    def check_update(self):
        self.check()
        if self.updates >= 1152:
            raise RuntimeError('actual update cap')

    def note_update(self):
        self.updates += 1
        self.persist()


def restore_observation(raw):
    return Observation(raw['tick'],tuple(PublicPacket(**p) for p in raw['packets']),
                       tuple(Sent(**s) for s in raw['sent']),tuple(Ack(**a) for a in raw['acks']),
                       tuple(Report(**r) for r in raw['reports']),
                       tuple(Opportunity(**{**o,'rb_indices':tuple(o['rb_indices'])}) for o in raw['opportunities']))


def preflight(budget,config):
    checks = {}
    def check(name,ok,detail=None):
        checks[name] = {'passed':bool(ok),'detail':detail}
        if not ok:
            raise AssertionError(name)
        budget.check()
    prep = json.loads(PREP.read_text(encoding='utf-8'))
    check('frozen_preparation_passed',prep['passed'])
    check('all_preparation_hashes',all(sha(ROOT.parent/path) == value for path,value in prep['hashes'].items()))
    integration = json.loads((ROOT/'artifacts/thesis_batch_guidance_v2_integration/freeze.json').read_text(encoding='utf-8'))
    check('old_scientific_files_unchanged',all(sha(ROOT.parent/path) == value for path,value in integration['old_files_sha256'].items()))
    sets = [set(ids('train',s)) for s in spec()['seeds']]+[set(ids(n)) for n in ('calibration','development','confirmation')]
    check('all_dataset_ranges_disjoint',all(not a.intersection(b) for i,a in enumerate(sets) for b in sets[i+1:]))
    u = policy_uniform('development',300000,0,0)
    expected = hashlib.sha256(b'THESIS_BATCH_GUIDANCE_V2_PILOT|policy|development|300000|0|0').digest()
    check('independent_SHA_key_equation',digest('policy','development',300000,0,0) == expected
          and u == ((int.from_bytes(expected,'big') >> 203)+.5)/(2**53))
    check('paired_arm_checkpoint_quantiles',policy_uniform('development',300000,0,0) == u,
          'function has no arm, checkpoint or training-seed argument')
    check('replicate_cohort_component_keys_independent',len({digest('policy','development',300000,r,0) for r in (0,1)}) == 2
          and digest('development',300000,'arrival',0,0) != digest('development',300000,'arrival',1,0)
          and digest('development',300000,'decode','g0/A0:0000',1) != digest('policy','development',300000,0,0))
    gate = Scenarios()
    try:
        gate.get('confirmation',400000)
        raise AssertionError('confirmation accessible before gate')
    except ValueError:
        check('confirmation_factory_gate',not gate.cache)
    raw = json.loads((ROOT/'artifacts/thesis_batch_guidance_v2_integration/records/main_branch_1111.json').read_text(encoding='utf-8'))
    obs = restore_observation(raw['decisions'][0]['observation'])
    actions = legal_actions(obs,config)
    plain = features(obs,actions,config,'VQ_plain')
    guided = features(obs,actions,config,'VQ_guided')
    model = Policy(42)
    before = parameter_sha(model)
    check('same_plain_guided_input',all(torch.equal(a,b) for a,b in zip(plain[:3],guided[:3])))
    check('network_capacity',sum(p.numel() for p in model.parameters()) == 4434)
    with torch.no_grad():
        z,_ = model(guided)
        zp,_ = model(plain)
    check('frozen_guidance_offset',torch.allclose(z-zp,guided[3]/.25,atol=1e-12,rtol=0))
    check('same_sampling_function',policy_action(model,guided,actions,u) == actions[sample(z.numpy(),u)])
    # The pure anchor adapter accepts the trial replicate key, not the fixed
    # integration helper key. Demonstrate the same inverse-CDF mapping.
    anchor = guided[3].numpy()/.25
    check('anchor_two_distinct_key_streams',policy_uniform('development',300000,0,0) != policy_uniform('development',300000,1,0)
          and all(0 <= sample(anchor,policy_uniform('development',300000,r,0)) < len(actions) for r in (0,1)))
    choices = [0,len(actions)-1]
    with torch.no_grad():
        old = [float(torch.log_softmax(z,0)[a]) for a in choices]
    def probe_loss():
        logits = [model(guided)[0],model(guided)[0]]
        return ppo_terms(logits,choices,old,[.25,-.125])[0]
    g = torch.autograd.grad(probe_loss(),model.actor[-1].weight)[0]
    index = int(g.abs().argmax())
    base = float(model.actor[-1].weight.flatten()[index].detach())
    epsilon = 1e-6
    with torch.no_grad():
        model.actor[-1].weight.flatten()[index] = base+epsilon
        plus = float(probe_loss())
        model.actor[-1].weight.flatten()[index] = base-epsilon
        minus = float(probe_loss())
        model.actor[-1].weight.flatten()[index] = base
    finite = (plus-minus)/(2*epsilon)
    check('finite_difference_actor_gradient',bool(torch.isfinite(g).all()) and abs(float(g.flatten()[index])-finite) < 1e-8,
          {'analytic':float(g.flatten()[index]),'finite_difference':finite})
    check('probe_has_zero_parameter_updates',parameter_sha(model) == before and budget.updates == 0)
    stream = BytesIO()
    torch.save({'model':model.state_dict(),'sha':before},stream)
    stream.seek(0)
    loaded = torch.load(stream,weights_only=True)
    clone = Policy(44)
    clone.load_state_dict(loaded['model'])
    check('state_IO_roundtrip',parameter_sha(clone) == before == loaded['sha'])
    # Pure paired-statistics controls: equal policies pass, a sacrificed flow
    # fails even if the total P_s improves. No new environment is generated.
    rows = [{'P_s':.9,'flow':{f:.9 for f in FLOW_IDS}} for _ in range(6)]
    equal = quality(rows,rows)
    bad = [{'P_s':.95,'flow':{f:(.8 if f == FLOW_IDS[-1] else .95) for f in FLOW_IDS}} for _ in rows]
    check('quality_gate_protects_each_flow',equal['point_pass'] and not quality(bad,rows)['point_pass'])
    write(OUT/'preflight.json',{'passed':True,'checks':checks,'budget':budget.state(),
                                'actual_update_check':'first registered training episode, not an extra path'})
    return integration['old_files_sha256']


def execute():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    budget = Budget()
    records,learners,loaded,stages,selected = {},{},{},{},{}
    scenarios = Scenarios()
    config = make_config()
    locked = reference = None
    final_episode = 0
    sources = {p.name:sha(p) for p in Path(__file__).parent.glob('*.py')}
    write(OUT/'entry.json',{'pid':os.getpid(),'authorization':'explicit user execution request, 2026-10-17',
                           'preparatory_no_training_flags':'historical preparation status; frozen unchanged',
                           'protocol_sha256':sha(ROOT/'docs/THESIS_BATCH_GUIDANCE_V2_PILOT_PROTOCOL.md'),
                           'execution_registration_sha256':sha(ROOT/'docs/THESIS_BATCH_GUIDANCE_V2_PILOT_EXECUTION_20261017.md'),
                           'config_sha256':sha(CONFIG),'preparation_sha256':sha(PREP),
                           'executor_source_sha256':sources,'runtime':{'python':sys.version,'torch':torch.__version__,'numpy':np.__version__},
                           'budget':budget.state()})

    def scenario(namespace,session):
        packets,outcomes = scenarios.get(namespace,session)
        path = OUT/'scenarios'/namespace/f'{session}.json'
        if not path.exists():
            write(path,{'namespace':namespace,'id':session,'packets':packets,'outcomes':outcomes})
        return packets,outcomes

    def save_checkpoint(seed,arm,episode):
        learner = learners[(seed,arm)]
        if learner.episodes != episode:
            raise AssertionError('checkpoint episode mismatch')
        path = OUT/'checkpoints'/str(seed)/arm/f'e{episode:02d}.pt'
        path.parent.mkdir(parents=True,exist_ok=True)
        state = {'model':learner.model.state_dict(),'optimizer':learner.optimizer.state_dict(),
                 'multipliers':dict(learner.multipliers),'episode':episode,'updates':learner.updates,
                 'parameter_sha256':parameter_sha(learner.model)}
        with path.open('xb') as stream:
            torch.save(state,stream)
        with path.open('rb') as stream:
            check = torch.load(stream,weights_only=True)
        if check['episode'] != episode or check['updates'] != episode*4 or check['parameter_sha256'] != state['parameter_sha256']:
            raise AssertionError('checkpoint metadata I/O')
        for n,tensor in check['model'].items():
            if not torch.equal(tensor,state['model'][n]):
                raise AssertionError('checkpoint tensor I/O')
        if episode and any(int(v['step']) != episode*4 for v in check['optimizer']['state'].values()):
            raise AssertionError('optimizer state step I/O')
        write(path.with_suffix('.json'),{'episode':episode,'updates':learner.updates,'file_sha256':sha(path),
                                        'parameter_sha256':state['parameter_sha256'],'multipliers':learner.multipliers})

    def checkpoint_model(seed,arm,episode):
        cache_key = (seed,arm,episode)
        if cache_key not in loaded:
            path = OUT/'checkpoints'/str(seed)/arm/f'e{episode:02d}.pt'
            with path.open('rb') as stream:
                state = torch.load(stream,weights_only=True)
            model = Policy(seed)
            model.load_state_dict(state['model'])
            if parameter_sha(model) != state['parameter_sha256']:
                raise AssertionError('evaluation weight hash')
            loaded[cache_key] = model
        return loaded[cache_key]

    def rollout(namespace,session,replicate,model=None,arm=None,rule_name=None,collect=False):
        started = time.perf_counter()
        packets,outcomes = scenario(namespace,session)
        env = BatchEnvironment(config,packets,outcomes,budget.factory)
        obs,actions = env.reset()
        controller = rule(rule_name,config) if rule_name and rule_name != 'anchor_only' else None
        vq = ServiceVQ(config)
        data,choices,logprobs,logvectors,values = [],[],[],[],[]
        steps,durations = [],[]
        total_reward,index = F(0),0
        while not env.done:
            budget.check()
            stamp = time.perf_counter()
            u = policy_uniform(namespace,session,replicate,index)
            encoded = None
            if model is not None:
                encoded = features(obs,actions,config,arm)
                with torch.no_grad():
                    logits,value = model(encoded)
                    if not torch.isfinite(logits).all() or not torch.isfinite(value):
                        raise ValueError('nonfinite policy output')
                    vector = torch.log_softmax(logits,0).detach()
                    choice = sample(logits.cpu().numpy(),u)
                    logp = float(vector[choice])
                action = actions[choice]
                detail = {'network_residual':(.25*logits.detach()-encoded[3]).tolist(),
                          'VQ_marginal':encoded[3].tolist(),'log_probability':logp,
                          'critic':float(value),'entropy':float(-(vector.exp()*vector).sum())}
                if collect:
                    data.append(encoded)
                    choices.append(choice)
                    logprobs.append(logp)
                    logvectors.append(vector)
                    values.append(float(value))
            elif rule_name == 'anchor_only':
                marginal = [float(sum(m.values(),F(0))) for m in vq.marginal_table(obs,actions)]
                choice = sample(np.asarray(marginal)/.25,u)
                action = actions[choice]
                detail = {'VQ_marginal':marginal}
            else:
                action = controller(obs,actions)
                choice = actions.index(action)
                detail = {}
            durations.append(time.perf_counter()-stamp)
            public_raw = json.dumps(portable(obs),sort_keys=True,separators=(',',':')).encode('utf-8')
            steps.append({'tick':obs.tick,'actions':actions,'choice':choice,'chosen':action,'quantile':u,
                          'public_observation_sha256':hashlib.sha256(public_raw).hexdigest(),**detail})
            obs,reward,done,info = env.step(action)
            if info['shaping'] != 0 or reward != info['raw_reward']:
                raise AssertionError('raw objective changed')
            total_reward += reward
            actions = info['actions']
            index += 1
        if total_reward != terminal_reward(obs,1966080) or len(obs.reports) != len(packets):
            raise AssertionError('public complete raw reward mismatch')
        physical = sum(p.on_time for p in env.sim.packets.values())
        if physical != sum(r.on_time for r in obs.reports):
            raise AssertionError('public/physical terminal disagreement')
        budget.complete()
        flow = {}
        flow_dn = {}
        for f in FLOW_IDS:
            rows = tuple(r for r in obs.reports if r.flow_id == f)
            flow[f] = None if not rows else sum(r.on_time for r in rows)/len(rows)
            flow_dn[f] = [sum(r.on_time for r in rows),len(rows)]
        summary = {'P_s':float(total_reward),'generated':len(packets),'on_time':physical,
                   'raw_fraction':str(total_reward),'flow':flow,'flow_D_N':flow_dn,
                   'attempts':len(obs.sent),'RB_symbols':24*len(obs.sent),'report_bytes':24*len(packets),
                   'elapsed_seconds':time.perf_counter()-started,'decision_seconds_mean':float(np.mean(durations)),
                   'decision_seconds_max':max(durations),'max_action_count':max(len(d['actions']) for d in steps),
                   'final_tick':obs.tick,'decisions':len(steps),
                   'miss_never_attempted':sum(not p.on_time and not p.attempts for p in env.sim.packets.values()),
                   'miss_by_failure_reason':{str(reason):sum(not p.on_time and p.failure_reason == reason for p in env.sim.packets.values())
                                              for reason in {p.failure_reason for p in env.sim.packets.values() if not p.on_time}}}
        details = {'reports':obs.reports,'packets':tuple(asdict(p) for p in env.sim.packets.values()),'decisions':steps}
        trajectory = Trajectory(data,choices,logprobs,logvectors,values,obs) if collect else None
        return summary,details,trajectory

    def model_job(seed,arm,episode,namespace,session,replicate,training=False):
        name = key(namespace,seed,arm,episode,session,replicate)
        if name in records:
            if training:
                raise AssertionError('training execution cannot be reused')
            return records[name]
        budget.begin(name)
        actual_arm = 'VQ_guided' if arm == 'initial_guided' else arm
        model = learners[(seed,actual_arm)].model if training else checkpoint_model(seed,actual_arm,episode)
        summary,details,trajectory = rollout(namespace,session,replicate,model,actual_arm,collect=training)
        summary.update({'seed':seed,'arm':arm,'episode':episode,'namespace':namespace,'session':session,
                        'replicate':replicate,'parameter_sha256':parameter_sha(model)})
        write(OUT/'records'/(name+'.json'),{'summary':summary,**details})
        records[name] = summary
        if training:
            update = learners[(seed,arm)].update(trajectory,reference,budget,
                                                check_first=(not (OUT/'actual_update_gate.json').exists()))
            write(OUT/'updates'/str(seed)/arm/f'e{episode:02d}.json',update)
            if update['first_update_check'] is not None:
                write(OUT/'actual_update_gate.json',{'passed':True,'source_execution':name,
                                                    'check':update['first_update_check'],'budget':budget.state()})
        budget.end()
        return summary

    def rule_job(name,namespace,session,replicate=0):
        record_key = key(namespace,'rule',name,0,session,replicate)
        if record_key in records:
            return
        budget.begin(record_key)
        summary,details,_ = rollout(namespace,session,replicate,rule_name=name)
        summary.update({'seed':'rule','arm':name,'episode':0,'namespace':namespace,'session':session,'replicate':replicate})
        write(OUT/'records'/(record_key+'.json'),{'summary':summary,**details})
        records[record_key] = summary
        budget.end()

    def rules_namespace(namespace):
        for name in spec()['rules']:
            for session in ids(namespace):
                for rep in ([0,1] if name == 'anchor_only' else [0]):
                    rule_job(name,namespace,session,rep)

    def initial_namespace(namespace):
        for seed in spec()['seeds']:
            for session in ids(namespace):
                for rep in (0,1):
                    model_job(seed,'initial_guided',0,namespace,session,rep)

    def development(episode):
        for seed in spec()['seeds']:
            for arm in spec()['arms']:
                for session in ids('development'):
                    for rep in (0,1):
                        model_job(seed,arm,episode,'development',session,rep)
        result = stage(records,episode,locked)
        stages[episode] = result
        for ai,arm in enumerate(spec()['arms']):
            for si,seed in enumerate(spec()['seeds']):
                if result['quality'][arm][si]['point_pass'] and (seed,arm) not in selected:
                    selected[(seed,arm)] = episode
        write(OUT/f'development_e{episode:02d}.json',result)
        print(json.dumps({'stage':f'development_{episode}','gate':result['stage16_pass'],
                          'means':{a:float(np.mean([r['P_s'] for r in result['values'][a]])) for a in spec()['arms']},
                          'budget':budget.state()},ensure_ascii=False),flush=True)

    try:
        protected = preflight(budget,config)
        for seed in spec()['seeds']:
            hashes = []
            for arm in spec()['arms']:
                learner = Learner(seed,budget)
                learners[(seed,arm)] = learner
                hashes.append(parameter_sha(learner.model))
                save_checkpoint(seed,arm,0)
            if len(set(hashes)) != 1:
                raise AssertionError('same-seed initialization differs')
        rules_namespace('calibration')
        calibration = {name:mean(clusters(records,'calibration','rule',name,0)) for name in spec()['rules']}
        locked = max(spec()['rules'],key=lambda n:calibration[n]['P_s'])
        reference = calibration[locked]['flow']
        if any(v is None for v in reference.values()):
            raise ValueError('calibration lacks a protected flow')
        write(OUT/'reference.json',{'locked_rule':locked,'calibration':calibration,
                                   'raw_flow_reference':reference,'training_floor':{f:v-.01 for f,v in reference.items()},
                                   'no_confirmation_generated':not scenarios.confirmation_allowed})
        print(json.dumps({'stage':'reference_locked','rule':locked,'P_s':calibration[locked]['P_s'],
                          'budget':budget.state()},ensure_ascii=False),flush=True)
        rules_namespace('development')
        initial_namespace('development')
        initial_quality = {str(seed):quality(clusters(records,'development',seed,'initial_guided',0),
                                             clusters(records,'development','rule',locked,0)) for seed in spec()['seeds']}
        write(OUT/'initial_development_quality.json',initial_quality)
        status = None
        for barrier in (8,16,32):
            start_episode = final_episode+1
            for seed in spec()['seeds']:
                for arm in spec()['arms']:
                    for episode in range(start_episode,barrier+1):
                        session = ids('train',seed)[episode-1]
                        model_job(seed,arm,episode,'train',session,0,training=True)
                    save_checkpoint(seed,arm,barrier)
            final_episode = barrier
            development(barrier)
            if barrier == 16 and not stages[16]['stage16_pass']:
                status = 'STOPPED_STAGE16_GATE'
                break
        if status is None:
            last = stages[32]
            c = last['contrasts']['guided-rule']
            all_selected = all((seed,'VQ_guided') in selected for seed in spec()['seeds'])
            business_signal = c['effect'] >= .005-1e-12 and c['all_seeds_nonnegative'] and c['flow_protection_point']
            admitted = bool(all_selected or business_signal)
            write(OUT/'confirmation_gate.json',{'passed':admitted,'all_guided_selected':all_selected,
                                               'business_signal':bool(business_signal),'selected':{f'{s}/{a}':e for (s,a),e in selected.items()}})
            status = 'CONFIRMATION_COMPLETED' if admitted else 'STOPPED_FINAL_DEVELOPMENT_GATE'
        else:
            admitted = False
            write(OUT/'confirmation_gate.json',{'passed':False,'reason':'stage16 gate failed; confirmation sealed'})
        # Fixed two training sessions at selected and final weights; duplicates
        # reused exactly. These are evaluation jobs, never new updates.
        for seed in spec()['seeds']:
            for arm in spec()['arms']:
                points = sorted({final_episode,selected.get((seed,arm),final_episode)})
                for episode in points:
                    for session in ids('train',seed)[:2]:
                        for rep in (0,1):
                            model_job(seed,arm,episode,'train',session,rep)
        if admitted:
            checkpoint_manifest = {str(p.relative_to(OUT)):sha(p) for p in (OUT/'checkpoints').rglob('*.pt')}
            write(OUT/'confirmation_entry.json',{'checkpoint_hashes':checkpoint_manifest,
                                                'selected':{f'{s}/{a}':e for (s,a),e in selected.items()},'budget':budget.state()})
            scenarios.confirmation_allowed = True
            rules_namespace('confirmation')
            initial_namespace('confirmation')
            for seed in spec()['seeds']:
                for arm in spec()['arms']:
                    for episode in sorted({32,selected.get((seed,arm),32)}):
                        for session in ids('confirmation'):
                            for rep in (0,1):
                                model_job(seed,arm,episode,'confirmation',session,rep)
        # Only paired descriptive summaries are made for development. The
        # confirmation evaluator is imported here to keep execution explicit.
        from .reporting import summarize
        analysis = summarize(records,stages,selected,locked,final_episode,admitted,initial_quality)
        if sources != {p.name:sha(p) for p in Path(__file__).parent.glob('*.py')}:
            raise AssertionError('executor changed during run')
        if any(sha(ROOT.parent/path) != value for path,value in json.loads(PREP.read_text(encoding='utf-8'))['hashes'].items()):
            raise AssertionError('frozen protocol or interface changed during run')
        if any(sha(ROOT.parent/path) != value for path,value in protected.items()):
            raise AssertionError('old scientific dependency changed')
        budget.check()
        result = {'status':status,'protocol_execution_complete':True,'budget':budget.state(),
                  'locked_rule':locked,'final_episode':final_episode,'confirmation_accessed':admitted,
                  'scenario_counts':{n:sum(ns == n for ns,i in scenarios.cache) for n in ('train','calibration','development','confirmation')},
                  'old_files_unchanged':True,'analysis':analysis,
                  'selected':{f'{s}/{a}':e for (s,a),e in selected.items()},
                  'update_counts':{f'{s}/{a}':l.updates for (s,a),l in learners.items()},
                  'stop':'registered gate stop' if not admitted else 'completed fixed confirmation; no extension'}
        write(OUT/'result.json',result)
        write(OUT/'record_index.json',records)
        write(OUT/'stop_record.json',{'status':status,'reason':result['stop'],'budget':budget.state(),
                                     'confirmation_accessed':admitted,'no_retry_or_extension':True})
        print(json.dumps({'status':status,'budget':budget.state(),'confirmation_accessed':admitted},ensure_ascii=False),flush=True)
    except BaseException as error:
        if budget.active is not None:
            budget.failed_new += 1
            budget.ledger.write(json.dumps({'event':'job_error','error':repr(error),**budget.state()},ensure_ascii=False)+'\n')
        budget.persist()
        write(OUT/'stop_record.json',{'status':'STOPPED_ERROR','error':repr(error),'traceback':traceback.format_exc(),
                                     'budget':budget.state(),'completed_records':len(records),
                                     'confirmation_accessed':scenarios.confirmation_allowed,'no_retry_or_extension':True})
        write(OUT/'partial_record_index.json',records)
        raise
    finally:
        budget.timer.cancel()
        budget.ledger.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--execute',action='store_true')
    args = parser.parse_args()
    if not args.execute:
        raise SystemExit('Use --execute only for the explicitly authorized frozen pilot.')
    execute()
