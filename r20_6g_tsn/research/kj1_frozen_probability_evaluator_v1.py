"""Evaluate the frozen counted policy with its trained sampling law.

This is an explicit method successor to greedy evaluation, not an equivalent
greedy optimization. A separate generator starts at the exact LAST RNG state;
model, optimizer, original generator and training permissions remain frozen.
"""
import copy
import math
import struct
from pathlib import Path
import torch
from r20_6g_tsn.research.kj1_durable_meter_v1 import read,sha,atomic
from r20_6g_tsn.research.standard_nr_kj1_shared_distribution_v1 import CountedDistribution
from r20_6g_tsn.research.kj1_stage_reuse_v1 import (
    comparison_contract,verify_receipt,evaluation_receipt,seal,require)

MODE='FROZEN_LAST_TRAINED_COUNTED_SAMPLING__CHECKPOINT_RNG_V1'
DESCRIPTION='sample the registered counted categorical at each factorized stage; same training sampling law; dedicated evaluation RNG copied from LAST; one predeclared draw path'

class FrozenProbabilityEvaluator:
    def __init__(self,policy):
        require(policy.frozen and not policy.allow_updates and not policy.buffer,'frozen empty evaluation policy required')
        self.policy=policy;self.model=policy.model
        self.generator=torch.Generator(device='cpu');self.generator.set_state(policy.generator.get_state())
        self.initial_state=self.generator.get_state().clone();self.menu_calls=0

    def select_menu(self,menu,*,deterministic=False,record=False):
        require(not deterministic and not record,'sampling evaluation only; no recording or greedy fallback')
        p=self.policy;p.guard();menu._live()
        require(p.frozen and not p.allow_updates and not p.buffer,'evaluation permissions changed')
        with torch.no_grad():
            dist=CountedDistribution(self.model,menu.features,menu.multiplicities)
            mass=float((menu.multiplicities.double()*dist.individual_log_probs.exp()).sum())
            if abs(mass-1)>1e-12:raise FloatingPointError('counted mass')
            index=menu.sample_index(dist,self.generator)
            log_prob=float(dist.log_prob(index,menu.inverse));value=float(dist.value)
        if not all(math.isfinite(x) for x in (log_prob,value)):raise FloatingPointError('nonfinite stochastic evaluation')
        self.menu_calls+=1;p.guard()
        return index,log_prob,value

    def save_state(self,folder):
        folder=Path(folder)
        torch.save(self.initial_state,folder/'evaluation_rng_initial.pt')
        torch.save(self.generator.get_state(),folder/'evaluation_rng_final.pt')
        atomic(folder/'sampling_state.json',dict(mode=MODE,menu_calls=self.menu_calls,
            initial_sha256=sha(folder/'evaluation_rng_initial.pt'),final_sha256=sha(folder/'evaluation_rng_final.pt'),
            new_seed_selected=False,source='exact LAST checkpoint Generator state copied to a separate CPU generator',
            original_policy_generator_unchanged=torch.equal(self.policy.generator.get_state(),self.initial_state),
            environment_resume=False,training_updates=0))

def projected_rule_receipt(receipt,p,root):
    old=verify_receipt(receipt,root=root)
    require(old['stage']=='EVAL_RULE','only completed rule stage may be projected')
    wanted=comparison_contract(p);before=copy.deepcopy(old['comparison_contract']);after=copy.deepcopy(wanted)
    old_policy=before['evaluation'].pop('policy');new_policy=after['evaluation'].pop('policy')
    require(before==after,'common physics/information/data/rule/endpoint/evaluation changed')
    require(new_policy==DESCRIPTION,'unregistered actor-only evaluation change')
    projected=evaluation_receipt('EVAL_RULE',old['outcome'],wanted,old['artifacts'],old['source_attempt'])['payload']
    projected['actor_only_metadata_projection']=dict(original_receipt_sha256=receipt['sha256'],
        changed_field='comparison_contract.evaluation.policy',old=old_policy,new=new_policy,
        rule_outcome_actions_costs_unchanged=True,baseline_rerun=False)
    return seal(projected)

def validate_sampling(policy,session,p,folder,guard):
    """Fixed existing TRAIN1 frames; no environment or business evaluation."""
    from r20_6g_tsn.research.kj1_frozen_last_evaluation_v1 import _DeterministicFixture,assert_unchanged
    from r20_6g_tsn.research.kj1_stage_reuse_v1 import ROOT
    reference=copy.deepcopy(policy);reference.frozen=False;reference.allow_updates=False
    left=FrozenProbabilityEvaluator(policy);right=FrozenProbabilityEvaluator(policy)
    source=ROOT/p['recovery']['codec_fixture_folder'];checks=[];menus=[]
    with (source/'replay_records.jsonl').open(encoding='utf-8') as records, (source/'replay_payloads.bin').open('rb') as payloads:
        for line in records:
            guard();import json
            row=json.loads(line)
            if row['mode']!='MAINTENANCE':continue
            payloads.seek(row['offset']);length=struct.unpack('<Q',payloads.read(8))[0]
            require(length==row['payload_bytes'],'record length');frame=payloads.read(length)
            a,b=struct.unpack_from('<QQ',frame);require(b==0 and len(frame)==16+a,'maintenance frame')
            menu=_DeterministicFixture(frame[16:])
            if not ((menu.features[:,0]==1).any() and (menu.features[:,1]==1).any()):continue
            x=left.select_menu(menu);y=reference.select_menu(menu,deterministic=False,record=False);z=right.select_menu(menu)
            require(x==y==z,'original sampling law or repeatability differs')
            require(torch.equal(left.generator.get_state(),reference.generator.get_state()) and
                torch.equal(left.generator.get_state(),right.generator.get_state()),'RNG draw sequence differs')
            checks.append(dict(tick=row['tick'],used=row['used'],rows=menu.size,index=x[0],
                chosen_kind='small' if float(menu.features[menu.inverse[x[0]],0])==1 else 'full',
                original_sampler_and_duplicate_evaluator_exact=True))
            menus.append(menu)
            if len(checks)==8:break
    require(len(checks)==8,'eight fixed mixed TRAIN menus required')
    forbidden=[]
    for kwargs in (dict(deterministic=True),dict(record=True)):
        try:left.select_menu(menus[0],**kwargs)
        except ValueError:forbidden.append(kwargs)
        else:raise AssertionError('forbidden evaluation mode accepted')
    assert_unchanged(policy,session,p['recovery'])
    require(not reference.buffer and reference.updates==6604,'reference fixture mutated learning state')
    require(not torch.equal(left.generator.get_state(),left.initial_state),'evaluation RNG not consumed')
    value=dict(status='PASS_FROZEN_PROBABILITY_EVALUATOR',checks=checks,forbidden_modes_rejected=forbidden,
        model_optimizer_original_generator_unchanged=True,new_optimizer_updates=0,
        evaluation_rng_matches_original_training_sampler=True,environment_constructed=False,
        test_scope='fixed public codec frames, not an episode or causal two-stage path',
        actual_execution_starts_with_fresh_copy_of_LAST_rng=True)
    atomic(Path(folder)/'sampling_validation.json',value)
    return value
