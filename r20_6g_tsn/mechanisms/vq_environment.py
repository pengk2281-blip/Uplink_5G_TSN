"""Composition over the byte-frozen PPO environment; no copied event physics."""
from dataclasses import replace
from fractions import Fraction
from ..env import R20Environment
from .virtual_service import VirtualService, local_snapshot


class VQEnvironment:
    def __init__(self, config, variant, settings):
        if variant not in ('A','A_pad','B','C','C_calibrated'):
            raise ValueError('unregistered ablation variant')
        self.base=R20Environment(config);self.variant=variant;self.settings=settings
        self.vq=VirtualService(config,epsilon=settings['epsilon'],weight=settings['update_weight'],
            service_coefficient=settings['service_coefficient'],initial=settings['initial_debt'])
        self.reward_components=[];self.observations=[]

    def _observation(self, observation):
        if self.variant=='A':return observation
        extra=(0.0,)*14 if self.variant=='A_pad' else self.vq.candidate_features(self.base._context)
        return replace(observation,features=observation.features+extra)

    def reset(self, scenario, *, seed=0):
        obs,info=self.base.reset(scenario,seed=seed)
        self.vq.reset();self.reward_components=[];self.observations=[]
        self.vq.advance(local_snapshot(self.base))
        self.initial_pressure=self.vq.last_pressure
        obs=self._observation(obs)
        self.observations.append({'tick':obs.tick,'features':list(obs.features),'mask':list(obs.action_mask)})
        return obs,info

    def step(self, action):
        obs,raw,done,truncated,info=self.base.step(action)
        pressure=self.vq.advance(local_snapshot(self.base))
        coefficient=Fraction(self.settings['penalty_coefficient']) if self.variant in ('C','C_calibrated') else Fraction(0)
        if self.variant=='C_calibrated':coefficient*=Fraction(self.settings['calibrated_confidence'])
        penalty=coefficient*pressure
        reward=raw-float(penalty)
        self.reward_components.append({'tick':info['decision_tick'],'base_reward':raw,
            'pressure':str(pressure),'coefficient':str(coefficient),'penalty':float(penalty),'reward':reward})
        obs=self._observation(obs)
        self.observations.append({'tick':obs.tick,'features':list(obs.features),'mask':list(obs.action_mask)})
        return obs,reward,done,truncated,info

    def report(self):
        result=self.base.report()
        result.update(variant=self.variant,vq_trajectory=self.vq.trajectory,
            proxy_settlements=self.vq.settlements,reward_components=self.reward_components,
            mechanism_observations=self.observations,
            proxy_packet_count=len(self.vq.settled),proxy_miss_count=sum(s['M'] for s in self.vq.settlements),
            mechanism_reward_sum=sum(c['reward'] for c in self.reward_components)+result['initial_reward'],
            online_true_CQF_or_delivery_read=False,
            virtual_queue=self.variant not in ('A','A_pad'))
        return result
