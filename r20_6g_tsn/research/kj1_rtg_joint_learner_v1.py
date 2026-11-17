"""Full control-occasion reward-to-go; no new physical or actor information."""
from fractions import Fraction
import torch
from r20_6g_tsn.research.kj1_td_joint_learner_v1 import TDJointLearner,content_digest

def returns_to_go(rewards):
    running=Fraction(0);out=[]
    for reward in reversed(rewards):
        if reward<0:raise ValueError('negative delivery reward')
        running+=reward;out.append(running)
    return tuple(reversed(out))

def bind_rtg(replay):
    if getattr(replay,'estimator',None)=='COMPLETE_OCCASION_RTG':return replay
    targets=returns_to_go([g.reward for g in replay.groups])
    old=[replay.rows[g.indices[0]]['value'] for g in replay.groups]
    replay.targets=torch.tensor([float(t) for t in targets],dtype=torch.float32)
    replay.advantages=torch.tensor([float(t)-v for t,v in zip(targets,old)],dtype=torch.float32)
    replay.identity=content_digest(('COMPLETE_OCCASION_RTG',replay.identity))
    replay.estimator='COMPLETE_OCCASION_RTG'
    return replay

class RTGJointLearner(TDJointLearner):
    def update_episode(self,replay):
        return super().update_episode(bind_rtg(replay))
    def loss(self,replay,indices=None):
        return super().loss(bind_rtg(replay),indices)
    def snapshot(self):
        state=super().snapshot();state['estimator']='COMPLETE_OCCASION_RTG';return state
    def restore_snapshot(self,state):
        if state.get('estimator')!='COMPLETE_OCCASION_RTG':
            if state['updates']!=0 or state['started_replays'] or state['update_cursor'] is not None:
                raise ValueError('only initial zero-update TD behavior can enter RTG')
        super().restore_snapshot(state)
