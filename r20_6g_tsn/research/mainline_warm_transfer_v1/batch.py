from copy import deepcopy
import torch
from ..mainline_behavior_repair_trial_v1.math_core import flat,forward
from ..mainline_batch_window_v1.window import batch_hash
from .common import EPOCHS

def build(learner,original,epoch,counts):
    if epoch not in EPOCHS:raise ValueError('unregistered three-batch epoch')
    b=deepcopy(original);anchor=None
    if epoch>0:
        start=1 if epoch==1 else 0
        for key in ('idx','ids','second'):
            if key in b:
                if len(b[key])<2:raise ValueError('registered index subset empty')
                b[key]=b[key][start::2].clone()
        if learner.variant=='B4':
            i=b['idx']
            with torch.no_grad():
                z=forward(learner.policy,flat(learner.policy),b['x'][i],b['p'][i],b['mask'][i],counts)
                b['oldlogp'][i]=torch.distributions.Categorical(logits=z).log_prob(b['action'][i])
            anchor=flat(learner.policy).numpy().copy()
    rule=['original','odd positions of original indices','even positions of original indices'][epoch]
    return b,dict(epoch=epoch,hash=batch_hash(b),subset_rule=rule,sizes={k:len(b[k]) for k in ('idx','ids','second') if k in b},
                  oldlogp_reanchored=anchor is not None,oldlogp_used_in_loss=learner.variant=='B4',historical_advantages_and_targets_retained=True),anchor
