from copy import deepcopy
import torch
from ..mainline_behavior_repair_trial_v1.math_core import flat,forward
from .window import batch_hash

def build(learner,original,epoch,counts):
    b=deepcopy(original)
    if epoch not in (0,1):raise ValueError('unregistered batch epoch')
    anchor=None
    if epoch==1:
        for key in ('idx','ids','second'):
            if key in b:
                if len(b[key])<2:raise ValueError('registered odd subset empty')
                b[key]=b[key][1::2].clone()
        if learner.variant=='B4':
            i=b['idx']
            with torch.no_grad():
                z=forward(learner.policy,flat(learner.policy),b['x'][i],b['p'][i],b['mask'][i],counts)
                b['oldlogp'][i]=torch.distributions.Categorical(logits=z).log_prob(b['action'][i])
            anchor=flat(learner.policy).numpy().copy()
    return b,dict(epoch=epoch,hash=batch_hash(b),subset_rule='original' if epoch==0 else 'odd positions of original indices',
                  sizes={k:len(b[k]) for k in ('idx','ids','second') if k in b},oldlogp_reanchored=anchor is not None,
                  oldlogp_used_in_loss=learner.variant=='B4',historical_advantages_and_targets_retained=True),anchor
