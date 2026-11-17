import numpy as np
import torch
from ..g8_table_source_admission_v1.interface import *
from ..g8_table_source_admission_v1.interface import learner as zero_learner
from ..mainline_warm_transfer_v1.common import BASE

def learner():
    l=zero_learner()
    with np.load(BASE/'artifacts/g8_table_derivative_v1/diagnostic_parameters.npz',allow_pickle=False) as h:
        for kind,module in [('policy',l.policy),('value',l.value)]:module.load_state_dict({k:torch.tensor(h[kind+'_'+k]) for k in module.state_dict()})
    return l
