import argparse
from unittest.mock import patch
from .common import PREP,RUN
from ..mainline_native_guidance_adapter_v1 import run as prior
MODULE='r20_6g_tsn.research.mainline_native_guidance_recovery_v1.runtime'
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['execute','review']);p.add_argument('--authorization');a=p.parse_args()
    with patch.object(prior,'PREP',PREP),patch.object(prior,'RUN',RUN),patch.object(prior,'MODULE',MODULE):
        if a.mode=='execute':prior.execute(a.authorization)
        else:prior.review()
