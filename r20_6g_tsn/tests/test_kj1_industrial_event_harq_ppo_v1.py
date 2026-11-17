from fractions import Fraction
import unittest

import numpy as np
from r20_6g_tsn.research import kj1_industrial_event_harq_ppo_v1 as p
from r20_6g_tsn.research.kj1_industrial_flow_profile_v1 import Message
from tools import run_kj1_event_harq_ppo as runner


class HarqPolicyTests(unittest.TestCase):
    def test_conditional_weight_uses_only_original_support_and_public_clock(self):
        g=p.harq.Grant(12,6,27,15,0)
        req=p.air.Request(1000,0,19000)
        item=p.Undecoded(g,req,19500000)
        self.assertEqual(item.estimate(.1,(20000,20500,25000,25500))[:2],(1.,1.))
        g=p.harq.Grant(12,8,27,15,0)
        orig=p.air.Request(14500,3501,14500)
        l,w,q=p.Undecoded(g,orig,24500000).estimate(.1,(25003,25513,30003,30513))
        self.assertAlmostEqual(l,10500/11000)
        self.assertAlmostEqual(w,.1*l/(1-l+.1*l))
        self.assertTrue(0<=q[3]<=q[2]<=q[1]<=q[0]<=w)

    def test_full_candidate_mapping_including_simultaneous_fresh_and_retry(self):
        st=p.Public(runner.rules.PROFILE,p.harq.cross.Clock('test',freeze_us=500))
        st.tick=20500000
        req=p.air.Request(14500,9501,14500)
        g=p.harq.Grant(12,4,27,15,0)
        st.pending[12]=st.retry_requests[12]=req
        st.ndi[12]=0
        st.undecoded[12]=p.Undecoded(g,req,14500000)
        menu={p.code(a):a for a in st.legal_actions()}
        self.assertEqual(set(menu),{0,1,2,3})
        x,q,mask,ledger=p.encode(st,menu,.09,detail=True)
        self.assertEqual(np.where(mask)[0].tolist(),[0,1,2,3,48])
        self.assertTrue(np.any(q[:,p.COMMON:]))
        masked=p.masked_queues(q,'no_undecoded')
        np.testing.assert_array_equal(q[:,:p.COMMON],masked[:,:p.COMMON])
        self.assertFalse(masked[:,p.COMMON:].any())
        self.assertEqual(ledger[12][0],4)
        self.assertEqual(x.shape,(49,48))

    def test_real_failure_and_expired_head_never_use_private_truth_for_ledger(self):
        ctrl=p.Policy(None,'no_vq',.1)
        ep=p.Episode(runner.rules.PROFILE,[Message(12,0,4400)],ctrl,
                     p.harq.cross.Clock('technical',freeze_us=500),p.harq.Radio(0,Fraction(1),Fraction(0)))
        ep.public.audit=True
        while not ep.complete:
            ep.step()
        result=ep.result()
        self.assertTrue(result[Message(12,0,4400)][1])
        arm=runner.rules.capture(ep,result,ep.runtime.messages,ctrl.mix_batches,{})
        audit=runner.audit_entries(ep.public.entries,arm)
        self.assertEqual((audit['negative'],audit['retry_issued'],audit['retry_ok']),(1,1,1))
        self.assertTrue(all(x[5]==[4500,0,4500] for x in ep.public.entries))

    def test_legacy_and_49_way_update_replay(self):
        import torch
        torch.manual_seed(9)
        model=p.ppo.GrantNet(p.RAW,p.VQ)
        ctrl=p.Policy(model,'vq',.1,draw='test')
        env=([Message(12,0,4400),Message(13,0,4500)],
             p.harq.Radio(0,Fraction(1,10),Fraction(0)),p.harq.cross.Clock('test',freeze_us=500))
        _,journal=runner.episode(env,ctrl)
        raw,q,mask,_=p.ppo.packed(ctrl.decisions[:3],True)
        self.assertTrue(torch.equal(model(raw,q,mask)[0],model(raw,q*0,mask)[0]))
        met=p.ppo.update(model,torch.optim.Adam(model.parameters(),lr=.0003),
                         [(ctrl.decisions,journal)],True,torch.Generator().manual_seed(7),minibatches=8)
        self.assertLess(met['logp_replay_max_error'],3e-5)


if __name__=='__main__':
    unittest.main()
