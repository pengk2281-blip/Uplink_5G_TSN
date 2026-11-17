"""Synthetic cases only; no generated business trajectory or fitting."""
from fractions import Fraction as F
import json
import math
import unittest
from r20_6g_tsn.research.kj1_persistent_service_vq_v1 import PersistentBearerDebt, action_debt_features


def packet(*, bsr=None, offset=None, size=None, complete=False, crc='OK', grant='fixture'):
    return dict(ue=5, kind='PUSCH', crc=crc, grant_id=grant,
        bsr=[] if bsr is None else [dict(lcg=1,lower_bytes=bsr)],
        rlc=[] if offset is None else [dict(lcid=4,offset=offset,data_octets=size)],
        complete_protocols=[(4,0)] if complete else [])


class PersistentDebtTests(unittest.TestCase):
    def new(self): return PersistentBearerDebt(protocol_bytes=23,deadline_ticks=2000,source_end_tick=10000)

    def test_only_confirmed_event_and_strict_public_time(self):
        q=self.new();q.observe(1,[(0,dict(ue=5,kind='SR'))]);self.assertFalse(q.entries)
        for r in (dict(packet(bsr=23),private_birth=0),):
            with self.assertRaises(ValueError): q.observe(2,[(1,r)])
        with self.assertRaises(ValueError): q.observe(2,[(2,packet(bsr=23))])
        with self.assertRaises(ValueError): q.observe(2,[(1,dict(packet(bsr=23),receive_tick=9))])
        q.observe(2,[(1,packet(bsr=23))]);self.assertEqual(q.entries[5].debt,0)

    def test_unique_bytes_not_grants_BSR_CRC_or_duplicate(self):
        q=self.new().observe(1,[(0,packet(bsr=23))]);q.observe(1001)
        self.assertEqual(q.entries[5].debt,F(23,2))
        r=packet(offset=0,size=2)
        q.observe(1001,[(1000,r)]);self.assertEqual(q.entries[5].debt,F(19,2))
        q.observe(1001,[(1000,r),(1000,packet(offset=1,size=2,grant='overlap'))])
        self.assertEqual(q.unique_octets,3);self.assertEqual(q.entries[5].debt,F(17,2))
        q.observe(1001,[(1000,packet(bsr=0,grant='empty')),(1000,packet(offset=3,size=2,crc='FAIL'))])
        self.assertTrue(q.entries[5].active);self.assertEqual(q.unique_octets,3)

    def test_debt_is_not_only_age_or_remaining_bytes(self):
        early=self.new().observe(1,[(0,packet(bsr=23))])
        late=self.new().observe(1,[(0,packet(bsr=23))])
        early.observe(101,[(100,packet(offset=0,size=2))]);early.observe(1001)
        late.observe(901,[(900,packet(offset=0,size=2))]);late.observe(1001)
        self.assertEqual(early.unique_octets,late.unique_octets)
        self.assertEqual(early.entries[5].confirmed_tick,late.entries[5].confirmed_tick)
        self.assertEqual(early.entries[5].debt,F(207,20))
        self.assertEqual(late.entries[5].debt,F(19,2))
        self.assertNotEqual(early.entries[5].debt,late.entries[5].debt)

    def test_complete_and_expiry_are_distinct_and_restore_exact(self):
        q=self.new().observe(1,[(0,packet(bsr=23))]);q.observe(1001)
        copy=PersistentBearerDebt.restore(json.loads(json.dumps(q.snapshot())))
        for obj in (q,copy): obj.observe(1101,[(1100,packet(complete=True))])
        self.assertEqual(q.snapshot(),copy.snapshot())
        self.assertIn('not_CQF_success',q.entries[5].closed_reason)
        expired=self.new().observe(1,[(0,packet(bsr=23))]);expired.observe(2002)
        self.assertFalse(expired.entries[5].active);self.assertGreater(expired.entries[5].debt,0)
        self.assertEqual(expired.unique_octets,0);self.assertIn('not_success',expired.entries[5].closed_reason)
        self.assertEqual(expired.entries[5].last_possible_deadline,2001)

    def test_capacity_and_action_specific_guidance_with_same_baseline(self):
        q=self.new().observe(1,[(0,packet(bsr=23))]);q.observe(1001,[(1000,packet(offset=0,size=2))])
        kw=dict(protocol_bytes=23,deadline_ticks=2000,tick=1001,readiness_probability=1.,timely_probability=1.)
        small=action_debt_features(q.entries[5],tbs=5,**kw)
        full=action_debt_features(q.entries[5],tbs=32,**kw)
        no=action_debt_features(q.entries[5],tbs=32,use_vq=False,**kw)
        self.assertEqual(small[2:4],(0.,0.));self.assertGreater(full[6],small[6])
        self.assertEqual(full[:4],no[:4]);self.assertEqual(no[4:],(0.,0.,0.))
        # Symbolic ability witness: one learned coefficient can overcome the
        # six-location multiplicity. This computed threshold is NOT a setting.
        threshold=math.log(6)/(full[6]-small[6]);w=threshold+1
        self.assertGreater(math.exp(w*full[6]),6*math.exp(w*small[6]))
        pending=action_debt_features(q.entries[5],tbs=32,pending_same_ue=True,**kw)
        self.assertEqual(pending[2:4],(0.,0.))
        late=action_debt_features(q.entries[5],tbs=32,**dict(kw,timely_probability=0.))
        self.assertEqual(late[5:],(0.,0.))

    def test_feedback_before_bound_observed_after_bound(self):
        q=self.new().observe(1,[(0,packet(bsr=23))])
        q.observe(2002,[(2000,packet(complete=True))])
        self.assertEqual(q.entries[5].debt,0)
        self.assertIn('protocol_complete',q.entries[5].closed_reason)
        late=self.new().observe(1,[(0,packet(bsr=23))])
        late.observe(2003,[(2002,packet(complete=True))])
        self.assertEqual(late.entries[5].debt,23)


if __name__=='__main__':unittest.main()
