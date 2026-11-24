"""Regression checks for the paired nine-gateway service experiment."""

from io import StringIO
import json
import unittest

from tools import replay_workcell_gateways as core
from tools import replay_workcell_service_debt as comparison


def short_status(identity, gateway, born_ms):
    born = born_ms * core.MS
    return core.Record(core.mira.HEAT, identity, born, 1_000, gateway,
                       born + 50 * core.MS)


class WorkcellServiceComparisonTests(unittest.TestCase):
    def test_registered_profiles_are_same_cost_and_balanced_for_each_gateway(self):
        for gateway in range(core.GATEWAYS):
            with self.subTest(gateway=gateway):
                first = [comparison.slot_capacity('swing0', gateway, batch)
                         for batch in range(10)]
                second = [comparison.slot_capacity('swing1', gateway, batch)
                          for batch in range(10)]
                fixed = [comparison.slot_capacity('matched', gateway, batch)
                         for batch in range(10)]
                self.assertEqual(sorted(first), [1777] * 5 + [9721] * 5)
                self.assertEqual([low + high for low, high in zip(first, second)],
                                 [11498] * 10)
                self.assertEqual(fixed, [5747] * 10)
                self.assertEqual(sum(first) - sum(fixed), 20)
                self.assertEqual(first,
                                 [comparison.slot_capacity('swing0', gateway, batch)
                                  for batch in range(10, 20)])

    def test_native_and_wide_preserve_frozen_action_and_cost_contract(self):
        records = [short_status(gateway, gateway, 0) for gateway in range(9)]
        records += [core.Record(core.mira.MONITOR, 100 + gateway, core.SECOND,
                                100_000, gateway, core.SECOND + 500 * core.MS)
                    for gateway in range(9)]
        records.append(short_status(200, 2, 1080))
        for profile in ('native', 'wide'):
            for policy in ('round_robin', 'history'):
                with self.subTest(profile=profile, policy=policy):
                    horizon = dict(source_end=2 * core.SECOND, drain_end=6 * core.SECOND)
                    expected, old = core.run(records, profile, policy, **horizon)
                    controller = comparison.Controller(profile, policy)
                    actual, new = core.run(records, profile, 'controlled',
                                           controller=controller, **horizon)
                    self.assertEqual(actual, expected)
                    self.assertEqual(new['costs'], old['costs'])
                    self.assertEqual(new['grants_by_gateway'], old['grants_by_gateway'])

    def test_a_request_published_on_the_freeze_cannot_change_either_slot(self):
        def choices(records):
            log = StringIO()
            core.run(records, 'wide', 'controlled', journal=log,
                     controller=comparison.Controller('swing0', 'debt'),
                     source_end=80 * core.MS, drain_end=100 * core.MS)
            return {entry['batch']: entry['assigned']
                    for entry in map(json.loads, log.getvalue().splitlines())}

        first = [short_status(1, 0, 0)]
        single = choices(first)
        added = choices(first + [short_status(2, 1, 7)])
        # Batch 0 samples gateway 0 at 4.5 ms and publishes its request at
        # 5 ms. Gateway 1 first appears after this sample, its SR at 10 ms.
        for batch in (0, 1, 2):
            self.assertEqual(single.get(batch), added.get(batch))
        self.assertEqual(added[1], [None, None])
        self.assertIn(0, added[2])
        self.assertNotIn(1, added[2])
        self.assertTrue(any(1 in assignment for batch, assignment in added.items()
                            if batch > 2))

    def test_paired_intervention_requires_and_replays_the_identical_prefix(self):
        records = [core.Record(core.mira.MONITOR, 100 + gw, core.SECOND,
                               100_000, gw, core.SECOND + 500 * core.MS)
                   for gw in range(9)]
        records += [short_status(200 + gw, gw, 1006 + 12 * gw) for gw in range(9)]

        def branch(nomination=None):
            controller = comparison.Controller('swing0', 'capacity', forced=nomination)
            stream = StringIO()
            core.run(records, 'wide', 'controlled', journal=stream, controller=controller,
                     source_end=2 * core.SECOND, drain_end=6 * core.SECOND)
            by_batch = {row['batch']: row for row in map(json.loads,
                                                        stream.getvalue().splitlines())}
            return controller, by_batch

        baseline, before = branch()
        nomination = baseline.nominations[0]
        cut, slot = nomination['batch'], nomination['position']
        alternative, after = branch(nomination)
        self.assertTrue(alternative.intervened)
        self.assertEqual([row for b, row in before.items() if b < cut],
                         [row for b, row in after.items() if b < cut])
        self.assertEqual(before[cut]['assigned'][:slot], after[cut]['assigned'][:slot])
        self.assertEqual(before[cut]['assigned'][slot], nomination['base'])
        self.assertEqual(after[cut]['assigned'][slot], nomination['alternative'])
        self.assertNotEqual(nomination['base'], nomination['alternative'])
        with self.assertRaisesRegex(AssertionError, 'prefix'):
            branch({**nomination, 'public_sha256': 'corrupt'})


if __name__ == '__main__':
    unittest.main()
