import unittest
from copy import deepcopy

from r20_6g_tsn.research import jf_r20_channel_aware_profile_formal_stage1_v1 as PARENT
from r20_6g_tsn.research import jf_r20_shadow_aware_formal_stage1_v1 as F


class ImmediateExecutor:
    def map(self, function, values):
        return tuple(function(value) for value in values)


def synthetic_row(rate_by_class, *, action=0, ranking_changed=False):
    contributions = {}
    summary = {}
    for name, timely in rate_by_class.items():
        rows = [[int(timely), 2] for _ in range(4)]
        contributions[name] = rows
        summary[name] = int(timely) / 2
    return {
        "contributions": contributions,
        "summary": summary,
        "diagnostics": {
            "applied_action_trace": [action] * 4,
            "mechanism": [{"ranking_changed": ranking_changed}],
        },
    }


class ShadowAwareFormalStage1Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.formal = deepcopy(F.load(F.DEFAULT_FORMAL))
        cls.formal["execution"]["arrival_periods"] = 4
        cls.formal["execution"]["drain_periods"] = 2
        cls.formal["business_matrix"]["poisson_control"]["mechanism_epoch"] = 1
        cls.protocol = F.load(PARENT.DEFAULT_PROTOCOL)
        cls.amendment = F.load(PARENT.DEFAULT_AMENDMENT)
        cls.srs_population = F.load(PARENT.DEFAULT_SRS_POPULATION)
        cls.link = F.load(PARENT.DEFAULT_LINK)
        cls.recurrent = F.load(PARENT.DEFAULT_RECURRENT)
        cls.deployment = F.load(F.DEFAULT_SUCCESSOR)
        separability = F.load(PARENT.DEFAULT_SEPARABILITY)
        cls.metadata = F.profile_metadata(separability, cls.protocol)
        cls.curves = F.load_floor_curves(cls.metadata)
        cls.prior_sinr, cls.prior_probabilities = PARENT.fixed_population_prior(
            cls.amendment, cls.protocol, cls.link, cls.metadata, cls.curves
        )

    def simulate(self, method):
        return F.simulate_replay(
            "JF_R20_SHADOW_FORMAL_UNIT_TECH",
            17,
            method,
            "POISSON10",
            self.formal,
            self.protocol,
            self.amendment,
            self.srs_population,
            self.link,
            self.recurrent,
            self.metadata,
            self.curves,
            self.prior_sinr,
            self.prior_probabilities,
            self.deployment,
            executor=ImmediateExecutor() if method.name == "shadow_h2" else None,
        )

    def test_business_execution_requires_separate_authorization(self):
        absent = F.ROOT / "r20_6g_tsn/configs/__absent_shadow_authorization_tech__.json"
        self.assertFalse(absent.exists())
        with self.assertRaises(PermissionError):
            F.validate_authorization(F.DEFAULT_FORMAL, absent)

    def test_development_selection_uses_registered_total_first_rule(self):
        classes = ("A0", "A1", "B0", "B1", "E2")
        equal = synthetic_row({name: 1 for name in classes})
        better_total = synthetic_row({**{name: 1 for name in classes}, "E2": 2})
        self.assertEqual(F.select_development_baseline([equal, better_total], classes), 1)
        self.assertEqual(F.select_development_baseline([equal, equal], classes), 0)

    def test_gate_uses_all_mechanism_rows_without_changing_primary_endpoint(self):
        formal = deepcopy(self.formal)
        formal["gates"].update({
            "absolute_total_timely_rate_gain": 0.005,
            "maximum_class_timely_rate_loss": 0.001,
            "bootstrap_block_epochs": 2,
            "bootstrap_resamples": 100,
        })
        classes = formal["gates"]["classes"]
        baseline = [synthetic_row({name: 1 for name in classes}, action=0)]
        candidate = [synthetic_row({name: 2 for name in classes}, action=1)]
        mechanism = [synthetic_row({name: 1 for name in classes}, ranking_changed=True)]
        gate = F.constrained_total_gate(candidate, baseline, formal, mechanism)
        self.assertTrue(gate["pass"])
        self.assertTrue(gate["checks"]["shadow_ranking_changed"])

    def test_short_shadow_replay_is_causal_and_denominator_matched(self):
        fixed, _ = self.simulate(F.method_spec("fixed", 0))
        shadow, diagnostics = self.simulate(F.method_spec("shadow_h2"))
        left = {name: total for name, (_, total) in fixed.timely_by_class().items()}
        right = {name: total for name, (_, total) in shadow.timely_by_class().items()}
        self.assertEqual(left, right)
        self.assertEqual(diagnostics["actual_cqf_state_reads"], 0)
        self.assertEqual(len(diagnostics["mechanism"]), 1)
        self.assertGreater(diagnostics["decision_count"], 0)


if __name__ == "__main__":
    unittest.main()
