"""Common rule/learner entry for the explicit wireless-format successor.

Preserves the current request/opportunity VQ, BC/PPO schema and public policy
code. New work can select this entry without rewriting frozen experiment
runners. Importing or constructing an episode does not authorize training.
"""
from dataclasses import asdict
import pickle

from r20_6g_tsn.research import kj1_request_opportunity_vq_v2 as Q
from r20_6g_tsn.research import standard_nr_kj1_padding_bsr_v1 as W

IDENTITY = 'KJ1_SCENARIO_PADDING_BSR_V1'
FEATURE_NAMES = Q.FEATURE_NAMES
ScenarioPPO = Q.ScenarioPPO
DEFAULT_RECIPE = Q.DEFAULT_RECIPE
source_namespace = Q.E.source_namespace
build_menu = Q.build_menu
public_features = Q.public_features


class IndexedScenarioRuntime(W.RuntimeMixin, Q.E.IndexedScenarioRuntime):
    pass


class CommonEpisode(Q.M.CommonEpisode):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        W.promote_fresh_runtime(self.runtime, W.ScenarioRuntime)

    def result(self):
        result = super().result()
        result.update(identity=IDENTITY, wireless_successor_identity=W.IDENTITY)
        return result


class LearningEpisode(Q.LearningEpisode):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        W.promote_fresh_runtime(self.runtime, IndexedScenarioRuntime)

    def result(self):
        result = super().result()
        result.update(identity=IDENTITY, wireless_successor_identity=W.IDENTITY)
        return result

    def checkpoint_bytes(self):
        return pickle.dumps(dict(format=IDENTITY, wireless=W.IDENTITY,
            feature_schema=FEATURE_NAMES, endpoint=asdict(self.runtime.endpoints),
            timing=asdict(self.runtime.law), episode=self), protocol=5)

    @classmethod
    def restore_bytes(cls, data):
        bundle = pickle.loads(data)
        if (bundle.get('format') != IDENTITY or bundle.get('wireless') != W.IDENTITY
                or bundle.get('feature_schema') != FEATURE_NAMES):
            raise ValueError('explicit padding-BSR successor checkpoint required')
        episode = bundle['episode']
        if (not isinstance(episode, cls)
                or not isinstance(episode.runtime, IndexedScenarioRuntime)
                or bundle['endpoint'] != asdict(episode.runtime.endpoints)
                or bundle['timing'] != asdict(episode.runtime.law)):
            raise ValueError('checkpoint binding mismatch')
        return episode
