"""Exercise a strict change and a tie through the same planner used by the runs."""
from r20_6g_tsn.research import kj1_mixed_1500_twogrant_v1 as K


class FixturePublic(K.M.PublicState):
    """Artificial scores for a mechanism test, never used by business episodes."""
    def score(self, grant):
        if grant.width != 12 or grant.rb != 36:
            return 0.
        if (grant.epoch, grant.slot, grant.symbol) == (1, 1, 9):
            return {4: .8, 5: .7}[grant.ue]
        if (grant.epoch, grant.slot, grant.symbol) == (2, 1, 7):
            return .8 if grant.ue == 4 else self.later_five
        return 0.


def test_two_control_change_and_tie():
    for later_five, expected in ((0., 5), (.7, 4)):
        public = FixturePublic(*K.M.binding(0), K.HORIZON)
        public.tick = K.R.span(1, 0, 12)[0]
        public.later_five = later_five
        for ue in (4, 5):
            state = public.ue(ue)
            state.first_sr = public.tick-1
            state.request_times = (public.tick-10,)
        baseline, _, graph = K.Q.decide(public, 'WINDOW')
        assert baseline.ue == 4
        selected, reason, trace = K.two(public, baseline, graph)
        assert selected.ue == expected and public.legal_reference(selected)
        if expected == 5:
            assert reason == 'changed' and trace['scores'] == [.8, 1.5]
            assert {o['step'] for o in trace['two_plan']} == {0, 1}
        else:
            assert selected == baseline

