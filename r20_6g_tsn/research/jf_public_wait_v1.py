"""A causal estimate for the first access group from previously occupied CTUs.

At freeze f, the first group of frame f carries the last generation phase of
epoch f-1. Open access positions 1..3 of epoch f-1 sampled its three sibling
phases. Position 0 sampled a different epoch and is excluded. Conditional on
a fixed mask, the coefficient below is the best affine predictor of endpoint
utility from the total occupied CTUs. With an adaptive mask it is a fixed
decision rule; it does not condition on all the policy's earlier observations.
"""

from math import exp, expm1, fsum, log1p, sqrt
from operator import index

import numpy as np

from .jf_crossframe_signal_v1 import COST_SCALE, _beta_group_probability
from .jf_generated_count_signal_v1 import CountCostModel
from .jf_industrial_mixed_access_v1 import DATA_SLOTS, RBS, SIGNATURES_PER_TILE
from .jf_industrial_mixed_flow_v1 import EVENT_DEVICES, SOURCE_FRAMES
from .jf_periodic_protection_cost_v1 import SLOT_PACKET_LIMIT


CTUS_PER_GROUP = RBS * SIGNATURES_PER_TILE


def _utility_difference(curve, population, p, r):
    """E[u(Y)] - E[u(Y)|one sibling CTU empty], with stable tail arithmetic."""
    # For an empty sibling, the target's conditional binomial rate is p/(1-r).
    # The two means can agree to machine precision. Instead take the
    # difference of each bin's probability from the exact log likelihood ratio.
    log_success_ratio = -np.log1p(-r)
    log_failure_ratio = np.log1p(-p*r / ((1.-r)*(1.-p)))
    probability = np.exp(population * np.log1p(-p))
    odds = p / (1.-p)
    difference = np.zeros_like(p)
    # The last bin collects the right tail. Centering utility at its value
    # eliminates the need to subtract near-one cumulative probabilities.
    for n, utility in enumerate(curve[:-1]):
        if n > population:
            break
        log_ratio = n*log_success_ratio + (population-n)*log_failure_ratio
        difference -= (utility-curve[-1]) * probability * np.expm1(log_ratio)
        probability *= ((population-n)/(n+1)) * odds
    return difference


def _occupancy_terms(population, mass_per_ctu, visible_ctus, utility_difference):
    """Return E[K] and Cov(utility,K)/Var(K), K = number of occupied CTUs."""
    if not visible_ctus or not population or not mass_per_ctu:
        return 0., 0.
    log_empty = population * log1p(-mass_per_ctu)
    q = exp(log_empty)
    busy_probability = -expm1(log_empty)
    mean = visible_ctus * busy_probability
    # Distinct empty indicators have covariance (1-2r)^N - (1-r)^(2N).
    # Compute it without subtracting two probabilities both nearly one.
    relative = mass_per_ctu / (1. - mass_per_ctu)
    pair_covariance = q*q * expm1(population * log1p(-relative*relative))
    variance = visible_ctus * (q*busy_probability + (visible_ctus-1)*pair_covariance)
    if variance <= 0.:
        raise ArithmeticError("Positive occupancy variance expected for this catalogue")
    covariance = visible_ctus * q * utility_difference
    return mean, covariance / variance


class PublicWaitModel:
    def __init__(self, calibration, family):
        self.family = family
        curve = CountCostModel(calibration, family)
        # Reuse the frozen per-n endpoint utility, tail handling and exactly
        # the same unrounded clock expectation as the registered cost model.
        self._clock = curve._clock_timely
        self._mass = np.array([_beta_group_probability(e) for e in range(SOURCE_FRAMES)])
        self._terms = {}
        if family == "beta":
            # For one sibling CTU of mass r to be empty, all N devices have
            # chosen outside it. Target trials stay N and p becomes p/(1-r).
            r = self._mass / CTUS_PER_GROUP
            differences = _utility_difference(curve._curve, EVENT_DEVICES, self._mass, r)
            for k in range(1, DATA_SLOTS):
                self._terms[k] = [_occupancy_terms(EVENT_DEVICES, float(ri), k*CTUS_PER_GROUP,
                                                   float(difference))
                                  for ri, difference in zip(r, differences)]

    def quote(self, frame, open_sibling_groups, busy_ctus):
        """Return (clock, public) integer micro-deliveries for frame's group 0.

        Only the actually open members of physical positions 1..3 from the
        immediately preceding frame contribute. busy_ctus is the count of
        nonempty CTUs (including collisions), not the count of senders.
        """
        f, k, busy = index(frame), index(open_sibling_groups), index(busy_ctus)
        if f < 0 or not 0 <= k < DATA_SLOTS or not 0 <= busy <= k*CTUS_PER_GROUP:
            raise ValueError("Invalid frame or observed occupancy")
        if not 1 <= f <= SOURCE_FRAMES:
            return 0, 0
        epoch = f-1
        base = float(self._clock[epoch])
        clock_cost = round(base*COST_SCALE)
        if not k or self.family == "poisson":
            return clock_cost, clock_cost
        mean, coefficient = self._terms[k][epoch]
        adjusted = min(SLOT_PACKET_LIMIT, max(0., base + coefficient*(busy-mean)))
        return clock_cost, round(adjusted*COST_SCALE)

    def count_bound(self):
        """Population-mean MSE reduction for count, not a delivery bound.

        The hypothetical observer knows the true counts in every earlier
        generation category, including the current epoch's three earlier
        phases, regardless of the applied access masks.
        """
        if self.family == "poisson":
            baseline = SOURCE_FRAMES * 10. / DATA_SLOTS
            removed = 0.
        else:
            prefix = 0.
            future = np.r_[np.cumsum((DATA_SLOTS*self._mass)[::-1])[::-1], 0.]
            variances, reductions = [], []
            for e, p in enumerate(self._mass):
                history_mass = prefix + (DATA_SLOTS-1)*p
                unseen_mass = p + future[e+1]
                history_mass = min(float(history_mass), 1.)
                variance = EVENT_DEVICES*p*(1.-p)
                fraction = history_mass*p / (unseen_mass*(1.-p))
                variances.append(variance)
                reductions.append(variance*min(1., fraction))
                prefix += DATA_SLOTS*p
            baseline, removed = fsum(variances), fsum(reductions)
        return dict(epochs=SOURCE_FRAMES, clock_sum_variance=baseline,
                    oracle_sum_variance_removed=removed, fraction_removed=removed/baseline,
                    rms_count_adjustment=sqrt(removed/SOURCE_FRAMES))
