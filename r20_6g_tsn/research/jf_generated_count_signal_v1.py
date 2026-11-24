"""Per-group expected timely event counts with a privileged prefix count.

The supplied count is the number generated, irrespective of their access,
radio or TSN outcome. Two successive prefix counts reveal the latest epoch's
total, but not its individual event phases or identities. All future rows of
a forecast use the same freeze's information.
"""
from __future__ import annotations

from operator import index

import numpy as np

from .jf_crossframe_signal_v1 import COST_SCALE, _beta_group_probability, _offered_probabilities
from .jf_industrial_mixed_access_v1 import DATA_SLOTS
from .jf_industrial_mixed_flow_v1 import EVENT_DEVICES, SOURCE_FRAMES


class CountCostModel:
    def __init__(self, calibration, family, horizon=SOURCE_FRAMES + 3):
        self.horizon = index(horizon)
        if family not in ("beta", "poisson") or self.horizon < 1:
            raise ValueError("Invalid source family or horizon")
        self.family = family
        bins = calibration["offered_bins"]
        observed = [n for n, row in enumerate(bins) if row["groups"]]
        if not observed:
            raise ValueError("No calibrated group counts")
        # Match the clock model's missing-bin, tie and right-tail conventions.
        curve = []
        for n in range(len(bins)):
            row = bins[min(observed, key=lambda j: (abs(j - n), j))]
            curve.append(row["timely"] / row["groups"])
        self._curve = np.array(curve)
        self._mass = np.array([_beta_group_probability(f) for f in range(SOURCE_FRAMES)])
        epoch_mass = DATA_SLOTS * self._mass
        # Accumulate from the right: 1 - F at the end loses accuracy.
        self._future = np.r_[np.cumsum(epoch_mass[::-1])[::-1], 0.]
        self._clock_timely = np.array([_offered_probabilities(family, f, len(curve) - 1)
                                       for f in range(SOURCE_FRAMES)]) @ self._curve
        self._clock_means = (EVENT_DEVICES * self._mass if family == "beta"
                             else np.full(SOURCE_FRAMES, 10. / DATA_SLOTS))

    def _binomial_timely(self, trials, probabilities):
        """Expected calibrated utility at binomial counts, capped at last bin."""
        probabilities = np.asarray(probabilities, dtype=float)
        mass = np.exp(trials * np.log1p(-probabilities))
        odds = probabilities / (1. - probabilities)
        last = len(self._curve) - 1
        result = np.zeros_like(probabilities)
        subtotal = np.zeros_like(probabilities)
        for k in range(min(trials + 1, last)):
            result += mass * self._curve[k]
            subtotal += mass
            mass *= ((trials - k) / (k + 1)) * odds
        if trials >= last:
            result += np.maximum(0., 1. - subtotal) * self._curve[last]
        return result

    def _group_values(self, decision_frame, cumulative_count, start, stop, previous_epoch_count, mode, means):
        decision, count = index(decision_frame), index(cumulative_count)
        previous_count = index(previous_epoch_count)
        if mode not in ("clock", "remaining", "carry", "both"):
            raise ValueError("Unknown count model")
        if not 0 <= decision <= start < stop <= self.horizon:
            raise ValueError("Requested frame outside the future planning window")
        passed = min(decision, SOURCE_FRAMES)
        if (not 0 <= previous_count <= count or (passed == 0 and count != 0) or
                (decision == 1 and count != previous_count) or
                (decision > SOURCE_FRAMES and previous_count != 0)):
            raise ValueError("Count incompatible with the generation clock")
        if self.family == "beta" and (count > EVENT_DEVICES or
                                       (passed == SOURCE_FRAMES and count != EVENT_DEVICES)):
            raise ValueError("Count incompatible with finite device population")
        # Group 0 of frame t carries the last generation phase from epoch t-1.
        # Groups 1..3 carry the first three phases generated in epoch t.
        epochs = np.arange(start - 1, stop)
        valid = (epochs >= 0) & (epochs < SOURCE_FRAMES)
        past = valid & (epochs < passed)
        future = valid & (epochs >= passed)
        values = np.zeros(len(epochs))
        clock = self._clock_means if means else self._clock_timely
        values[valid] = clock[epochs[valid]]
        if mode in ("carry", "both") and np.any(past):
            p = 1. / DATA_SLOTS
            values[past] = previous_count * p if means else self._binomial_timely(previous_count, p)
        if self.family == "beta" and mode in ("remaining", "both") and np.any(future):
            p = self._mass[epochs[future]] / self._future[passed]
            remaining = EVENT_DEVICES - count
            values[future] = remaining * p if means else self._binomial_timely(remaining, p)
        rows = np.repeat(values[1:, None], DATA_SLOTS, axis=1)
        rows[:, 0] = values[:-1]
        return rows

    def window_costs(self, decision_frame, cumulative_count, stop_frame, *, previous_epoch_count, mode):
        """Integer micro-delivery costs for [decision_frame, stop_frame)."""
        values = self._group_values(decision_frame, cumulative_count, index(decision_frame),
                                    index(stop_frame), previous_epoch_count, mode, means=False)
        return np.rint(values * COST_SCALE).astype(int)

    def costs(self, decision_frame, cumulative_count, target_frame, *, previous_epoch_count, mode):
        """Integer micro-delivery costs for all four positions of a single frame."""
        target = index(target_frame)
        values = self._group_values(decision_frame, cumulative_count, target, target + 1,
                                    previous_epoch_count, mode, means=False)
        return tuple(np.rint(values[0] * COST_SCALE).astype(int))

    def offered_means(self, decision_frame, cumulative_count, target_frame, *, previous_epoch_count, mode):
        """Expected offered counts before wireless contention, for inspection."""
        target = index(target_frame)
        return tuple(self._group_values(decision_frame, cumulative_count, target, target + 1,
                                        previous_epoch_count, mode, means=True)[0])
