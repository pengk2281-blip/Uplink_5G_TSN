"""Public clock estimate of the timely yield at the next open event group."""
from __future__ import annotations

from functools import lru_cache
from math import exp, isfinite

import numpy as np

from . import jf_industrial_mixed_access_v1 as air
from .jf_crossframe_signal_v1 import _beta_group_probability
from .jf_industrial_mixed_flow_v1 import (
    EVENT_DEVICES, FRAME_BYTES, MS_NS, SOURCE_FRAMES, WIRE_NS_PER_BIT, WIRE_OVERHEAD_BYTES,
    Message, earliest_completion_ns,
)
from .jf_periodic_public_packing_v1 import GROUP_CAPACITY


# Two full frames of closures already span an event's complete lifetime.
MAX_GAP = 2 * air.DATA_SLOTS
EVENT_LIFETIME_NS = 2 * MS_NS


def _group_start(group):
    frame, slot = divmod(group, air.DATA_SLOTS)
    return frame * air.FRAME_NS + slot * air.SLOT_NS


class SpillModel:
    """Predict aggregate group yield, never reading a UE queue or an evaluation source.

    Both arms use the same opened-group response learned on old all-open traffic.
    Holding and deadline eligibility use the original generation times. Among
    attempts, the allocation of decoded and admitted places to age cohorts is
    approximated by their expected shares; actual replay uses real IDs and SIC.
    """

    def __init__(self, family, horizon, calibration):
        if family not in ('beta', 'poisson') or horizon < 1:
            raise ValueError('unknown source family or empty horizon')
        bins = calibration['offered_bins']
        observed = [n for n, row in enumerate(bins) if row['groups'] > 0]
        curves = []
        for count in range(len(bins)):
            # Same nearest observed bin (lower on ties) and final overflow bin
            # as the original cost calibration.
            row = bins[min(observed, key=lambda n: (abs(n - count), n))]
            curves.append((row['timely'] / row['groups'], row['decoded'] / row['groups']))
        self._curves = tuple(curves)

        per_cohort = [EVENT_DEVICES * _beta_group_probability(frame) if family == 'beta'
                      else 10.0 / air.DATA_SLOTS for frame in range(SOURCE_FRAMES)]
        groups = horizon * air.DATA_SLOTS
        self._alive = np.zeros((groups, MAX_GAP + 1))
        self._timely_share = np.zeros_like(self._alive)
        service = Message('public-event', 'event', 0, 0, 0, EVENT_LIFETIME_NS, FRAME_BYTES)
        last_serial = (GROUP_CAPACITY - 1) * (FRAME_BYTES + WIRE_OVERHEAD_BYTES) * 8 * WIRE_NS_PER_BIT
        for group in range(groups):
            frame, slot = divmod(group, air.DATA_SLOTS)
            now = _group_start(group)
            first_tail = earliest_completion_ns(service, air.gateway_ingress_ns(frame, slot * air.RBS))
            alive = timely = 0.0
            for gap in range(MAX_GAP + 1):
                # Nominal opportunity j serves arrivals generated in data slot j-1.
                nominal = group - gap
                if 1 <= nominal <= SOURCE_FRAMES * air.DATA_SLOTS:
                    deadline = _group_start(nominal - 1) + EVENT_LIFETIME_NS
                    rate = per_cohort[(nominal - 1) // air.DATA_SLOTS]
                    if now < deadline:
                        alive += rate
                    if first_tail <= deadline:
                        if first_tail + last_serial > deadline:
                            raise ValueError('service order affects cohort deadline; revisit the estimate')
                        timely += rate
                self._alive[group, gap] = alive
                self._timely_share[group, gap] = timely / alive if alive else 0.0

        # Precompute the entire static service table with the capped Poisson
        # distribution. A mean near zero retains its small positive first bin.
        mass = np.exp(-self._alive)
        cumulative = np.zeros_like(mass)
        self._timely = np.zeros_like(mass)
        self._decoded = np.zeros_like(mass)
        for n, (end, dec) in enumerate(curves[:-1]):
            cumulative += mass
            self._timely += mass * end
            self._decoded += mass * dec
            mass = mass * self._alive / (n + 1)
        tail = np.maximum(0.0, 1.0 - cumulative)
        self._timely = (self._timely + curves[-1][0] * tail) * self._timely_share
        self._decoded += curves[-1][1] * tail

    @lru_cache(maxsize=8192)
    def _scaled_response(self, mean):
        if not isfinite(mean) or mean < 0:
            raise ValueError('scaled offered load must be finite and nonnegative')
        mass = exp(-mean)
        cumulative = timely = decoded = 0.0
        for n, (end, dec) in enumerate(self._curves[:-1]):
            cumulative += mass
            timely += mass * end
            decoded += mass * dec
            mass *= mean / (n + 1)
        tail = max(0.0, 1.0 - cumulative)
        return timely + tail * self._curves[-1][0], decoded + tail * self._curves[-1][1]

    def mean_eligible(self, group, gap):
        """Mean still eligible to transmit at this group's start."""
        return float(self._alive[group, gap])

    def reward(self, group, gap, scale=1.0):
        """Expected end-to-end timely event count for opening this group."""
        if scale == 1.0:
            return float(self._timely[group, gap])
        timely, _ = self._scaled_response(self.mean_eligible(group, gap) * scale)
        return timely * float(self._timely_share[group, gap])

    def expected_decoded(self, group, gap, scale=1.0):
        if scale == 1.0:
            return float(self._decoded[group, gap])
        return self._scaled_response(self.mean_eligible(group, gap) * scale)[1]
