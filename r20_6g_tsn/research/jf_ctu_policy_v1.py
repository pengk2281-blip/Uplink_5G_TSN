"""Predict next-group offered load from public busy CTUs and price signature transfers."""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from hashlib import sha256
from itertools import permutations
import json
import math

import numpy as np

from . import jf_industrial_mixed_access_v1 as air
from .jf_crossframe_signal_v1 import ARCHIVED, COST_SCALE, _beta_group_probability
from .jf_industrial_mixed_flow_v1 import EVENT_DEVICES, SOURCE_FRAMES, build_workload
from .jf_periodic_protection_cost_v1 import SLOT_PACKET_LIMIT


WIDTHS = (3, 4, 5)
SLOTS = tuple(range(air.DATA_SLOTS))


def _clock(family, horizon):
    if family not in ('beta', 'poisson'):
        raise ValueError(f'Unsupported family {family!r}')
    offered = [EVENT_DEVICES * _beta_group_probability(f) if family == 'beta' else 2.5
               for f in range(SOURCE_FRAMES)]
    return np.array([[offered[epoch] if 0 <= epoch < SOURCE_FRAMES else 0.0
                      for epoch in (f - 1, f, f, f)] for f in range(horizon)])


def _busy_mean(family, offered, width):
    """Mean occupied CTUs using the clock law and uniform random access."""
    size = width * air.RBS
    if family == 'beta':
        return -size * np.expm1(EVENT_DEVICES * np.log1p(-offered / (EVENT_DEVICES * size)))
    return -size * np.expm1(-offered / size)


def _probabilities(family, mean, tail):
    """Offered law at the new mean; the last probability includes all n >= tail."""
    if tail < 1:
        return [1.0]
    if family == 'beta':
        if mean == EVENT_DEVICES:
            return [0.0] * tail + [1.0]
        p = mean / EVENT_DEVICES
        chance = math.exp(EVENT_DEVICES * math.log1p(-p))
        odds = p / (1 - p)
    else:
        chance = math.exp(-mean)
    values = []
    for n in range(tail):
        values.append(chance)
        chance *= ((EVENT_DEVICES - n) * odds if family == 'beta' else mean) / (n + 1)
    values.append(max(0.0, 1.0 - math.fsum(values)))
    return values


def calibrate():
    """Only the old archived 8+4 pairs may contribute to this predictor."""
    from .jf_ctu_radio_v1 import run_event_groups

    manifest = ARCHIVED.read_bytes()
    pairs = json.loads(manifest)['pairs']
    roster = [('beta', 27111701+k, 37111701+k) for k in range(8)]
    roster += [('poisson', 27111801+k, 37111801+k) for k in range(4)]
    if sorted(roster) != sorted((p['family'], p['source_seed'], p['radio_seed']) for p in pairs):
        raise ValueError('Unexpected calibration sources')
    totals = {w: defaultdict(lambda: [0, 0]) for w in WIDTHS}
    slopes = {}
    for family in ('beta', 'poisson'):
        # For each width and previous group, accumulate x*x and x*y for all future groups.
        xx = np.zeros((3, 4)); xy = np.zeros((3, 4, 4))
        n_fit = 0
        for pair in (p for p in pairs if p['family'] == family):
            events = defaultdict(list)
            horizon = pair['frames']
            offered = np.zeros((horizon, 4), dtype=int)
            busy = np.zeros((horizon, 3, 4), dtype=int)
            for m in build_workload(family, pair['source_seed']):
                if m.kind == 'event':
                    f, s = air.access_frame_slot(m.ready_ns)
                    offered[f, s] += 1
                    events[f].append(m)
            # Each open group has one sample of each width under the same exogenous draws.
            count_reference = 0
            for f in range(horizon):
                for transfer in [None, *((s, (s + 1) % 4) for s in SLOTS)]:
                    _, stats, _ = run_event_groups(f, events[f], SLOTS, transfer, pair['radio_seed'])
                    for s in (SLOTS if transfer is None else transfer):
                        obs = stats[s]
                        w = obs.opened // air.RBS
                        timely = min(SLOT_PACKET_LIMIT, obs.decoded)
                        busy[f, w-3, s] = obs.opened - obs.idle
                        bin_row = totals[w][int(offered[f, s])]
                        bin_row[0] += 1
                        bin_row[1] += timely
                        if transfer is None:
                            count_reference += timely
            if (count_reference != pair['arms']['event_only']['event_good'] or
                    int(offered.sum()) != pair['event_total']):
                raise ValueError('All-open equal-width calibration disagrees with archived full endpoints')
            clock = _clock(family, horizon)
            y = offered[2:SOURCE_FRAMES] - clock[2:SOURCE_FRAMES]
            for j, w in enumerate(WIDTHS):
                x = busy[1:SOURCE_FRAMES-1, j] - _busy_mean(family, clock[1:SOURCE_FRAMES-1], w)
                xx[j] += np.sum(x*x, axis=0)
                xy[j] += x.T @ y
            n_fit += len(y)
        b = np.divide(xy, xx[:, :, None], out=np.zeros_like(xy), where=xx[:, :, None] != 0)
        slopes[family] = dict(coefficients=b.tolist(), sum_xy=xy.tolist(), sum_xx=xx.tolist(),
                              frames=n_fit)
    bins = {str(w): {str(n): dict(groups=int(v[0]), timely=int(v[1])) for n,v in rows.items()}
            for w,rows in totals.items()}
    return dict(calibration_sources=roster, archive_sha256=sha256(manifest).hexdigest(),
                offered_bins=bins, slopes=slopes, scale=COST_SCALE)


class Policy:
    def __init__(self, model, family, horizon):
        self.family = family
        self.clock = _clock(family, horizon)
        self.slope = np.array(model['slopes'][family]['coefficients'])
        tables = model['offered_bins']
        tail = max(int(n) for bins in tables.values() for n in bins)
        curves = []
        for w in WIDTHS:
            bins = {int(n): v for n, v in tables[str(w)].items()}
            curve = []
            for n in range(tail + 1):
                row = bins[min(bins, key=lambda j: (abs(j - n), j))]
                curve.append(row['timely'] / row['groups'])
            curves.append(curve)
        self.curves = np.array(curves)
        self._tail = tail

    def choose_transfer(self, frame, open_slots, previous_obs):
        if not 0 <= frame < len(self.clock):
            raise ValueError('Frame outside public calendar')
        ordered = sorted(open_slots)
        if len(set(ordered)) != len(ordered) or any(s not in SLOTS for s in ordered):
            raise ValueError('Invalid open-slot list')
        if isinstance(previous_obs, Mapping):
            previous = previous_obs.items()
        else:
            previous = enumerate(previous_obs if previous_obs is not None else ())
        corrections = []
        observed_mask = 0
        for u, obs in previous:
            if obs is None:
                continue
            if (frame == 0 or u not in SLOTS or obs.slot != u or obs.opened not in (12,16,20)
                    or not 0 <= obs.idle <= obs.opened
                    or obs.visible_ns != (frame-1)*air.FRAME_NS + air.OBSERVATION_OFFSET_NS
                    or obs.visible_ns >= (frame-1)*air.FRAME_NS + air.FREEZE_OFFSET_NS):
                raise ValueError('Invalid or unavailable public observation')
            w = obs.opened // air.RBS
            busy_expected = _busy_mean(self.family, self.clock[frame-1, u], w)
            corrections.append(self.slope[w-3, u] * (obs.opened - obs.idle - busy_expected))
            observed_mask |= 1 << u
        clock = self.clock[frame]
        adjusted = clock + (np.mean(corrections, axis=0) if corrections else 0.0)
        forecast = np.where(clock > 0, np.clip(adjusted, 0.0, EVENT_DEVICES), 0.0)
        marginals = []
        for mean in forecast:
            probs = _probabilities(self.family, float(mean), self._tail)
            u3, u4, u5 = self.curves @ probs
            marginals.append((u4-u3, u5-u4))
        best = None
        gain = 0
        for donor, receiver in permutations(ordered, 2):
            candidate = round(float(marginals[receiver][1] - marginals[donor][0]) * COST_SCALE)
            if candidate > gain:
                best, gain = (donor, receiver), candidate
        audit = dict(baseline_load=clock.tolist(), forecast_load=forecast.tolist(),
                     previous_open_mask=observed_mask, gain_micro=gain,
                     marginal_micro=[[round(float(v)*COST_SCALE) for v in row] for row in marginals])
        return best, audit
