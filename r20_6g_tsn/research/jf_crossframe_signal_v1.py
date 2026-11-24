"""Clock and causal one-frame cost estimates for isolated periodic reservations."""
from __future__ import annotations

import json
import math
from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Mapping

import numpy as np

from .jf_industrial_mixed_access_v1 import DATA_SLOTS, RBS, SIGNATURES_PER_TILE
from .jf_industrial_mixed_flow_v1 import EVENT_DEVICES, SOURCE_FRAMES, build_workload
from .jf_periodic_protection_cost_v1 import SLOT_PACKET_LIMIT, simulate_cost


COST_SCALE = 1_000_000
ARCHIVED = Path(__file__).resolve().parents[1] / "artifacts/jf_periodic_protection_cost_v1/comparison.json"


def _beta_group_probability(epoch):
    # Three-point Gauss-Legendre integrates the degree-five Beta(3,4)
    # density exactly, avoiding subtraction of near-identical tail CDFs.
    midpoint = (epoch + 0.5) / SOURCE_FRAMES
    width = 0.5 / SOURCE_FRAMES
    offset = math.sqrt(3.0 / 5.0) * width
    def density(x):
        return 60.0 * x**2 * (1.0 - x)**3
    integral = width * (5 * density(midpoint - offset) + 8 * density(midpoint)
                        + 5 * density(midpoint + offset)) / 9.0
    return integral / DATA_SLOTS


def _offered_probabilities(family, epoch, last_bin):
    """Return probabilities P(N=0), ..., P(N>=last_bin) at one open group."""
    if family == "beta":
        p = _beta_group_probability(epoch)
        chance = math.exp(EVENT_DEVICES * math.log1p(-p))
        odds = p / (1.0 - p)
    elif family == "poisson":
        rate = 10.0 / DATA_SLOTS
        chance = math.exp(-rate)
    else:
        raise ValueError(f"Unknown source family {family}")
    probabilities = []
    for n in range(last_bin):
        probabilities.append(chance)
        ratio = (EVENT_DEVICES - n) * odds if family == "beta" else rate
        chance *= ratio / (n + 1)
    probabilities.append(max(0.0, 1.0 - math.fsum(probabilities)))
    return probabilities


def _clock_arrays(model, family, horizon):
    bins = model["offered_bins"]
    observed = [n for n, row in enumerate(bins) if row["groups"]]
    transfer = []
    for n in range(len(bins)):
        nearest = min(observed, key=lambda k: (abs(k - n), k))
        row = bins[nearest]
        transfer.append([row["timely"] / row["groups"], row["decoded"] / row["groups"]])
    probabilities = [_offered_probabilities(family, f, len(bins) - 1)
                     for f in range(min(SOURCE_FRAMES, horizon))]
    expected = np.asarray(probabilities) @ np.asarray(transfer)
    epochs = np.arange(horizon)[:, None] - (np.arange(DATA_SLOTS) == 0)[None, :]
    active = (epochs >= 0) & (epochs < SOURCE_FRAMES)
    values = np.zeros((horizon, DATA_SLOTS, 2))
    values[active] = expected[epochs[active]]
    return values[:, :, 0], values[:, :, 1], active


@dataclass
class ClockProfile:
    costs: list
    expected_timely: np.ndarray
    expected_decoded: np.ndarray
    active: np.ndarray
    slopes: dict

    def current_costs(self, frame: int, previous_open_decodes: Mapping[int, int]):
        """Only counts from actually open, feedback-complete groups of frame-1."""
        if not 0 <= frame < len(self.costs):
            raise IndexError(frame)
        if not previous_open_decodes:
            return self.costs[frame]
        if frame == 0:
            raise ValueError("No preceding feedback exists at the first decision")
        slots = sorted(previous_open_decodes)
        if any(s not in range(DATA_SLOTS) or not 0 <= previous_open_decodes[s] <= RBS * SIGNATURES_PER_TILE
               for s in slots):
            raise ValueError("Invalid public group decode count")
        mask = sum(1 << s for s in slots)
        residual = sum(previous_open_decodes[s] - self.expected_decoded[frame - 1, s]
                       for s in slots) / len(slots)
        correction = self.slopes[str(mask)]["slope"] * residual
        adjusted = np.clip(self.expected_timely[frame] + correction, 0.0, SLOT_PACKET_LIMIT)
        return np.rint(np.where(self.active[frame], adjusted, 0.0) * COST_SCALE).astype(int).tolist()


def make_clock_profile(model, family, horizon):
    timely, decoded, active = _clock_arrays(model, family, horizon)
    return ClockProfile(np.rint(timely * COST_SCALE).astype(int).tolist(),
                        timely, decoded, active, model["slopes"][family])


def calibrate_public_signal():
    """Fit both signals using only the explicitly identified previous development sources."""
    archive_bytes = ARCHIVED.read_bytes()
    pairs = json.loads(archive_bytes)["pairs"]
    expected_keys = {("beta", 27111701 + k, 37111701 + k) for k in range(8)}
    expected_keys.update(("poisson", 27111801 + k, 37111801 + k) for k in range(4))
    actual_keys = {(p["family"], p["source_seed"], p["radio_seed"]) for p in pairs}
    if expected_keys != actual_keys or len(pairs) != len(expected_keys):
        raise ValueError("Calibration source roster does not match the registered prior 12 pairs")
    totals = defaultdict(lambda: np.zeros(3, dtype=np.int64))
    records = defaultdict(list)
    for pair in pairs:
        horizon = pair["frames"]
        workload = build_workload(pair["family"], pair["source_seed"])
        calendar = [dict(frame=f, directed=[]) for f in range(horizon)]
        outcomes = simulate_cost(workload, pair["radio_seed"], calendar, "event_only").outcomes
        groups = np.zeros((horizon, DATA_SLOTS, 3), dtype=np.int64)
        for msg in outcomes.values():
            if msg["kind"] == "event":
                group = groups[msg["tx_frame"], msg["tx_tile"] // RBS]
                group[0] += 1
                group[1] += int(msg["timely"])
                group[2] += int(msg["gateway_ns"] is not None)
        if (groups[:, :, 0].sum() != pair["event_total"] or
                groups[:, :, 1].sum() != pair["arms"]["event_only"]["event_good"]):
            raise ValueError("Calibration replay differs from archived all-open totals")
        for count, timely, decoded in groups.reshape((-1, 3)):
            totals[int(count)] += (1, timely, decoded)
        records[pair["family"]].append(groups)
    bins = [dict(zip(("groups", "timely", "decoded"), map(int, totals[n])))
            for n in range(max(totals) + 1)]
    model = {"offered_bins": bins, "slopes": {}, "cost_scale": COST_SCALE,
             "calibration_sources": sorted(actual_keys), "archive_sha256": sha256(archive_bytes).hexdigest()}
    for family, traces in records.items():
        clock_t, clock_d, _ = _clock_arrays(model, family, SOURCE_FRAMES)
        timely = np.stack([tr[2:SOURCE_FRAMES, :, 1] for tr in traces])
        decoded = np.stack([tr[1:SOURCE_FRAMES-1, :, 2] for tr in traces])
        errors = (timely - clock_t[2:]).mean(axis=2)
        deviations = decoded - clock_d[1:-1]
        coefficients = {}
        for mask in range(1, 1 << DATA_SLOTS):
            slots = [s for s in range(DATA_SLOTS) if mask & (1 << s)]
            x = deviations[:, :, slots].mean(axis=2)
            sum_xy = float((x * errors).sum())
            sum_xx = float((x * x).sum())
            coefficients[str(mask)] = {"pairs": errors.size, "sum_xy": sum_xy, "sum_xx": sum_xx,
                                       "slope": sum_xy / sum_xx if sum_xx else 0.0}
        model["slopes"][family] = coefficients
    return model
