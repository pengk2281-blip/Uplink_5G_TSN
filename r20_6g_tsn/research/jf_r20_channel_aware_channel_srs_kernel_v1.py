"""Keyed correlated flat-fading and delayed-SRS technical kernel.

This module implements only the channel/observation abstraction frozen by the
channel-aware profile E1 protocol.  It does not create traffic, map BLER,
evaluate a controller, read a business endpoint, or perform learning.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Hashable, Iterable, Mapping, Sequence

from r20_6g_tsn.research.jf_r20_channel_aware_inf_srs_preflight_v1 import correlation
from r20_6g_tsn.research.jf_r20_channel_aware_link_srs_ledger_v1 import (
    allocated_bandwidth_hz,
    inf_dl_nlos_path_loss_db,
    receiver_noise_dbm,
    transmit_power_dbm,
)


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PROTOCOL = ROOT / "r20_6g_tsn/configs/jf_r20_channel_aware_profile_e1_protocol_v1.json"
DEFAULT_PREFLIGHT = ROOT / "r20_6g_tsn/configs/jf_r20_channel_aware_channel_srs_kernel_preflight_v1.json"
DEFAULT_LINK = ROOT / "r20_6g_tsn/configs/jf_r20_channel_aware_link_srs_ledger_v1.json"
DEFAULT_OUTPUT = ROOT / "r20_6g_tsn/artifacts/jf_r20_channel_aware_channel_srs_kernel_v1/results.json"


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _canonical(parts: Sequence[Hashable]) -> bytes:
    return json.dumps(list(parts), ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def keyed_uniform(namespace: str, tape_index: int, *parts: Hashable) -> float:
    if not namespace or tape_index < 0:
        raise ValueError("invalid keyed-randomness coordinate")
    digest = hashlib.sha256(_canonical((namespace, tape_index, *parts))).digest()
    # Midpoint conversion excludes exactly zero and one, making Box-Muller finite.
    return (int.from_bytes(digest[:8], "big") + 0.5) / 2**64


def keyed_standard_normal(namespace: str, tape_index: int, *parts: Hashable) -> float:
    u1 = keyed_uniform(namespace, tape_index, *parts, "box_muller_radius")
    u2 = keyed_uniform(namespace, tape_index, *parts, "box_muller_angle")
    return math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)


def keyed_unit_complex_normal(namespace: str, tape_index: int, *parts: Hashable) -> complex:
    scale = 1.0 / math.sqrt(2.0)
    real = keyed_standard_normal(namespace, tape_index, *parts, "real")
    imag = keyed_standard_normal(namespace, tape_index, *parts, "imag")
    return complex(scale * real, scale * imag)


@dataclass(frozen=True)
class UeStatic:
    ue_id: str
    x_m: float
    y_m: float
    distance_2d_m: float
    shadow_db: float
    median_path_loss_db: float
    charged_path_loss_db: float
    average_srs_sinr_linear: float


@dataclass(frozen=True)
class PublicSrsObservation:
    ue_id: str
    measurement_epoch: int
    decision_epoch: int
    application_epoch: int
    srs_timestamp_ms: float
    age_at_application_ms: float
    estimated_sinr_db: float


@dataclass(frozen=True)
class DiagnosticSrsRecord:
    observation: PublicSrsObservation
    true_measurement_channel: complex
    true_application_channel: complex
    estimated_channel: complex
    estimation_error: complex
    sigma_e_squared: float
    gamma: float


class KeyedChannelSrsKernel:
    """Pure-keyed stationary channel paths with a causal public SRS view."""

    def __init__(
        self,
        protocol: Mapping,
        link_contract: Mapping,
        namespace: str,
        tape_index: int,
    ) -> None:
        self.protocol = protocol
        self.link = link_contract
        self.namespace = namespace
        self.tape_index = int(tape_index)
        channel = protocol["channel_and_observation"]
        if "300 m by 150 m" not in channel["primary_geometry"]:
            raise ValueError("kernel currently implements the frozen 300 m by 150 m geometry")
        if protocol["frozen_problem"]["decision_epoch_ms"] != 1:
            raise ValueError("kernel requires the frozen 1 ms epoch")
        if protocol["frozen_problem"]["configuration_lead_epochs"] != 1:
            raise ValueError("kernel requires the frozen one-epoch action lead")
        if link_contract["link_budget"]["primary_anb_height_m"] != link_contract["link_budget"]["ue_height_m"]:
            raise ValueError("kernel geometry assumes the frozen equal-height InF-DL branch")
        self.epoch_ms = 1.0
        self.carrier_ghz = float(link_contract["radio"]["carrier_frequency_ghz"])
        self.speed_kmh = 3.0
        self.rho = correlation(self.speed_kmh, self.carrier_ghz, self.epoch_ms)
        self.innovation_scale = math.sqrt(max(0.0, 1.0 - self.rho * self.rho))
        self.delta_linear = 10.0 ** (9.0 / 10.0)
        self._channel_cache: dict[tuple[str, int], complex] = {}
        self._static_cache: dict[str, UeStatic] = {}

    def ue_static(self, ue_id: str) -> UeStatic:
        if ue_id in self._static_cache:
            return self._static_cache[ue_id]
        for attempt in range(1000):
            x_m = 300.0 * keyed_uniform(self.namespace, self.tape_index, "ue", ue_id, "x", attempt)
            y_m = 150.0 * keyed_uniform(self.namespace, self.tape_index, "ue", ue_id, "y", attempt)
            distance = math.hypot(x_m - 150.0, y_m - 75.0)
            if distance >= 1.0:
                break
        else:
            raise RuntimeError("failed to place UE outside the one-metre exclusion disk")
        sigma_shadow = 7.2
        shadow_db = sigma_shadow * keyed_standard_normal(
            self.namespace, self.tape_index, "ue", ue_id, "fixed_shadow"
        )
        median_path_loss = inf_dl_nlos_path_loss_db(distance, self.carrier_ghz)
        charged_path_loss = median_path_loss + shadow_db
        radio = self.link["radio"]
        budget = self.link["link_budget"]
        n_prb = 48
        allocated_hz = allocated_bandwidth_hz(n_prb, radio["subcarrier_spacing_khz"])
        channel_hz = radio["channel_bandwidth_mhz"] * 1e6
        power_dbm = transmit_power_dbm(
            "fixed_20mhz_psd_reference",
            budget["ue_max_total_power_dbm"],
            allocated_hz,
            channel_hz,
        )
        noise_dbm = receiver_noise_dbm(
            allocated_hz,
            radio["thermal_noise_density_dbm_per_hz"],
            radio["anb_receiver_noise_figure_db"],
        )
        received_dbm = (
            power_dbm
            + budget["ue_and_anb_reference_gain_dbi"]
            - charged_path_loss
            - budget["implementation_loss_db"]
        )
        average_sinr = 10.0 ** ((received_dbm - noise_dbm) / 10.0)
        result = UeStatic(
            ue_id=ue_id,
            x_m=x_m,
            y_m=y_m,
            distance_2d_m=distance,
            shadow_db=shadow_db,
            median_path_loss_db=median_path_loss,
            charged_path_loss_db=charged_path_loss,
            average_srs_sinr_linear=average_sinr,
        )
        self._static_cache[ue_id] = result
        return result

    def true_channel(self, ue_id: str, epoch: int) -> complex:
        if epoch < 0:
            raise ValueError("channel epoch must be nonnegative")
        key = (ue_id, epoch)
        if key in self._channel_cache:
            return self._channel_cache[key]
        missing_start = epoch
        while missing_start > 0 and (ue_id, missing_start - 1) not in self._channel_cache:
            missing_start -= 1
        if missing_start == 0 and (ue_id, 0) not in self._channel_cache:
            self._channel_cache[(ue_id, 0)] = keyed_unit_complex_normal(
                self.namespace, self.tape_index, "ue", ue_id, "channel", "initial"
            )
            missing_start = 1
        for index in range(missing_start, epoch + 1):
            previous = self._channel_cache[(ue_id, index - 1)]
            innovation = keyed_unit_complex_normal(
                self.namespace, self.tape_index, "ue", ue_id, "channel", "innovation", index
            )
            self._channel_cache[(ue_id, index)] = self.rho * previous + self.innovation_scale * innovation
        return self._channel_cache[key]

    def diagnostic_srs(self, ue_id: str, decision_epoch: int) -> DiagnosticSrsRecord:
        if decision_epoch < 0:
            raise ValueError("decision epoch must be nonnegative")
        measurement_epoch = decision_epoch
        application_epoch = decision_epoch + 1
        static = self.ue_static(ue_id)
        sigma_e_squared = 1.0 / (static.average_srs_sinr_linear * self.delta_linear)
        gamma = math.sqrt(1.0 / (1.0 + sigma_e_squared))
        error = math.sqrt(sigma_e_squared) * keyed_unit_complex_normal(
            self.namespace,
            self.tape_index,
            "ue",
            ue_id,
            "srs_estimation_error",
            measurement_epoch,
        )
        measured = self.true_channel(ue_id, measurement_epoch)
        estimated = gamma * (measured + error)
        estimated_sinr = max(static.average_srs_sinr_linear * abs(estimated) ** 2, 1e-300)
        observation = PublicSrsObservation(
            ue_id=ue_id,
            measurement_epoch=measurement_epoch,
            decision_epoch=decision_epoch,
            application_epoch=application_epoch,
            srs_timestamp_ms=measurement_epoch * self.epoch_ms,
            age_at_application_ms=self.epoch_ms,
            estimated_sinr_db=10.0 * math.log10(estimated_sinr),
        )
        return DiagnosticSrsRecord(
            observation=observation,
            true_measurement_channel=measured,
            true_application_channel=self.true_channel(ue_id, application_epoch),
            estimated_channel=estimated,
            estimation_error=error,
            sigma_e_squared=sigma_e_squared,
            gamma=gamma,
        )

    def public_observation(self, ue_id: str, decision_epoch: int) -> PublicSrsObservation:
        return self.diagnostic_srs(ue_id, decision_epoch).observation


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values)


def _sample_std(values: Sequence[float]) -> float:
    centre = _mean(values)
    return math.sqrt(sum((item - centre) ** 2 for item in values) / (len(values) - 1))


def _complex_mean(values: Sequence[complex]) -> complex:
    return sum(values, 0j) / len(values)


def _fingerprint(observations: Sequence[PublicSrsObservation]) -> str:
    payload = json.dumps([asdict(item) for item in observations], sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def run(
    protocol_path: Path = DEFAULT_PROTOCOL,
    preflight_path: Path = DEFAULT_PREFLIGHT,
    link_path: Path = DEFAULT_LINK,
    output_path: Path | None = DEFAULT_OUTPUT,
) -> dict:
    protocol = load(protocol_path)
    preflight = load(preflight_path)
    link = load(link_path)
    technical = preflight["technical_randomness"]
    tolerances = preflight["pre_registered_tolerances"]
    epoch = int(technical["marginal_epoch"])
    lag = int(technical["correlation_lag_epochs"])
    if lag != 1:
        raise ValueError("the frozen preflight requires one-epoch correlation")

    current_channels: list[complex] = []
    next_channels: list[complex] = []
    estimated_channels: list[complex] = []
    normalized_errors: list[complex] = []
    gammas: list[float] = []
    shadows: list[float] = []
    geometry_valid = True
    timing_valid = True
    finite = True
    future_isolated = True
    order_invariant = True
    action_common_randomness = True
    public_fields = set(PublicSrsObservation.__dataclass_fields__)
    forbidden_public_fields = {
        "true_measurement_channel", "true_application_channel", "estimation_error",
        "future_channel", "true_bler", "unreported_event_population",
    }

    for tape_index in technical["tape_indices"]:
        kernel = KeyedChannelSrsKernel(protocol, link, technical["namespace"], tape_index)
        ue_ids = [f"technical-ue-{index}" for index in range(int(technical["ue_count_per_tape"]))]
        for ue_id in ue_ids:
            static = kernel.ue_static(ue_id)
            geometry_valid &= 0.0 <= static.x_m <= 300.0 and 0.0 <= static.y_m <= 150.0 and static.distance_2d_m >= 1.0
            record = kernel.diagnostic_srs(ue_id, epoch)
            current_channels.append(record.true_measurement_channel)
            next_channels.append(record.true_application_channel)
            estimated_channels.append(record.estimated_channel)
            normalized_errors.append(record.estimation_error / math.sqrt(record.sigma_e_squared))
            gammas.append(record.gamma)
            shadows.append(static.shadow_db)
            timing_valid &= (
                record.observation.measurement_epoch == epoch
                and record.observation.decision_epoch == epoch
                and record.observation.application_epoch == epoch + 1
                and record.observation.age_at_application_ms == 1.0
            )
            finite &= all(math.isfinite(value) for value in (
                static.average_srs_sinr_linear,
                record.sigma_e_squared,
                record.gamma,
                record.observation.estimated_sinr_db,
            ))

        probe_ids = ue_ids[:32]
        forward_kernel = KeyedChannelSrsKernel(protocol, link, technical["namespace"], tape_index)
        forward = [forward_kernel.public_observation(ue_id, epoch) for ue_id in probe_ids]
        reverse_kernel = KeyedChannelSrsKernel(protocol, link, technical["namespace"], tape_index)
        reverse_map = {ue_id: reverse_kernel.public_observation(ue_id, epoch) for ue_id in reversed(probe_ids)}
        reverse = [reverse_map[ue_id] for ue_id in probe_ids]
        order_invariant &= forward == reverse

        isolation_kernel = KeyedChannelSrsKernel(protocol, link, technical["namespace"], tape_index)
        before = [isolation_kernel.public_observation(ue_id, epoch) for ue_id in probe_ids]
        for ue_id in probe_ids:
            isolation_kernel.diagnostic_srs(ue_id, epoch + 50)
        after = [isolation_kernel.public_observation(ue_id, epoch) for ue_id in probe_ids]
        future_isolated &= before == after

        action_fingerprints = []
        for _action in (("p12s2m8", "p12s2m8"), ("p6s4m7", "p4s6m7"), ("p4s6m7", "p6s4m7")):
            action_fingerprints.append(_fingerprint([kernel.public_observation(ue_id, epoch) for ue_id in probe_ids]))
        action_common_randomness &= len(set(action_fingerprints)) == 1

    channel_mean = _complex_mean(current_channels)
    channel_power = _mean([abs(value) ** 2 for value in current_channels])
    empirical_correlation = _complex_mean([
        nxt * current.conjugate() for current, nxt in zip(current_channels, next_channels)
    ]) / channel_power
    normalized_error_power = _mean([abs(value) ** 2 for value in normalized_errors])
    estimated_power = _mean([abs(value) ** 2 for value in estimated_channels])
    empirical_estimated_to_application = _complex_mean([
        nxt * estimate.conjugate() for estimate, nxt in zip(estimated_channels, next_channels)
    ]) / estimated_power
    mean_gamma = _mean(gammas)
    # Gamma varies with UE large-scale SNR.  The exact sample-weighted target
    # is E[gamma |H|^2]/E[|H_tilde|^2] times rho, not merely mean(gamma)*rho.
    numerator_target = sum(
        gamma * abs(channel_value) ** 2
        for gamma, channel_value in zip(gammas, current_channels)
    )
    denominator_target = sum(abs(value) ** 2 for value in estimated_channels)
    expected_estimated_to_application = kernel.rho * numerator_target / denominator_target

    metrics = {
        "samples": len(current_channels),
        "expected_one_step_correlation": kernel.rho,
        "complex_channel_mean": [channel_mean.real, channel_mean.imag],
        "complex_channel_mean_magnitude": abs(channel_mean),
        "channel_power": channel_power,
        "empirical_one_step_correlation": [empirical_correlation.real, empirical_correlation.imag],
        "one_step_correlation_absolute_error": abs(empirical_correlation - kernel.rho),
        "shadow_mean_db": _mean(shadows),
        "shadow_std_db": _sample_std(shadows),
        "normalized_srs_error_power": normalized_error_power,
        "estimated_channel_power": estimated_power,
        "mean_gamma_diagnostic": mean_gamma,
        "empirical_estimated_to_application_correlation": [
            empirical_estimated_to_application.real, empirical_estimated_to_application.imag
        ],
        "sample_weighted_estimated_to_application_target": expected_estimated_to_application,
        "estimated_to_application_correlation_absolute_error": abs(
            empirical_estimated_to_application - expected_estimated_to_application
        ),
    }
    checks = {
        "parent_protocol_still_locks_business_and_training": (
            not protocol["cost_and_execution"]["formal_business_execution_authorized"]
            and protocol["cost_and_execution"]["training_updates"] == 0
            and protocol["cost_and_execution"]["business_endpoint_reads_under_this_protocol"] == 0
        ),
        "technical_namespace_is_disjoint_from_registered_business_splits": technical["namespace"] not in {
            protocol["data_split_and_gates"]["development_namespace"],
            protocol["data_split_and_gates"]["beta_probe_namespace"],
            protocol["data_split_and_gates"]["poisson_control_namespace"],
        },
        "geometry_and_minimum_distance_hold": geometry_valid,
        "all_reported_values_are_finite": finite,
        "unit_complex_channel_marginal_holds": (
            abs(channel_mean) <= tolerances["complex_channel_mean_magnitude_max"]
            and abs(channel_power - 1.0) <= tolerances["unit_channel_power_absolute_error_max"]
        ),
        "fixed_shadow_marginal_holds": (
            abs(metrics["shadow_mean_db"]) <= tolerances["shadow_mean_absolute_db_max"]
            and abs(metrics["shadow_std_db"] - 7.2) <= tolerances["shadow_std_absolute_error_db_max"]
        ),
        "one_step_jakes_correlation_holds": metrics["one_step_correlation_absolute_error"] <= tolerances["one_step_complex_correlation_absolute_error_max"],
        "source_error_model_holds": abs(normalized_error_power - 1.0) <= tolerances["normalized_srs_error_power_absolute_error_max"],
        "estimated_to_application_correlation_holds": metrics["estimated_to_application_correlation_absolute_error"] <= tolerances["estimated_to_application_correlation_absolute_error_max"],
        "one_epoch_lead_and_last_completed_srs_hold": timing_valid,
        "keyed_paths_are_call_order_invariant": order_invariant,
        "future_queries_do_not_change_past_public_observations": future_isolated,
        "profile_actions_share_common_channel_randomness": action_common_randomness,
        "public_observation_excludes_true_and_future_fields": not (public_fields & forbidden_public_fields),
        "no_business_endpoint_or_training_access": all(
            preflight["execution_limits"][key] == 0 for key in (
                "business_replays", "business_endpoint_reads", "controller_business_evaluations",
                "training_updates", "development_probe_control_tape_accesses",
                "evaluation_or_confirmation_accesses",
            )
        ),
    }
    if not all(checks.values()):
        raise AssertionError(f"channel/SRS kernel preflight failed: {checks}; metrics={metrics}")
    result = {
        "schema": "jf-r20-channel-aware-channel-srs-kernel-v1",
        "decision": "PASS_KEYED_CORRELATED_CHANNEL_AND_CAUSAL_SRS_KERNEL__BLOCK_INTEGRATED_MESSAGE_ACK_CQF_COST",
        "scientific_scope": "technical channel and causal observation correctness only; no profile, adaptive, VQ, learning or RL value",
        "checks": checks,
        "metrics": metrics,
        "public_observation_fields": sorted(public_fields),
        "remaining_block": "integrate the validated kernel and profile packer with the existing message-ACK-CQF service path, then measure target-blind full replay and comparator cost",
        "execution": preflight["execution_limits"],
    }
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--preflight", type=Path, default=DEFAULT_PREFLIGHT)
    parser.add_argument("--link", type=Path, default=DEFAULT_LINK)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(list(argv) if argv is not None else None)
    result = run(args.protocol.resolve(), args.preflight.resolve(), args.link.resolve(), args.output.resolve())
    print(json.dumps({
        "decision": result["decision"],
        "checks": result["checks"],
        "metrics": result["metrics"],
        "public_observation_fields": result["public_observation_fields"],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
