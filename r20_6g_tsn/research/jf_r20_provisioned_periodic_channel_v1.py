"""Explicit periodic-UE deployment wrapper for the shadow-aware successor."""

from __future__ import annotations

import math
from typing import Any, Mapping

from r20_6g_tsn.research.jf_r20_channel_aware_channel_srs_kernel_v1 import (
    KeyedChannelSrsKernel,
    UeStatic,
)
from r20_6g_tsn.research.jf_r20_channel_aware_link_srs_ledger_v1 import (
    allocated_bandwidth_hz,
    inf_dl_nlos_path_loss_db,
    receiver_noise_dbm,
    transmit_power_dbm,
)


class ProvisionedPeriodicChannelSrsKernel(KeyedChannelSrsKernel):
    """Keep event UEs keyed-random while fixing the four periodic UEs."""

    def __init__(
        self,
        protocol: Mapping[str, Any],
        link_contract: Mapping[str, Any],
        namespace: str,
        tape_index: int,
        deployment_contract: Mapping[str, Any],
    ) -> None:
        super().__init__(protocol, link_contract, namespace, tape_index)
        coverage = deployment_contract["coverage_layers"]["primary_service_informative"]
        self._anb_xy = tuple(map(float, coverage["anb_xy_m"]))
        self._periodic_manifest = {
            f"periodic-flow-{flow_id}": dict(row)
            for flow_id, row in coverage["periodic_ue_manifest"].items()
        }

    def ue_static(self, ue_id: str) -> UeStatic:
        if ue_id not in self._periodic_manifest:
            return super().ue_static(ue_id)
        if ue_id in self._static_cache:
            return self._static_cache[ue_id]
        row = self._periodic_manifest[ue_id]
        x_m, y_m = map(float, row["xy_m"])
        shadow_db = float(row["shadow_db"])
        distance = math.hypot(x_m - self._anb_xy[0], y_m - self._anb_xy[1])
        if distance < 1.0:
            raise ValueError("provisioned periodic UE violates the one-metre exclusion")
        median_path_loss = inf_dl_nlos_path_loss_db(distance, self.carrier_ghz)
        charged_path_loss = median_path_loss + shadow_db
        radio = self.link["radio"]
        budget = self.link["link_budget"]
        allocated_hz = allocated_bandwidth_hz(48, radio["subcarrier_spacing_khz"])
        power_dbm = transmit_power_dbm(
            "fixed_20mhz_psd_reference",
            budget["ue_max_total_power_dbm"],
            allocated_hz,
            radio["channel_bandwidth_mhz"] * 1e6,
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
        result = UeStatic(
            ue_id=ue_id,
            x_m=x_m,
            y_m=y_m,
            distance_2d_m=distance,
            shadow_db=shadow_db,
            median_path_loss_db=median_path_loss,
            charged_path_loss_db=charged_path_loss,
            average_srs_sinr_linear=10.0 ** ((received_dbm - noise_dbm) / 10.0),
        )
        self._static_cache[ue_id] = result
        return result

