"""Incremental exact successor for the causal virtual-gateway shadow."""

from __future__ import annotations

from typing import Any, Mapping

from r20_6g_tsn.research.jf_r20_causal_cqf_projection_v1 import CausalCqfService
from r20_6g_tsn.research.jf_r20_virtual_gateway_shadow_v1 import VirtualGatewayShadow


class IncrementalVirtualGatewayShadow(VirtualGatewayShadow):
    """Cache exact causal prefixes across monotone observation ticks.

    The V1 rebuild result contains both the pending snapshot and the cumulative
    delivery/drop ledgers.  Those ledgers are part of the estimated-service VQ
    semantics, so the incremental successor must retain them rather than only
    retaining the pending frames.
    """

    def __init__(self, adapter: Mapping[str, Any], phase_tick: int, *, payload_bytes: int) -> None:
        super().__init__(adapter, phase_tick, payload_bytes=payload_bytes)
        self._cache_cutoff: int | None = None
        self._cache_service = CausalCqfService(self._adapter, self._phase_tick)
        self._cache_applied: set[str] = set()
        self._cache_invalid = False
        self.full_reset_count = 0
        self.incremental_advance_count = 0

    def observe_confirmed_success(self, spec, *, decode_tick: int, known_tick: int | None = None) -> None:
        before = self._confirmed.get(spec.message_id)
        super().observe_confirmed_success(spec, decode_tick=decode_tick, known_tick=known_tick)
        row = self._confirmed[spec.message_id]
        if before is None and self._cache_cutoff is not None and row.known_tick <= self._cache_cutoff:
            self._cache_invalid = True

    def _full_reset(self, cutoff: int) -> None:
        self._cache_service = super()._rebuild(cutoff)
        self._cache_applied = {
            row.spec.message_id
            for row in self._confirmed.values()
            if row.known_tick <= cutoff
        }
        self._cache_cutoff = cutoff
        self._cache_invalid = False
        self.full_reset_count += 1

    def _exact_copy(self) -> CausalCqfService:
        """Return an isolated V1-compatible reconstruction.

        Callers may create counterfactual services from the pending snapshot;
        returning a copy also prevents those callers from mutating the
        persistent causal prefix.  Completed histories are copied explicitly
        because they are intentionally absent from ``CausalCqfSnapshot``.
        """

        service = CausalCqfService(
            self._adapter, self._phase_tick, self._cache_service.snapshot()
        )
        service.records = list(self._cache_service.records)
        service.deliveries = dict(self._cache_service.deliveries)
        service.dropped = dict(self._cache_service.dropped)
        return service

    def _rebuild(self, observation_tick: int) -> CausalCqfService:
        cutoff = int(observation_tick)
        if self._cache_cutoff is None or cutoff < self._cache_cutoff or self._cache_invalid:
            self._full_reset(cutoff)
        else:
            new_rows = sorted(
                (
                    row for row in self._confirmed.values()
                    if row.known_tick <= cutoff and row.spec.message_id not in self._cache_applied
                ),
                key=lambda row: (row.decode_tick, row.spec.message_id),
            )
            try:
                for row in new_rows:
                    self._cache_service.add(row.spec, row.decode_tick + self._forwarding_ticks)
                    self._cache_applied.add(row.spec.message_id)
                self._cache_service.advance_to(cutoff)
                self._cache_cutoff = cutoff
                self.incremental_advance_count += 1
            except ValueError:
                # Delayed knowledge may target a boundary in the cached past.
                # Exactness takes priority and falls back to a full rebuild.
                self._full_reset(cutoff)
        return self._exact_copy()
