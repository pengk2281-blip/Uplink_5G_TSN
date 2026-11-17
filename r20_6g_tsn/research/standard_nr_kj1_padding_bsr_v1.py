"""Explicit padding-BSR format successor over the frozen scenario kernel.

TS38.321 V19.4.0 5.4.5 selects Long BSR when the padding budget fits it,
including a zero-field Long BSR (6.1.3.1). Regular/Periodic BSR precedence,
SDU allocation, TBS, HARQ identity and all scientific parameters are retained.
No predecessor mutation, sampling, experiment or training occurs on import.
"""
from dataclasses import replace

from r20_6g_tsn.research import standard_nr_kj1_scenario_contract_v2 as S

B, R = S.B, S.R
V1 = S.C.V3.V1
IDENTITY = 'KJ1_PADDING_BSR_FORMAT_SUCCESSOR_V1'
SOURCE = ('TS38.321 V19.4.0 5.4.5 Padding BSR; 6.1.3.1 zero-field Long BSR')


class PaddingBsrMixin:
    def build_new(self, *args, **kwargs):
        regular_or_periodic_pending = self.bsr_pending
        pdu = super().build_new(*args, **kwargs)
        if pdu is None or regular_or_periodic_pending:
            return pdu
        # The predecessor already allocated every SDU. Only its padding-CE
        # choice is corrected; no byte is taken back from any logical channel.
        parsed = B.parse_mac(pdu.raw)
        if not any('bsr' in part.kind for part in parsed):
            return pdu
        data_end = sum(2 + len(part.payload) for part in parsed if part.kind == 'sdu')
        available = pdu.tbs - data_end
        post = self.buffer_bytes()
        groups = tuple(g for g in (0, 1) if post[g])
        long_size = 3 + len(groups)  # LCID + length + bitmap + buffer fields.
        if available < long_size:
            return pdu  # Existing Short/Truncated choice is correct here.
        ce = B._long_bsr(groups, post)
        raw = pdu.raw[:data_end] + ce + B._padding(available - len(ce))
        B._check(len(raw) == pdu.tbs, 'padding_BSR_changed_TBS')
        if raw != pdu.raw:
            pdu = replace(pdu, raw=raw)
            self.buffers[pdu.pid] = pdu
        return pdu


class PaddingBsrBearer(PaddingBsrMixin, B.UeBearer):
    """Standalone byte bearer and the UE-local grant-capacity clone."""


class ExplicitPaddingBsrBearer(PaddingBsrMixin, V1.ExplicitBearer):
    def capacity_clone(self):
        clone = super().capacity_clone()
        clone.__class__ = PaddingBsrBearer
        return clone


class RuntimeMixin:
    def _ue(self, ue):
        local = super()._ue(ue)
        if type(local) is V1.ExplicitBearer:
            # The runtime owns this object. Preserve the SR index's reference
            # and all callbacks; new instances start with empty HARQ buffers.
            local.__class__ = ExplicitPaddingBsrBearer
        return local

    def qualification(self):
        result = super().qualification()
        result.update(wireless_successor_identity=IDENTITY,
                      padding_bsr_format_basis=SOURCE,
                      predecessor_wire_bytes_identical=False,
                      full_business_equivalence_verified=False)
        return result


def bind_profile(runtime):
    runtime.profile['wireless_successor_identity'] = IDENTITY
    runtime.profile['mac_and_bearer']['padding_bsr_selection'] = SOURCE


class ScenarioRuntime(RuntimeMixin, S.ScenarioRuntime):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        bind_profile(self)


def promote_fresh_runtime(runtime, successor_type):
    R.require(not runtime._started and runtime.tick == 0 and not runtime._ues
              and not runtime._assembled and not runtime._issued,
              'padding_BSR_successor_requires_fresh_runtime')
    runtime.__class__ = successor_type
    bind_profile(runtime)
    return runtime
