"""K-J1 bounded NR bearer: actual MAC/UM6 bytes, HARQ and private reassembly.

This is the registered single-cell, no-integrity, no-extra-CE research bearer,
not an NR stack. UM SN6, LCG0 priority, and 20B application messages are explicit
research selections. Timers/preparation are constructor inputs, never standards
defaults. No traffic, random outcomes, controllers or training run on import.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field, replace
from typing import Any

SOURCE_CLAUSES = {
    'RLC': {'version': 'TS38.322 V19.3.0',
            'url': 'https://www.etsi.org/deliver/etsi_ts/138300_138399/138322/19.03.00_60/ts_138322v190300p.pdf',
            'clauses': ['5.2.2', '5.4', '5.5', '6.2.2.3', '6.2.3.3-5']},
    'MAC': {'version': 'TS38.321 V19.4.0', 'local': '38321-j40.docx',
            'url': 'https://www.etsi.org/deliver/etsi_ts/138300_138399/138321/19.04.00_60/ts_138321v190400p.pdf',
            'clauses': ['5.4.1', '5.4.2.1', '5.4.3.1', '5.4.4', '5.4.5',
                        '6.1.2', '6.1.3.1', '6.2.1']},
}
RESEARCH_CHOICES = {
    'RLC': 'UM, 6bit SN; complete SDU has no SN; one RLC entity per LCG/LCID',
    'payload': '20B app -> 1B SDAP + 2B PDCP =23B RLC SDU',
    'LCG': '0/LCID3/QFI1 periodic higher priority; 1/LCID4/QFI2 event',
    'PDCP': '12bit SN, no user-plane integrity, no compression',
    'scope': 'single UE MAC, no additional CEs/UCI, no RLC AM or RLC retransmission',
    'timer': 't-Reassembly supplied explicitly; ms5 chosen by parent research profile, not this module default',
    'BSR': 'reserve selected format before LCP; report selected LCG fields after LCP, including zero',
}

LCID_FOR_LCG = {0: 3, 1: 4}
LCG_FOR_LCID = {3: 0, 4: 1}
QFI_FOR_LCG = {0: 1, 1: 2}
SHORT_TRUNCATED_BSR, LONG_TRUNCATED_BSR, SHORT_BSR, LONG_BSR, PADDING = 59, 60, 61, 62, 63
SHORT_LIMITS = (0, 10, 14, 20, 28, 38, 53, 74, 102, 142, 198, 276,
                384, 535, 745, 1038, 1446, 2014, 2806, 3909, 5446, 7587,
                10570, 14726, 20516, 28581, 39818, 55474, 77284, 107669, 150000)
# TS38.321 Table6.1.3.1-2; final254 is >last limit,255 reserved.
LONG_LIMITS = (
    0,10,11,12,13,14,15,16,17,18,19,20,22,23,25,26,28,30,32,34,36,38,40,43,46,49,52,55,59,62,66,71,
    75,80,85,91,97,103,110,117,124,132,141,150,160,170,181,193,205,218,233,248,264,281,299,318,339,361,384,409,436,464,494,526,
    560,597,635,677,720,767,817,870,926,987,1051,1119,1191,1269,1351,1439,1532,1631,1737,1850,1970,2098,2234,2379,2533,2698,2873,3059,3258,3469,3694,3934,
    4189,4461,4751,5059,5387,5737,6109,6506,6928,7378,7857,8367,8910,9488,10104,10760,11458,12202,12994,13838,14736,15692,16711,17795,18951,20181,21491,22885,24371,25953,27638,29431,
    31342,33376,35543,37850,40307,42923,45709,48676,51836,55200,58784,62599,66663,70990,75598,80505,85730,91295,97221,103532,110252,117409,125030,133146,141789,150992,160793,171231,182345,194182,206786,220209,
    234503,249725,265935,283197,301579,321155,342002,364202,387842,413018,439827,468377,498780,531156,565634,602350,641449,683087,727427,774645,824928,878475,935498,996222,1060888,1129752,1203085,1281179,1364342,1452903,1547213,1647644,
    1754595,1868488,1989774,2118933,2256475,2402946,2558924,2725027,2901912,3090279,3290873,3504487,3731968,3974215,4232186,4506902,4799451,5110989,5442750,5796046,6172275,6572925,6999582,7453933,7937777,8453028,9001725,9586039,10208280,10870913,11576557,12328006,
    13128233,13980403,14887889,15854280,16883401,17979324,19146385,20389201,21712690,23122088,24622972,26221280,27923336,29735875,31666069,33721553,35910462,38241455,40723756,43367187,46182206,49179951,52372284,55771835,59392055,63247269,67352729,71724679,76380419,81338368,
)


class BearerError(ValueError):
    pass


def _check(value, reason):
    if not value:
        raise BearerError(reason)


def bsr_index(size: int, bits: int) -> int:
    _check(type(size) is int and size >= 0 and bits in (5, 8), 'invalid_BSR_size_or_width')
    limits = SHORT_LIMITS if bits == 5 else LONG_LIMITS
    return next((i for i, v in enumerate(limits) if size <= v), len(limits))


def bsr_range(index: int, bits: int) -> tuple[int, int | None]:
    limits = SHORT_LIMITS if bits == 5 else LONG_LIMITS
    _check(0 <= index <= len(limits), 'reserved_or_invalid_BSR_index')
    if index == 0:
        return (0, 0)
    return (limits[index-1]+1, None if index == len(limits) else limits[index])


def _short_bsr(lcg: int, size: int) -> bytes:
    return bytes((SHORT_BSR, (lcg << 5) | bsr_index(size, 5)))


def _long_bsr(groups: tuple[int, ...], sizes: dict[int, int]) -> bytes:
    payload = bytes((sum(1 << g for g in groups),)) + bytes(bsr_index(sizes[g], 8) for g in groups)
    return bytes((LONG_BSR, len(payload))) + payload


def _padding(n: int) -> bytes:
    _check(n >= 0, 'negative_padding')
    return bytes((PADDING,)) + bytes(n-1) if n else b''


@dataclass(frozen=True)
class MacSubPdu:
    lcid: int
    payload: bytes
    kind: str


def parse_mac(raw: bytes) -> tuple[MacSubPdu, ...]:
    """Parse only the LCIDs used by this declared bearer; reject extra CEs."""
    result = []
    offset = 0
    seen_ce = False
    while offset < len(raw):
        first = raw[offset]; offset += 1
        _check(not first & 0x80, 'reserved_MAC_subheader_bit')
        lcid = first & 0x3f
        if lcid == PADDING:
            _check(not first & 0x40 and not any(raw[offset:]), 'invalid_padding')
            result.append(MacSubPdu(lcid, raw[offset:], 'padding'))
            break
        if lcid in (SHORT_BSR, SHORT_TRUNCATED_BSR):
            _check(not first & 0x40 and offset < len(raw), 'short_BSR_length')
            result.append(MacSubPdu(lcid, raw[offset:offset+1], 'short_bsr' if lcid == SHORT_BSR else 'short_truncated_bsr')); offset += 1
            seen_ce = True
        elif lcid in LCG_FOR_LCID or lcid in (LONG_BSR, LONG_TRUNCATED_BSR):
            width = 2 if first & 0x40 else 1
            _check(offset + width <= len(raw), 'missing_MAC_length')
            length = int.from_bytes(raw[offset:offset+width], 'big'); offset += width
            _check(length > 0 and offset+length <= len(raw), 'MAC_length_overrun')
            payload = raw[offset:offset+length]; offset += length
            if lcid in LCG_FOR_LCID:
                _check(not seen_ce, 'UL_MAC_SDU_after_CE')
                result.append(MacSubPdu(lcid, payload, 'sdu'))
            else:
                _check((len(payload) == 1 + payload[0].bit_count()) if lcid == LONG_BSR
                       else (1 <= len(payload) <= 1 + payload[0].bit_count()), 'Long_BSR_bitmap_length')
                result.append(MacSubPdu(lcid, payload, 'long_bsr' if lcid == LONG_BSR else 'long_truncated_bsr')); seen_ce = True
        else:
            raise BearerError('unregistered_MAC_LCID')
    _check(sum('bsr' in x.kind for x in result) <= 1, 'multiple_BSR_in_MAC_PDU')
    return tuple(result)


def public_bsr(subpdus: tuple[MacSubPdu, ...]) -> tuple[dict[str, Any], ...]:
    result = []
    for p in subpdus:
        if p.kind in ('short_bsr', 'short_truncated_bsr'):
            lcg, index = p.payload[0] >> 5, p.payload[0] & 31
            result.append({'lcg': lcg, 'lower_bytes': bsr_range(index, 5)[0],
                           'upper_bytes': bsr_range(index, 5)[1], 'field_bits': 5})
        elif p.kind in ('long_bsr', 'long_truncated_bsr'):
            groups = [g for g in range(8) if p.payload[0] & (1 << g)]
            for g, index in zip(groups, p.payload[1:]):
                lo, hi = bsr_range(index, 8)
                result.append({'lcg': g, 'lower_bytes': lo, 'upper_bytes': hi, 'field_bits': 8})
            if p.kind == 'long_truncated_bsr':
                for g in groups[len(p.payload)-1:]:
                    result.append({'lcg':g, 'lower_bytes':1, 'upper_bytes':None, 'field_bits':0})
    return tuple(result)


@dataclass(frozen=True)
class UmPdu:
    si: int
    sn: int | None
    offset: int
    data: bytes

    def encode(self) -> bytes:
        _check(self.si in range(4) and len(self.data) > 0, 'invalid_UM_PDU')
        if self.si == 0:
            _check(self.sn is None and self.offset == 0, 'complete_UM_has_no_SN_or_SO')
            return b'\0' + self.data
        _check(self.sn is not None and 0 <= self.sn < 64, 'UM6_SN_range')
        if self.si == 1:
            _check(self.offset == 0, 'first_segment_has_no_SO')
            return bytes((0x40 | self.sn,)) + self.data
        _check(0 < self.offset < 65536, 'nonfirst_segment_SO_range')
        return bytes(((self.si << 6) | self.sn,)) + self.offset.to_bytes(2, 'big') + self.data


def parse_um(raw: bytes) -> UmPdu:
    _check(len(raw) >= 2, 'UM_empty_data')
    si = raw[0] >> 6
    if si == 0:
        _check(not raw[0] & 63, 'UM_complete_reserved_bits')
        return UmPdu(0, None, 0, raw[1:])
    sn = raw[0] & 63
    if si == 1:
        return UmPdu(1, sn, 0, raw[1:])
    _check(len(raw) >= 4, 'UM_nonfirst_missing_SO_or_data')
    offset = int.from_bytes(raw[1:3], 'big')
    _check(offset > 0, 'UM_nonfirst_zero_SO')
    return UmPdu(si, sn, offset, raw[3:])


@dataclass
class QueuedSdu:
    token: Any
    lcg: int
    pdcp_sn: int
    generation_tick: int
    deadline_tick: int
    data: bytes
    offset: int = 0
    um_sn: int | None = None


@dataclass(frozen=True)
class TxPdu:
    raw: bytes
    pid: int
    ndi: int
    rv: int
    tbs: int
    start_tick: int
    origin_rnti: str
    contains_bsr: bool
    private_refs: tuple[tuple[Any, int, int, int, int], ...] = ()

    @property
    def data(self):
        return self.raw


class UeBearer:
    sdu_octets = (20, 20)
    allowed_tbs = (5, 32)

    def __init__(self, ue_id: int, prepare_ticks: int, *, skip_empty: bool):
        _check(0 <= ue_id < 10000 and prepare_ticks >= 0, 'invalid_UE_or_prepare')
        self.ue_id, self.prepare_ticks, self.skip_empty = ue_id, prepare_ticks, skip_empty
        self.queues: dict[int, list[QueuedSdu]] = {0: [], 1: []}
        self.next_pdcp_sn = {0: 0, 1: 0}
        self.next_um_sn = {0: 0, 1: 0}
        self.bsr_pending = self.sr_pending = False
        self.bsr_reason: str | None = None
        self.last_trigger_lcg = 1
        self.buffers: dict[int, TxPdu] = {}
        self.last_skip_reason: str | None = None

    def enqueue(self, app_bytes: bytes, *, lcg: int, token: Any,
                generation_tick: int, deadline_tick: int) -> tuple[int, int]:
        _check(lcg in (0, 1) and len(app_bytes) == self.sdu_octets[lcg], 'fixed_LCG_or_application_size')
        _check(generation_tick >= 0 and deadline_tick >= generation_tick, 'invalid_private_time')
        before = [g for g, q in self.queues.items() if q]
        sn = self.next_pdcp_sn[lcg]; self.next_pdcp_sn[lcg] = (sn+1) % 4096
        pdcp = bytes((0x80 | (sn >> 8), sn & 255))
        sdap = bytes((0x80 | QFI_FOR_LCG[lcg],))
        self.queues[lcg].append(QueuedSdu(token, lcg, sn, generation_tick, deadline_tick, pdcp+sdap+bytes(app_bytes)))
        if not before or lcg < min(before):
            self.trigger_bsr('regular', lcg)
        return LCID_FOR_LCG[lcg], sn

    def trigger_bsr(self, reason: str, lcg: int | None = None):
        _check(reason in ('regular', 'periodic', 'retx'), 'unregistered_BSR_trigger')
        self.bsr_pending = True; self.bsr_reason = reason
        if lcg is not None: self.last_trigger_lcg = lcg
        if reason in ('regular', 'retx'): self.sr_pending = True

    def buffer_bytes(self) -> dict[int, int]:
        # No RLC header or MAC subheader, no HARQ retransmission buffer bytes.
        return {g: sum(len(x.data)-x.offset for x in q) for g, q in self.queues.items()}

    def discard_unsubmitted(self, token: Any) -> bool:
        for group, q in self.queues.items():
            for x in q:
                if x.token == token:
                    if x.offset:
                        return False  # TS38.322 5.4: no arbitrary discard after a segment submitted.
                    q.remove(x); return True
        return False

    def _take_rlc(self, lcg: int, budget: int, start: int) -> tuple[bytes, tuple] | None:
        q = self.queues[lcg]
        if not q or q[0].generation_tick + self.prepare_ticks > start:
            return None
        x = q[0]; remaining = len(x.data)-x.offset
        if x.offset == 0 and remaining+1 <= budget:
            pdu = UmPdu(0, None, 0, x.data)
            size = remaining
        else:
            header = 1 if x.offset == 0 else 3
            if budget <= header:
                return None
            size = min(remaining, budget-header)
            if x.um_sn is None: x.um_sn = self.next_um_sn[lcg]
            si = 1 if x.offset == 0 else (2 if size == remaining else 3)
            pdu = UmPdu(si, x.um_sn, x.offset, x.data[x.offset:x.offset+size])
        ref = (x.token, LCID_FOR_LCG[lcg], x.pdcp_sn, x.offset, size)
        x.offset += size
        if x.offset == len(x.data):
            q.pop(0)
            if x.um_sn is not None: self.next_um_sn[lcg] = (self.next_um_sn[lcg]+1) % 64
        return pdu.encode(), ref

    def build_new(self, pid: int, ndi: int, tbs: int, start_tick: int,
                  rv: int = 0, origin_rnti: str = 'C') -> TxPdu | None:
        """Perform actual TX-start assembly; do not call just for a gNB proposal."""
        _check(pid in range(16) and ndi in (0, 1) and rv in range(4), 'HARQ_fields')
        _check(tbs in self.allowed_tbs, 'unregistered_TBS')
        _check(origin_rnti in ('C', 'CS', 'CG'), 'unknown_RNTI_kind')
        old = self.buffers.get(pid)
        _check(old is None or ndi != old.ndi or origin_rnti == 'CG', 'new_PDU_requires_new_NDI')
        volumes = self.buffer_bytes()
        active = tuple(g for g in (0, 1) if volumes[g])
        ready = any(q and q[0].generation_tick+self.prepare_ticks <= start_tick for q in self.queues.values())
        if active and not ready:
            # Preserved conservative application-preparation abstraction.
            self.buffers.pop(pid, None); self.last_skip_reason = 'application_prepare_not_met'
            return None
        if not active and not self.bsr_pending and self.skip_empty:
            self.buffers.pop(pid, None); self.last_skip_reason = 'configured_empty_skip'
            return None
        selected_groups = active if active else (self.last_trigger_lcg,)
        bsr_kind = None
        ce_reserve = 0
        if self.bsr_pending:
            bsr_kind = 'short' if len(selected_groups) == 1 else 'long'
            ce_reserve = 2 if bsr_kind == 'short' else 3+len(selected_groups)
            _check(ce_reserve <= tbs, 'BSR_does_not_fit')
        remaining = tbs-ce_reserve
        chunks = []; refs = []
        for lcg in (0, 1):
            while remaining >= 4:
                item = self._take_rlc(lcg, remaining-2, start_tick)
                if item is None: break
                raw, ref = item
                _check(len(raw) < 256, 'MAC_length8_scope')
                chunk = bytes((LCID_FOR_LCG[lcg], len(raw))) + raw
                chunks.append(chunk); refs.append(ref); remaining -= len(chunk)
        post = self.buffer_bytes()
        if bsr_kind is None and remaining >= 2:
            # Padding BSR is a new lawful trigger, not regeneration of Regular BSR.
            selected_groups = tuple(g for g in (0, 1) if post[g]) or (self.last_trigger_lcg,)
            if len(selected_groups) == 1:
                bsr_kind = 'short'; ce_reserve = 2
            elif remaining >= 3+len(selected_groups):
                bsr_kind = 'long'; ce_reserve = 3+len(selected_groups)
            # Short/Long truncated padding variants are not required for 5/32B
            # in this two-LCG branch unless remaining exactly2/3/4. Use the
            # standard highest-priority Short Truncated BSR if only2 fits.
            elif remaining == 2:
                bsr_kind = 'short_truncated'; ce_reserve = 2
                selected_groups = (min(g for g in (0,1) if post[g]),)
            else:
                bsr_kind = 'long_truncated'; ce_reserve = min(remaining, 3+len(selected_groups))
                selected_groups = selected_groups[:max(0, ce_reserve-3)]
            remaining -= ce_reserve
        ce = b''
        if bsr_kind == 'short': ce = _short_bsr(selected_groups[0], post[selected_groups[0]])
        elif bsr_kind == 'long': ce = _long_bsr(selected_groups, post)
        elif bsr_kind == 'short_truncated':
            ce = bytes((59, (selected_groups[0] << 5) | bsr_index(post[selected_groups[0]],5)))
        elif bsr_kind == 'long_truncated':
            bitmap = sum(1<<g for g in (0,1) if post[g])
            ce = bytes((LONG_TRUNCATED_BSR, 1+len(selected_groups), bitmap)) + bytes(bsr_index(post[g],8) for g in selected_groups)
        raw = b''.join(chunks) + ce + _padding(remaining)
        _check(len(raw) == tbs, 'MAC_TBS_budget_mismatch')
        only_padding_bsr = not self.bsr_pending and bsr_kind is not None
        zero_periodic = self.bsr_pending and self.bsr_reason == 'periodic' and not any(post.values())
        if not chunks and self.skip_empty and (bsr_kind is None or only_padding_bsr or zero_periodic):
            self.buffers.pop(pid, None); self.last_skip_reason = 'configured_padding_only_skip'
            return None
        transmitted = TxPdu(raw, pid, ndi, rv, tbs, start_tick, origin_rnti, bool(ce), tuple(refs))
        self.buffers[pid] = transmitted
        # A full BSR cancels prior triggers when this PDU is actually transmitted.
        if ce and bsr_kind not in ('short_truncated', 'long_truncated'):
            self.bsr_pending = self.sr_pending = False; self.bsr_reason = None
        elif not any(post.values()):
            self.bsr_pending = self.sr_pending = False; self.bsr_reason = None
        self.last_skip_reason = None
        return transmitted

    def retransmit(self, pid: int, ndi: int, rv: int, tbs: int,
                   start_tick: int | None = None) -> TxPdu | None:
        _check(pid in range(16) and ndi in (0,1) and rv in range(4), 'HARQ_fields')
        old = self.buffers.get(pid)
        if old is None: return None
        _check(old.ndi == ndi and old.tbs == tbs, 'original_HARQ_NDI_TBS_required')
        new = replace(old, rv=rv, start_tick=old.start_tick if start_tick is None else start_tick)
        self.buffers[pid] = new
        return new

    def apply_grant(self, pid: int, ndi: int, rv: int, tbs: int, start_tick: int,
                    *, rnti: str = 'C', configured_new: bool = False) -> TxPdu | None:
        old = self.buffers.get(pid)
        if configured_new:
            return self.build_new(pid, ndi, tbs, start_tick, rv, 'CG')
        if rnti == 'CS':
            _check(ndi == 1, 'CS_RNTI_recovery_requires_NDI1')
            return None if old is None else self.retransmit(pid, old.ndi, rv, tbs, start_tick)
        _check(rnti == 'C', 'unregistered_dynamic_RNTI')
        is_new = old is None or old.origin_rnti in ('CG','CS') or old.ndi != ndi
        if is_new:
            # C-RNTI after CG/CS is treated as toggled; use explicit new marker.
            if old is not None and old.origin_rnti in ('CG','CS') and old.ndi == ndi:
                self.buffers.pop(pid)
            return self.build_new(pid, ndi, tbs, start_tick, rv, 'C')
        return self.retransmit(pid, ndi, rv, tbs, start_tick)


@dataclass
class _Segments:
    octets: dict[int, int] = field(default_factory=dict)
    first: bool = False
    end: int | None = None


class RlcUmRx:
    """UM6 reassembly window/timer for this bounded message bearer."""
    def __init__(self, t_reassembly_ticks: int):
        _check(type(t_reassembly_ticks) is int and t_reassembly_ticks >= 0, 'explicit_t_Reassembly_required')
        self.timer_ticks = t_reassembly_ticks
        self.highest = self.next_reassembly = 0
        self.parts: dict[int, _Segments] = {}
        self.completed: set[int] = set()
        self.timer_deadline: int | None = None
        self.timer_trigger = 0
        self.discarded = 0

    def _absolute(self, sn: int) -> int:
        base = (self.highest // 64) * 64 + sn
        while base < self.highest-32: base += 64
        while base >= self.highest+32: base -= 64
        return base

    def _advance_reassembly(self):
        while self.next_reassembly in self.completed:
            self.next_reassembly += 1

    def _gap(self):
        part = self.parts.get(self.next_reassembly)
        if part is None or not part.octets: return False
        return any(i not in part.octets for i in range(max(part.octets)+1))

    def _timer(self, now):
        if self.timer_deadline is not None and (
            self.timer_trigger <= self.next_reassembly or
            self.timer_trigger < self.highest-32 or
            (self.highest == self.next_reassembly+1 and not self._gap())):
            self.timer_deadline = None
        if self.timer_deadline is None and (
            self.highest > self.next_reassembly+1 or
            (self.highest == self.next_reassembly+1 and self._gap())):
            self.timer_trigger = self.highest
            self.timer_deadline = now+self.timer_ticks

    def advance(self, now: int):
        if self.timer_deadline is not None and now >= self.timer_deadline:
            self.next_reassembly = max(self.next_reassembly, self.timer_trigger)
            self._advance_reassembly()
            for sn in list(self.parts):
                if sn < self.next_reassembly:
                    self.parts.pop(sn); self.discarded += 1
            self.timer_deadline = None
            self._timer(now)

    def receive(self, raw: bytes, now: int) -> bytes | None:
        self.advance(now)
        pdu = parse_um(raw)
        if pdu.si == 0: return pdu.data
        sn = self._absolute(pdu.sn)
        if sn < self.next_reassembly or sn in self.completed: return None
        if sn >= self.highest: self.highest = sn+1
        low = self.highest-32
        for old in list(self.parts):
            if old < low: self.parts.pop(old); self.discarded += 1
        self.next_reassembly = max(self.next_reassembly, low)
        self._advance_reassembly()
        part = self.parts.setdefault(sn, _Segments())
        if pdu.si == 1: part.first = True
        if pdu.si == 2:
            end = pdu.offset+len(pdu.data)
            _check(part.end in (None, end), 'inconsistent_UM_last_offset')
            part.end = end
        for i, value in enumerate(pdu.data, pdu.offset):
            _check(i not in part.octets or part.octets[i] == value, 'conflicting_UM_overlap')
            part.octets[i] = value
        result = None
        if part.first and part.end is not None and all(i in part.octets for i in range(part.end)):
            result = bytes(part.octets[i] for i in range(part.end))
            self.parts.pop(sn); self.completed.add(sn); self._advance_reassembly()
        self.completed = {n for n in self.completed if n >= self.highest-32}
        self._timer(now)
        return result


@dataclass(frozen=True)
class CompletedMessage:
    ue: int
    lcid: int
    pdcp_sn: int
    application_bytes: bytes
    token: Any = None
    generation_tick: int | None = None
    deadline_tick: int | None = None


@dataclass(frozen=True)
class RxResult:
    public: dict[str, Any]
    private_completed: tuple[CompletedMessage, ...] = ()


class RxBearer:
    sdu_octets = (20, 20)

    def __init__(self, t_reassembly_ticks: int):
        _check(type(t_reassembly_ticks) is int and t_reassembly_ticks >= 0, 'explicit_t_Reassembly_required')
        self.timer_ticks = t_reassembly_ticks
        self.rlc: dict[tuple[int,int], RlcUmRx] = {}
        self.harq_seen: dict[tuple[int,int], tuple[int,bytes]] = {}
        self.pdcp_delivered: set[tuple[int,int,int]] = set()
        self.private_bindings: dict[tuple[int,int,int], tuple[Any,int,int]] = {}

    def register(self, ue: int, lcid: int, pdcp_sn: int, token: Any,
                 generation_tick: int, deadline_tick: int):
        key = ue, lcid, pdcp_sn
        _check(key not in self.private_bindings, 'private_PDCP_binding_reused_inside_episode')
        self.private_bindings[key] = token, generation_tick, deadline_tick

    def advance(self, now: int):
        for entity in self.rlc.values(): entity.advance(now)

    def receive(self, ue: int, pid: int, ndi: int, pdu: TxPdu | bytes | None,
                crc_ok: bool, receipt_tick: int) -> RxResult:
        self.advance(receipt_tick)
        public = {'ue': ue, 'pid': pid, 'crc': 'OK' if crc_ok else 'FAIL_OR_DTX',
                  'bsr': (), 'rlc': (), 'duplicate_HARQ': False}
        if not crc_ok or pdu is None:
            _check(not crc_ok or pdu is not None, 'CRC_OK_without_PDU')
            return RxResult(public)
        raw = pdu.raw if isinstance(pdu, TxPdu) else bytes(pdu)
        previous = self.harq_seen.get((ue,pid))
        if previous is not None and previous[0] == ndi:
            _check(previous[1] == raw, 'same_HARQ_NDI_changed_decoded_bytes')
            public['duplicate_HARQ'] = True
            return RxResult(public)
        self.harq_seen[ue,pid] = ndi, raw
        parsed = parse_mac(raw)
        public['bsr'] = public_bsr(parsed)
        completed = []; header_views = []
        for item in parsed:
            if item.kind != 'sdu': continue
            header = parse_um(item.payload)
            header_views.append({'lcid':item.lcid, 'si':header.si, 'sn':header.sn,
                                 'offset':header.offset, 'data_octets':len(header.data)})
            entity = self.rlc.setdefault((ue,item.lcid), RlcUmRx(self.timer_ticks))
            data = entity.receive(item.payload, receipt_tick)
            if data is None: continue
            lcg = LCG_FOR_LCID[item.lcid]
            _check(len(data) == 3 + self.sdu_octets[lcg] and data[0] & 0xf0 == 0x80, 'fixed_PDCP_SDU_or_header')
            sn = ((data[0]&15)<<8) | data[1]
            _check(data[2] == 0x80 | QFI_FOR_LCG[lcg], 'registered_SDAP_QFI')
            key = ue, item.lcid, sn
            if key in self.pdcp_delivered: continue
            self.pdcp_delivered.add(key)
            private = self.private_bindings.get(key, (None,None,None))
            completed.append(CompletedMessage(ue,item.lcid,sn,data[3:],*private))
        public['rlc'] = tuple(header_views)
        return RxResult(public, tuple(completed))


def technical_cases() -> dict[str, Any]:
    """Deterministic assertions; caller owns execution budget and evidence."""
    app = bytes(range(20)); prepare = 7124; timer = 5*30720
    ue = UeBearer(7, prepare, skip_empty=True); rx = RxBearer(timer)
    lcid, sn = ue.enqueue(app,lcg=1,token='event-private',generation_tick=0,deadline_tick=61440)
    rx.register(7,lcid,sn,'event-private',0,61440)
    report = ue.build_new(0,0,5,8000)
    assert len(report.raw) == 5 and not report.private_refs and not ue.bsr_pending
    assert parse_mac(report.raw)[0].kind == 'short_bsr'
    fail = rx.receive(7,0,0,report,False,9096)
    assert not fail.public['bsr'] and not fail.private_completed and not ue.bsr_pending
    retry = ue.retransmit(0,0,2,5,10000)
    assert retry.raw == report.raw
    got = rx.receive(7,0,0,retry,True,11096)
    assert got.public['bsr'][0]['lower_bytes'] <= 23 <= got.public['bsr'][0]['upper_bytes']
    first = ue.build_new(1,0,5,12000)
    p = parse_mac(first.raw)[0]; segment = parse_um(p.payload)
    assert segment.si == 1 and segment.sn == 0 and len(segment.data) == 2
    assert not rx.receive(7,1,0,first,True,13096).private_completed
    middle_small = ue.build_new(2,0,5,14000)
    assert middle_small is None and ue.last_skip_reason == 'configured_padding_only_skip'
    tail = ue.build_new(3,0,32,16000)
    p = next(x for x in parse_mac(tail.raw) if x.kind == 'sdu'); part = parse_um(p.payload)
    assert part.si == 2 and part.offset == 2 and len(part.data) == 21
    result = rx.receive(7,3,0,tail,True,17096)
    assert len(result.private_completed) == 1 and result.private_completed[0].application_bytes == app
    assert result.private_completed[0].token == 'event-private'
    assert not rx.receive(7,3,0,tail,True,18000).private_completed
    assert ue.build_new(3,1,32,20000) is None and ue.retransmit(3,1,0,32) is None
    assert not any(k in str(result.public) for k in ('event-private','generation','deadline','application_bytes'))
    # Last-first reordering with explicit t-Reassembly, duplicate segment, expiry.
    r = RlcUmRx(timer)
    last = UmPdu(2,0,2,b'cde').encode(); leading = UmPdu(1,0,0,b'ab').encode()
    assert r.receive(last,10) is None and r.receive(last,11) is None
    assert r.receive(leading,12) == b'abcde'
    r = RlcUmRx(timer); assert r.receive(last,10) is None
    r.advance(10+timer); assert not r.parts and r.discarded == 1
    assert r.receive(leading,11+timer) is None
    # UM6 SN wrap with completed segmented SDUs, not private deadline cleanup.
    r = RlcUmRx(timer)
    for n in range(70):
        assert r.receive(UmPdu(1,n%64,0,b'a').encode(),n*2) is None
        assert r.receive(UmPdu(2,n%64,1,b'b').encode(),n*2+1) == b'ab'
    # Long BSR + priority data stays inside32B and reports post-LCP zero.
    mixed = UeBearer(0,prepare,skip_empty=True)
    mixed.enqueue(app,lcg=0,token='A0',generation_tick=0,deadline_tick=30720)
    mixed.enqueue(app,lcg=1,token='E2',generation_tick=0,deadline_tick=61440)
    mixed_pdu = mixed.build_new(0,0,32,8000)
    decoded = parse_mac(mixed_pdu.raw)
    assert decoded[0].lcid == 3 and any(x.kind == 'long_bsr' for x in decoded)
    reports = public_bsr(decoded)
    assert reports[0]['lcg'] == 0 and reports[0]['upper_bytes'] == 0
    assert reports[1]['lcg'] == 1 and reports[1]['lower_bytes'] <= 23 <= reports[1]['upper_bytes']
    # Original HARQ PDU cannot be resized; C-after-CG is a new MAC PDU.
    try: ue.retransmit(0,0,0,32)
    except BearerError: pass
    else: raise AssertionError('HARQ resize accepted')
    assert all(parse_um(UmPdu(si,1,0 if si==1 else 2,b'x').encode()).si == si for si in (1,2,3))
    return {'byte_MAC_codec':True,'UM6_first2B_and_last21B_reassembly':True,
            'cancelled_BSR_then_new5B_actual_fragment':True,'later5B_padding_BSR_suppressed_by_selected_skip_rule':True,
            '23B_RLC_to20B_application':True,'CRC_failure_does_not_restore_Regular_BSR':True,
            'HARQ_bytes_NDI_TBS_and_empty_flush':True,'post_LCP_Short_Long_BSR':True,
            'UM6_timer_reorder_duplicate_and_wrap':True,'private_completed_separated':True}
