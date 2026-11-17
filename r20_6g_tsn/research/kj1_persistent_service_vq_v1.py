"""Public, deadline-normalized persistent BEARER service debt.

Research adaptation of Neely et al. (2010), Eq. (6). Not a delivery-ratio
contract, not actual CQF debt, and not a hard-delay guarantee. No simulator,
training, private birth times, or future reception outcomes are inputs.
"""
from dataclasses import dataclass, field
from fractions import Fraction as F
import json

PUBLIC_KEYS = frozenset(('ue', 'kind', 'grant_id', 'crc', 'bsr', 'rlc',
    'complete_protocols', 'receive_tick', 'pid', 'duplicate_HARQ', 'epoch_observed'))


@dataclass
class DebtEntry:
    confirmed_tick: int
    last_possible_deadline: int
    debt: F = F(0)
    octet_mask: int = 0
    active: bool = True
    closed_reason: str = ''
    protocol_ids: set = field(default_factory=set)


class PersistentBearerDebt:
    def __init__(self, *, protocol_bytes, deadline_ticks, source_end_tick):
        if any(type(x) is not int or x <= 0 for x in (protocol_bytes, deadline_ticks, source_end_tick)):
            raise ValueError('explicit existing bearer and clock binding required')
        self.B, self.D, self.source_end = protocol_bytes, deadline_ticks, source_end_tick
        self.tick = 0
        self.entries = {}
        self.records_seen = set()
        self.unique_octets = 0

    def observe(self, tick, visible_records=()):
        if type(tick) is not int or tick < self.tick:
            raise ValueError('public clock reversal')
        records = tuple(visible_records)
        for ready, row in records:
            if type(ready) is not int or ready >= tick or ready < 0:
                raise ValueError('public feedback must be strictly before control time')
            if set(row) - PUBLIC_KEYS:
                raise ValueError('private or unregistered observation fields')
            if 'receive_tick' in row and row['receive_tick'] != ready:
                raise ValueError('public receive timestamp disagrees with availability')
        for entry in self.entries.values():
            if entry.active:
                elapsed = max(0, min(tick, entry.last_possible_deadline)-self.tick)
                entry.debt += F(self.B * elapsed, self.D)
        self.tick = tick
        for ready, row in sorted(records, key=lambda x: x[0]):
            key = json.dumps((ready, row), sort_keys=True, separators=(',', ':'))
            if key in self.records_seen: continue
            self.records_seen.add(key)
            if row['kind'] != 'PUSCH' or row.get('crc') != 'OK': continue
            ue = row['ue']
            headers = tuple(h for h in row.get('rlc', ()) if h['lcid'] == 4)
            complete = {sn for lcid, sn in row.get('complete_protocols', ()) if lcid == 4}
            positive = any(b['lcg'] == 1 and b['lower_bytes'] > 0 for b in row.get('bsr', ()))
            if ue not in self.entries:
                if not (positive or headers or complete): continue
                # A confirmed event was already born by this PUBLIC time.
                # Repeated reports never move this conservative bound forward.
                self.entries[ue] = DebtEntry(tick, min(self.source_end, tick)+self.D)
            entry = self.entries[ue]
            if len(entry.protocol_ids | complete) > 1:
                raise ValueError('one event per UE contract exceeded')
            entry.protocol_ids |= complete
            mask = entry.octet_mask
            for h in headers:
                start, count = h['offset'], h['data_octets']
                if type(start) is not int or type(count) is not int or start < 0 or count < 0 or start+count > self.B:
                    raise ValueError('public RLC interval outside bound bearer')
                mask |= ((1 << count)-1) << start
            # Protocol-completion evidence proves all bearer octets, even when
            # earlier headers were absent from this recorder. Never use BSR=0.
            if complete: mask = (1 << self.B)-1
            added = mask.bit_count()-entry.octet_mask.bit_count()
            entry.octet_mask = mask
            self.unique_octets += added
            if entry.active:
                # A report received before the public upper deadline may only
                # become observable at the next control point after it.
                if ready <= entry.last_possible_deadline:
                    entry.debt = max(F(0), entry.debt-added)
                if complete:
                    entry.active = False
                    entry.closed_reason = 'public_radio_protocol_complete__not_CQF_success'
        for entry in self.entries.values():
            if entry.active and tick > entry.last_possible_deadline:
                entry.active = False
                entry.closed_reason = 'public_source_window_deadline_exhausted__not_success'
        return self

    def snapshot(self):
        return dict(protocol_bytes=self.B, deadline_ticks=self.D, source_end_tick=self.source_end,
            tick=self.tick, unique_octets=self.unique_octets, records_seen=sorted(self.records_seen),
            entries={str(u): dict(confirmed_tick=e.confirmed_tick,
                last_possible_deadline=e.last_possible_deadline, debt=[e.debt.numerator,e.debt.denominator],
                octet_mask=e.octet_mask, active=e.active, closed_reason=e.closed_reason,
                protocol_ids=sorted(e.protocol_ids)) for u,e in self.entries.items()})

    @classmethod
    def restore(cls, data):
        obj = cls(**{k:data[k] for k in ('protocol_bytes','deadline_ticks','source_end_tick')})
        obj.tick, obj.unique_octets = data['tick'], data['unique_octets']
        obj.records_seen = set(data['records_seen'])
        for ue, row in data['entries'].items():
            row = dict(row, debt=F(*row['debt']), protocol_ids=set(row['protocol_ids']))
            obj.entries[int(ue)] = DebtEntry(**row)
        return obj


def action_debt_features(entry, *, protocol_bytes, deadline_ticks, tick,
                         tbs, readiness_probability, timely_probability,
                         mode='new', pending_same_ue=False, use_vq=True):
    """Common bearer bounds + VQ channels. These are not reception guarantees.

    2B MAC subheader + 1B unsegmented/first or 3B continuation RLC header.
    Ignoring competing LCG/CE is explicitly an upper bound. Pending/retransmit
    ambiguity emits zero progress hint, not invented unseen buffer contents.
    Every legal candidate remains in the menu and retains its multiplicity.
    """
    if tbs not in (5, 32) or mode not in ('new', 'retx'):
        raise ValueError('unbound bearer shape')
    if not 0 <= readiness_probability <= 1 or not 0 <= timely_probability <= 1:
        raise ValueError('invalid public probability')
    if entry is None or not entry.active:
        return (0.,)*7
    served = entry.octet_mask.bit_count()
    remaining = protocol_bytes-served
    capacity = max(0, tbs-2-(3 if served else 1))
    ambiguous = mode == 'retx' or pending_same_ue
    progress_upper = 0 if ambiguous else min(remaining, capacity)
    finish_upper = int(not ambiguous and remaining > 0 and capacity >= remaining)
    z = float(entry.debt/protocol_bytes) if use_vq else 0.
    common = (served/protocol_bytes, (tick-entry.confirmed_tick)/deadline_ticks,
              progress_upper/protocol_bytes, float(finish_upper))
    return common + (z, z*progress_upper/protocol_bytes*timely_probability,
                     z*finish_upper*timely_probability)
