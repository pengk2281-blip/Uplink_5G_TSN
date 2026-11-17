"""Common byte-level K-J1 environment for the 100–200 B event-control comparison.

The producer's byte count and original deadline are private. A scheduler sees
only the existing delta port, including the quantised post-assembly BSR and
the RLC headers of successfully decoded PDUs. The controller owns all grants.
"""
from collections import Counter, defaultdict
from dataclasses import replace

from r20_6g_tsn.research import kj1_scenario_common_e1_v1 as M
from r20_6g_tsn.research import kj1_scenario_padding_bsr_v1 as P
from r20_6g_tsn.research import standard_nr_kj1_bearer_v1 as B
from r20_6g_tsn.research import standard_nr_kj1_explicit_timing_v3 as V3


R, S = M.R, M.S
EVENT_SOURCE_END = 1000 * R.MS
PERIODIC_SOURCE_END = 1050 * R.MS
HORIZON = 1055 * R.MS
IDENTITY = 'KJ1_VARIABLE_EVENT_50MS_100_200B_RUNTIME_V1'


class VariableBearer(P.W.ExplicitPaddingBsrBearer):
    def enqueue(self, app_bytes, *, lcg, token, generation_tick, deadline_tick):
        if lcg == 0:
            return super().enqueue(app_bytes, lcg=lcg, token=token,
                                   generation_tick=generation_tick, deadline_tick=deadline_tick)
        B._check(lcg == 1 and 100 <= len(app_bytes) <= 200, 'invalid_event_payload')
        B._check(0 <= generation_tick < deadline_tick, 'invalid_private_time')
        # Preserve the parent enqueue's regular-BSR trigger and callback order;
        # a pre-existing grant must be evaluated against the full new volume.
        empty = not any(self.queues.values())
        sn = self.next_pdcp_sn[lcg]
        self.next_pdcp_sn[lcg] = (sn + 1) % 4096
        headers = bytes((0x80 | (sn >> 8), sn & 255, 0x80 | B.QFI_FOR_LCG[lcg]))
        self.queues[lcg].append(B.QueuedSdu(token, lcg, sn, generation_tick,
                                            deadline_tick, headers + app_bytes))
        if empty:
            self.trigger_bsr('regular', lcg)
        self.owner._reevaluate_sr(self.ue_id, 'data_available')
        return B.LCID_FOR_LCG[lcg], sn


class VariableGateway(S.ProfiledGateway):
    def bind_decoded(self, token, protocol_key, application_bytes):
        R.require(isinstance(token, str) and token and token not in self._by_token,
                  'duplicate_or_invalid_evaluator_binding')
        R.require(isinstance(protocol_key, tuple) and len(protocol_key) == 3 and
                  all(type(x) is int and x >= 0 for x in protocol_key),
                  'decoded_protocol_identity_required')
        R.require(protocol_key not in self._by_key, 'duplicate_protocol_binding')
        size = S.ethernet_record_cost(application_bytes)['wire_byte_times']
        self._by_token[token] = protocol_key
        self._by_key[protocol_key] = token
        self._sizes[protocol_key] = size


class VariableRx(M.ActiveTimerRx):
    """Decode the existing wire format. Only the event PDCP SDU length varies."""
    def __init__(self, timer_ticks, gateway, endpoints):
        super().__init__(timer_ticks, gateway, endpoints)
        R.require(self.pdcp_duration is None, 'infinite_PDCP_timer_required_for_this_index')
        self.active_rlc = set()

    def receive(self, ue, pid, ndi, pdu, crc_ok, receipt_tick):
        self.advance(receipt_tick)
        public = dict(ue=ue, pid=pid, crc='OK' if crc_ok else 'FAIL_OR_DTX',
                      bsr=(), rlc=(), event_application_bytes=0, duplicate_HARQ=False)
        if not crc_ok or pdu is None:
            B._check(not crc_ok or pdu is not None, 'CRC_OK_without_PDU')
            return B.RxResult(public)
        raw = pdu.raw if isinstance(pdu, B.TxPdu) else bytes(pdu)
        previous = self.harq_seen.get((ue, pid))
        if previous is not None and previous[0] == ndi:
            B._check(previous[1] == raw, 'same_HARQ_NDI_changed_decoded_bytes')
            public['duplicate_HARQ'] = True
            return B.RxResult(public)
        self.harq_seen[ue, pid] = ndi, raw
        parsed = B.parse_mac(raw)
        public['bsr'] = B.public_bsr(parsed)
        headers, completed = [], []
        for item in parsed:
            if item.kind != 'sdu':
                continue
            header = B.parse_um(item.payload)
            headers.append(dict(lcid=item.lcid, si=header.si, sn=header.sn,
                                offset=header.offset, data_octets=len(header.data)))
            lcg = B.LCG_FOR_LCID[item.lcid]
            if lcg == 1:
                # PDCP (2) and SDAP (1) prefix the first RLC segment only.
                prefix = max(0, 3 - header.offset)
                public['event_application_bytes'] += max(0, len(header.data) - prefix)
            flow = ue, item.lcid
            if flow not in self.rlc:
                self.rlc[flow] = V3.RlcUmRx(self.timer_ticks)
            entity = self.rlc[flow]
            data = entity.receive(item.payload, receipt_tick)
            if entity.timer_deadline is None:
                self.active_rlc.discard(flow)
            else:
                self.active_rlc.add(flow)
            if data is None:
                continue
            allowed = len(data) == 23 if lcg == 0 else 103 <= len(data) <= 203
            B._check(allowed and data[0] & 0xf0 == 0x80, 'invalid_PDCP_SDU_or_header')
            B._check(data[2] == 0x80 | B.QFI_FOR_LCG[lcg], 'registered_SDAP_QFI')
            sn = ((data[0] & 15) << 8) | data[1]
            key = ue, item.lcid, sn
            if key in self.pdcp_delivered:
                continue
            self.pdcp_delivered.add(key)
            if flow not in self.pdcp_windows:
                self.pdcp_windows[flow] = S.PdcpOutOfOrderWindow(self.pdcp_duration)
            if self.pdcp_windows[flow].receive(sn, receipt_tick):
                token, birth, deadline = self.private_bindings[key]
                self.gateway.bind_decoded(token, key, len(data) - 3)
                completed.append(B.CompletedMessage(ue, item.lcid, sn, data[3:],
                                                    token, birth, deadline))
        public['rlc'] = tuple(headers)
        return B.RxResult(public, tuple(completed))


class VariableRuntime(P.IndexedScenarioRuntime):
    def __init__(self, phase):
        law, endpoint = M.binding(phase, scope='technical_subset')
        super().__init__(law=law, endpoints=endpoint, horizon_end_tick=HORIZON,
                         gateway_policy='causal_fifo', mode='IDEAL_STRUCTURE')
        P.W.bind_profile(self)
        self._sr_occasion_ues = defaultdict(list)
        self._sr_audit = defaultdict(M.audit_deque)
        self._cqf = VariableGateway(endpoint)
        self._rx = VariableRx(self.profile['mac_and_bearer']['t_reassembly_ticks'],
                              self._cqf, endpoint)
        self.profile['successor_identity'] = IDENTITY

    def _ue(self, ue):
        if ue not in self._ues:
            local = VariableBearer(ue, owner=self)
            self._ues[ue] = local
            self._index_ue(ue, local)
        return self._ues[ue]

    def _transmit_frozen(self, key):
        super()._transmit_frozen(key)
        a = self._assembled[key]
        if a.rnti == 'CG':
            if a.pdu is not None:
                self.costs['CG_actual_PRB_symbols'] += 24
            if a.start >= PERIODIC_SOURCE_END:
                self.costs['CG_tail_reserved_PRB_symbols'] += 24
                if a.pdu is not None:
                    self.costs['CG_tail_actual_PRB_symbols'] += 24
        elif a.pdu is not None:
            self.costs['DG_actual_PRB_symbols'] += 2 * self._issued[key][0].width

    def advance(self, until):
        # Expired TX intervals cannot overlap any subsequent SR. The full
        # grant and transmission histories remain available in _issued and trace.
        if self._actual_intervals:
            self._actual_intervals[:] = [r for r in self._actual_intervals if r[2] > self.tick]
        return super().advance(until)

    def register_variable_sources(self, rows, *, technical_subset):
        R.require(not self._started and not self._messages, 'register_one_source_batch_before_run')
        rows = tuple(rows)
        tokens, slots, events = set(), set(), set()
        counts = Counter()
        prepared = []
        for token, ue, cls, birth, deadline, app in rows:
            R.require(type(token) is str and token and token not in tokens, 'duplicate_or_invalid_token')
            R.require(type(ue) is int and 0 <= ue < 10000, 'invalid_UE')
            R.require(type(birth) is int and birth >= 0 and birth % R.MS == 0, 'source_grid')
            R.require(type(deadline) is int, 'deadline_in_integer_ticks')
            R.require(isinstance(app, (bytes, bytearray, memoryview)), 'bytes_payload_required')
            app = bytes(app)
            R.require((ue, cls, birth) not in slots, 'duplicate_source_slot')
            if cls == 'E2':
                R.require(ue >= 4 and ue not in events and birth < EVENT_SOURCE_END and
                          100 <= len(app) <= 200 and deadline == birth + 50 * R.MS,
                          'variable_event_source_contract')
                events.add(ue)
            else:
                R.require(cls in M.C.PERIODIC, 'unknown_periodic_class')
                owner, period, phase = M.C.PERIODIC[cls]
                R.require(ue == owner and birth < PERIODIC_SOURCE_END and
                          birth // R.MS % period == phase and len(app) == 20 and
                          deadline == birth + R.MS, 'periodic_source_contract')
            tokens.add(token)
            slots.add((ue, cls, birth))
            counts[cls] += 1
            message = replace(R.spec(token, birth, deadline, cls), payload_bytes=len(app))
            prepared.append((ue, cls, token, app, message))
        if not technical_subset:
            expected = Counter(E2=1400)
            expected.update({cls: len(range(offset, 1050, period))
                             for cls, (_, period, offset) in M.C.PERIODIC.items()})
            R.require(counts == expected, 'registered_source_population_mismatch')
        for ue, cls, token, app, msg in prepared:
            point = self.law.availability(cls, msg.generation_tick)
            self._messages[token], self._availability[token] = msg, point
            self._source_meta[ue].append(dict(token=token, class_id=cls,
                                              generation_tick=msg.generation_tick,
                                              deadline_tick=msg.deadline_tick))
            self._push(msg.generation_tick, 0, 'application', (ue, token))
            self._push(point.tick, 1, 'available', (ue, cls, token, app, msg))
        self._source_receipt = dict(identity=IDENTITY, class_counts=dict(counts),
                                    full_population=not technical_subset)

    def terminal_summary(self, *, require_complete=False):
        out = super().terminal_summary(require_complete=require_complete)
        out.update(identity=IDENTITY, source_contract=self._source_receipt,
                   source_scope='variable_event_development' if self._source_receipt['full_population']
                   else 'technical_subset')
        return out


def make_runtime(rows, phase, *, technical_subset=False):
    """Rows are (private token, UE, class, generation tick, deadline tick, application bytes)."""
    R.require(phase in (0, R.MS // 16), 'registered_gateway_phase_pair')
    runtime = VariableRuntime(phase)
    runtime.register_variable_sources(rows, technical_subset=technical_subset)
    return runtime, M.DeltaPort(runtime)
