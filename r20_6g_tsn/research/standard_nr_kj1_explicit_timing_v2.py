"""Frozen-scope timing successor; see the V2 protocol for scientific limits.

This implements a conditional NR-inspired structural model, not NR conformance
or calibrated hardware. All application/assembly times remain explicit inputs.
The immutable V1 supplies the dispatcher and byte/reassembly/CQF machinery.
"""
from __future__ import annotations

from r20_6g_tsn.research import standard_nr_kj1_explicit_timing_v1 as V1

R, F = V1.R, V1.F
TimingPoint = V1.TimingPoint
IDENTITY = 'KJ1_EXPLICIT_AVAILABILITY_AND_ASSEMBLY_V2'


class TimingLedger(F.FineLedger):
    def admit(self, grant):
        # Check actual DCI order in both directions, independent of the order
        # in which a technical caller registers future authorizations.
        for prior in self.grants:
            if prior.ue != grant.ue:
                continue
            early, late = sorted((prior, grant), key=lambda g: g.control[1])
            if early.control[1] != late.control[1]:
                R.require(late.interval[0] >= early.interval[1],
                          'single_pool_DCI_PUSCH_order')
        # Frequency disjointness does not give one UE two simultaneous PUSCHs.
        if any(ue == grant.ue for ue, _, _ in R.periodic_owner(grant.epoch)):
            a, b = R.span(grant.epoch, 1, 2)
            start, end = grant.interval
            R.require(max(a, start) >= min(b, end), 'same_UE_CG_DG_PUSCH_overlap')
        return super().admit(grant)


class ExplicitTimingRuntime(V1.ExplicitTimingRuntime):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.profile['successor_identity'] = IDENTITY
        self.profile['discard_policy'] = 'original_application_deadline_unsubmitted_only'
        self.ledger = TimingLedger(self.parent, self.profile)
        self._pid_assemblies = {}
        for epoch in range(self.horizon_end_tick // R.MS):
            for ue, cls, _ in R.periodic_owner(epoch):
                key = f'CG:{epoch}:{cls}'
                _, end = R.span(epoch, 1, 2)
                self._reserve_pid(key, ue, 0, self._assembly_plans[key].tick, end)

    def _check_pid(self, key, ue, pid, assembly, end):
        # A deliberately restricted lifecycle: bind at assembly and retain the
        # active slot through decoder completion. No speculative PDU queue is
        # modelled. This is an admission boundary, not a universal NR timing law.
        release = end + R.DECODE + 1
        for old_key, start, stop in self._pid_assemblies.get((ue, pid), ()):
            R.require(max(start, assembly) >= min(stop, release),
                      'HARQ_assembly_lifetime_overlap:' + old_key + ':' + key)

    def _reserve_pid(self, key, ue, pid, assembly, end):
        self._check_pid(key, ue, pid, assembly, end)
        self._pid_assemblies.setdefault((ue, pid), []).append(
            (key, assembly, end + R.DECODE + 1))

    def inject_message(self, ue, class_id, generation_tick, token, **kwargs):
        R.require(type(ue) is int, 'integer_UE_required')
        R.require(type(token) is str and bool(token), 'nonempty_string_source_token_required')
        return super().inject_message(ue, class_id, generation_tick, token, **kwargs)

    def issue(self, grant, *, assembly: TimingPoint, mode='new', rv=0, rnti='C'):
        R.require(rnti == 'C', 'V2_dynamic_scope_requires_C_RNTI')
        R.require(mode in ('new', 'retx'), 'grant_mode')
        for name, value, allowed in (('UE', grant.ue, range(10000)),
                                    ('PID', grant.pid, range(16)),
                                    ('NDI', grant.ndi, range(2)), ('RV', rv, range(4))):
            R.require(type(value) is int and value in allowed, 'invalid_' + name)
        R.require(type(grant.grant_id) is str and bool(grant.grant_id)
                  and not grant.grant_id.startswith('CG:'), 'reserved_or_invalid_grant_id')
        R.require(isinstance(assembly, TimingPoint), 'explicit_assembly_required')
        self._check_pid(grant.grant_id, grant.ue, grant.pid, assembly.tick, grant.interval[1])
        super().issue(grant, assembly=assembly, mode=mode, rv=rv, rnti=rnti)
        self._reserve_pid(grant.grant_id, grant.ue, grant.pid, assembly.tick, grant.interval[1])

    def _restart_retx_bsr(self, ue):
        due = self.tick + self.profile['mac_and_bearer']['retx_bsr_timer_ticks']
        self._retx_bsr[ue] = due
        # Existing expire dispatch checks the CURRENT due time. Old events left
        # by a restart cannot expire a newer timer or trigger a second report.
        self._push(due, 5, 'expire', ue)

    def _grant_received(self, key):
        super()._grant_received(key)
        if key in self._received_new:
            self._restart_retx_bsr(self._issued[key][0].ue)

    def _assemble(self, key, ue, epoch):
        if epoch is None:
            grant, mode, _, rnti = self._issued[key]
            old = self._ue(ue).buffers.get(grant.pid)
            actual_new = (old is None or old.origin_rnti in ('CG', 'CS')
                          or old.ndi != grant.ndi)
            R.require(actual_new == (mode == 'new'), 'grant_mode_NDI_identity_mismatch')
        super()._assemble(key, ue, epoch)
        a = self._assembled[key]
        if a.fresh and a.pdu is not None and a.pdu.contains_bsr:
            self._restart_retx_bsr(ue)

    def _transmit_frozen(self, key):
        R.require(key in self._assembled, 'TX_without_registered_assembly')
        a = self._assembled[key]
        R.require(self.tick == a.start, 'TX_time_mismatch')
        local = self._ue(a.ue)
        self._expire_and_timers(a.ue, self.tick)
        if a.mode != 'retx' and local.bsr_revision == a.bsr_revision:
            local.bsr_pending, local.sr_pending, local.bsr_reason = a.flags_after_assembly
            if not local.sr_pending:
                self._cancel_sr(a.ue, 'frozen_MAC_PDU_at_TX')
        key_pid = a.ue, a.pid
        new_tb = a.rnti == 'CG' or a.rnti == 'C' and (
            self._receiver_ndi.get(key_pid) != a.ndi
            or self._receiver_origin.get(key_pid) in ('CG', 'CS'))
        if new_tb:
            self._rx.harq_seen.pop(key_pid, None)
        self._receiver_ndi[key_pid], self._receiver_origin[key_pid] = a.ndi, a.rnti
        success = self._success(key, a.pdu)
        self.costs['actual_PUSCH_transmissions'] += int(a.pdu is not None)
        if a.pdu is not None:
            self._actual_intervals.append((a.ue, a.start, a.end))
        # Timer restart belongs to fresh BSR generation, not this transmission.
        self.trace.append((a.start, key, 'transmit' if a.pdu else 'skip',
                           len(a.pdu.raw) if a.pdu else 0))
        self._push(a.end+R.DECODE, 20, 'receive',
                   (key, a.ue, a.pid, a.ndi, a.pdu, success, a.end))

    def qualification(self):
        return dict(identity=IDENTITY, nr_conformance_certified=False,
                    field_timing_calibrated=False, full_business_comparison_ready=False,
                    legacy_predictors_qualified=False,
                    timing_reference_is_verified_measurement=False,
                    discard_policy=self.profile['discard_policy'],
                    reception=self.mode,
                    pid_reuse='assembly_at_or_after_previous_decode_plus_one_tick')

    def terminal_summary(self, *, require_complete=False):
        """Private offline settlement; never a controller observation.

        An evaluation window is complete only after every registered source's
        ORIGINAL deadline has elapsed. Unknown real-world timing stays unknown.
        """
        delivered = self.validation()['deliveries']
        classes = {}
        source_classes = {row['token']: row['class_id']
                          for rows in self._source_meta.values() for row in rows}
        complete = self.tick == self.horizon_end_tick and all(
            m.deadline_tick <= self.tick for m in self._messages.values())
        R.require(not require_complete or complete, 'incomplete_original_deadline_horizon')
        for token, m in self._messages.items():
            cls = source_classes[token]
            row = classes.setdefault(cls, dict(registered=0, generated=0, timely=0,
                late=0, expired_undelivered=0, pending=0, future=0))
            row['registered'] += 1
            row['generated'] += int(m.generation_tick <= self.tick)
            if token in delivered:
                status = 'timely' if delivered[token] <= m.deadline_tick else 'late'
            elif m.generation_tick > self.tick:
                status = 'future'
            elif m.deadline_tick <= self.tick:
                status = 'expired_undelivered'
            else:
                status = 'pending'
            row[status] += 1
        return dict(identity=IDENTITY, tick=self.tick, complete=complete,
                    registered_source_count=len(self._messages), classes=classes,
                    qualification=self.qualification())

