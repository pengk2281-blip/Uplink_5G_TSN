"""Common TD/VQ successor wiring; no execution on import or implicit training.

The private CQF journal stays in the runner. Public actors receive ONLY the
public adapter. Complete checkpoint transport reuses the verified predecessor.
"""
from collections import Counter
from fractions import Fraction
import heapq
import pickle
from r20_6g_tsn.research import kj1_deterministic_recovery_core_v1 as K


def restore_deliveries(items, pending, sequence):
    value = DeliveryJournalMap()
    dict.update(value, items)
    value.pending, value.sequence = pending, sequence
    return value


class DeliveryJournalMap(dict):
    """Preserve CQF mapping semantics; append future completions to a min heap.

    CQF records completion at its last service boundary, BEFORE actual finish.
    No label becomes payable until drain(until) reaches that finish.
    """
    def __init__(self):
        super().__init__()
        self.pending, self.sequence = [], 0

    def __setitem__(self, token, finish):
        if token in self:
            if self[token] != finish: raise ValueError('conflicting endpoint receipt')
            return
        dict.__setitem__(self, token, finish)
        self.sequence += 1
        heapq.heappush(self.pending, (finish, self.sequence, token))

    def __reduce_ex__(self, protocol):
        return restore_deliveries, (dict(self), self.pending, self.sequence)

    def drain(self, until):
        rows = []
        while self.pending and self.pending[0][0] <= until:
            finish, _, token = heapq.heappop(self.pending)
            rows.append((token, finish))
        return rows


class TDRunner(K.Runner):
    def __init__(self, *, role, use_vq, guard, technical=False):
        if not (role.startswith('TRAIN/') or role.startswith('EVAL/')):
            raise ValueError('explicit data role required')
        super().__init__(guard)
        from r20_6g_tsn.research.kj1_td_vq_public_v1 import PublicDebtAdapter
        self.public = PublicDebtAdapter(use_vq=use_vq, protocol_bytes=23,
            deadline_ticks=2*K.A.MS, source_end_tick=1000*K.A.MS, guard=self.check)
        if self.runtime._cqf.core.deliveries:
            raise ValueError('new runner must start before any delivery')
        self.runtime._cqf.core.deliveries = DeliveryJournalMap()
        self.role, self.technical = role, technical
        self.endpoint_log = []  # PRIVATE labels; never passed to public adapter.
        self.endpoint_counts = Counter()
        self.paid_timely = 0

    def advance(self, point):
        with self.transition():
            self.timed('environment_events', self.runtime.advance, point)
            additions = []
            while self.cursor < len(self.runtime._public) and self.runtime._public[self.cursor][0] < point:
                additions.append(self.runtime._public[self.cursor]); self.cursor += 1
            self.timed('public_observation', self.public.observe, point, additions)
            self.timed('private_endpoint_log', self._drain_endpoint, point)

    def _drain_endpoint(self, point):
        for token, finish in self.runtime._cqf.core.deliveries.drain(point):
            source = self._source_rows[token]
            if finish < source['generation_tick']: raise ValueError('completion before generation')
            timely = finish <= source['deadline_tick']
            self.endpoint_log.append(dict(token=token, class_id=source['class_id'],
                generation_tick=source['generation_tick'], deadline_tick=source['deadline_tick'],
                finish_tick=finish, observed_tick=point, timely=timely))
            if timely:
                self.paid_timely += 1
                self.endpoint_counts[source['class_id']] += 1


class TDSession:
    """One real execution path shared by VQ and noVQ; saving allowed mid-root.

    Complete replay eligibility requires the fixed full business source and
    endpoint. A small technical fixture can only produce a dry-run replay.
    """
    def __init__(self, runner, learner, *, end_tick, binding, technical=False):
        self.runner, self.learner = runner, learner
        self.end_tick, self.binding, self.technical = end_tick, dict(binding), technical
        if not technical and end_tick != K.C.CHARGED_END:
            raise ValueError('fixed complete endpoint required')
        self.ticks = tuple(K.C.control_ticks(end_tick))
        self.loop = dict(control_index=0, open=False, grants=0, journal_rows=0,
                         selection_attempts=0, paid_cursor=0, complete=False)
        self.rows = []
        self.payload_bytes = 0

    def _pay_previous(self):
        count = self.runner.paid_timely - self.loop['paid_cursor']
        if self.rows:
            if self.rows[-1]['kind'] != 'advance': raise ValueError('reward before closed control')
            self.rows[-1]['reward'] = Fraction(count, 11500)
        elif count:
            raise ValueError('uncovered endpoint receipt')
        self.loop['paid_cursor'] = self.runner.paid_timely

    def step(self):
        from r20_6g_tsn.research.kj1_td_vq_public_v1 import select
        if self.loop['complete']: raise ValueError('complete session already closed')
        if not self.loop['open']:
            i = self.loop['control_index']
            if i == len(self.ticks):
                self.runner.advance(self.end_tick); self._pay_previous()
                if not self.rows: raise ValueError('empty trajectory')
                self.rows[-1]['terminated'] = True
                self.loop['complete'] = True
                return None
            self.runner.advance(self.ticks[i]); self._pay_previous()
            self.loop['open'] = True
        self.runner.check()
        # Commit and metadata append form one resumable boundary. If anything
        # fails after a policy draw, this session is not declared resumable.
        with self.runner.transition():
            action, row, root, child, parts = select(self.learner, self.runner.public)
            self.runner.check_action(action)
            row.update(K.action_row(self.runner, action))
            row['reward'] = Fraction(0)
            nbytes = len(row['root_payload']) + len(row['child_payload'] or b'')
            if self.payload_bytes + nbytes > self.learner.max_buffer_bytes:
                raise RuntimeError('complete replay storage cap, no trimming')
            if action.kind == 'advance':
                self.loop['open'] = False
                self.loop['control_index'] += 1
            else:
                self.runner.commit(action)
                self.loop['grants'] += 1
            self.rows.append(row); self.payload_bytes += nbytes
            self.loop['journal_rows'] += 1
            self.loop['selection_attempts'] += 1
        return action, row, parts

    def replay(self, *, technical=False):
        from r20_6g_tsn.research.kj1_td_joint_learner_v1 import CompleteControlReplay
        if not self.loop['complete']: raise ValueError('partial replay cannot update')
        if self.technical and not technical: raise ValueError('technical fixture cannot train')
        if not self.technical:
            if len(self.runner._source_rows) != 11500: raise ValueError('full source denominator required')
            if Counter(x['class_id'] for x in self.runner._source_rows.values()) != Counter(K.C.EXPECTED_COUNTS):
                raise ValueError('five class source contract')
        bindings = dict(self.binding, technical_only=self.technical,
                        generated=len(self.runner._source_rows), end_tick=self.end_tick,
                        complete_endpoint=self.loop['complete'] and self.end_tick==K.C.CHARGED_END)
        return CompleteControlReplay(self.rows, role=self.runner.role, end_tick=self.end_tick,
            complete=True, denominator=11500, bindings=bindings, technical_only=self.technical)

    def save(self, folder, name, *, accounting):
        bundle = dict(runner=self.runner, loop=dict(self.loop),
            session=self.learner.snapshot(), rows=self.rows, end_tick=self.end_tick,
            technical=self.technical, payload_bytes=self.payload_bytes)
        return K.save_checkpoint(folder, name, bundle, self.binding, accounting)

    @classmethod
    def restore(cls, folder, receipt, *, binding, learner, guard):
        bundle = K.load_checkpoint(folder, receipt, binding, guard)
        learner.restore_snapshot(bundle['session'])
        value = cls(bundle['runner'], learner, end_tick=bundle['end_tick'],
                    binding=binding, technical=bundle['technical'])
        value.loop, value.rows = bundle['loop'], bundle['rows']
        value.payload_bytes = bundle['payload_bytes']
        return value, bundle['accounting']

    def semantic_digest(self):
        from r20_6g_tsn.research.kj1_td_joint_learner_v1 import content_digest
        # Hash exact field/byte content, not pickle's shared-object memo IDs.
        return dict(environment=K.signatures(self.runner),
            VQ=self.runner.public.debt.snapshot(),
            pending_endpoint_heap=list(self.runner.runtime._cqf.core.deliveries.pending),
            endpoint_sequence=self.runner.runtime._cqf.core.deliveries.sequence,
            private_endpoint_log=self.runner.endpoint_log,
            class_counts=dict(self.runner.endpoint_counts),
            paid=self.runner.paid_timely, loop=dict(self.loop),
            replay_sha256=content_digest(self.rows),
            model=self.learner.parameter_digest(),
            rng=bytes(self.learner.generator.get_state().tolist()).hex())
