"""Causal interval ledger for periodic reports behind a gateway's aggregate BSR.

Byte units are IP bytes offered to the gateway radio, including packet overhead.
Across report deadlines the executor retains unsent bytes in periodic FIFO order.
Within a transport block the unknown asynchronous traffic has priority. No
assumption on its arrivals, volume, or payload identity is required here.
"""

from collections import deque
from dataclasses import dataclass
import heapq

from .standard_nr_kj1_bearer_v1 import bsr_range


@dataclass(frozen=True)
class DebtSnapshot:
    """Radio backlog bounds for the latest report and accumulated older FIFO work.

    remaining_lower is optimistic about already-started grants, including ones
    without visible feedback. pending_capacity is a separate commitment ledger;
    subtracting it again from remaining_lower would double count possible service.
    confirmed_* locates service as of publicly received BSR samples. An expired
    report remains identifiable from deadline_ns until superseded at next release.
    """

    release_ns: int | None
    deadline_ns: int | None
    remaining_lower: int
    remaining_upper: int
    older_lower: int
    older_upper: int
    confirmed_lower: int
    confirmed_upper: int
    pending_count: int
    pending_capacity: int

    def capacity_shortfall(self, remaining_public_capacity_bytes: int) -> tuple[int, int]:
        """FIFO bytes beyond a supplied timely capacity budget (ignore future async).

        Use a public opportunity bound, never the realized future resource path.
        If the budget is optimistic, a positive lower gap certifies resource
        insufficiency. A zero gap alone does not establish timely completion.
        """
        if remaining_public_capacity_bytes < 0:
            raise ValueError("remaining capacity must be nonnegative")
        return (
            max(0, self.older_lower + self.remaining_lower - remaining_public_capacity_bytes),
            max(0, self.older_upper + self.remaining_upper - remaining_public_capacity_bytes),
        )


@dataclass
class _Grant:
    serial: int
    start_ns: int
    capacity: int
    feedback_due_ns: int | None
    possible_after: int = 0
    report: tuple[int, int] | None = None


class PeriodicServiceDebt:
    """One gateway, one registered periodic stream, initially empty.

    issue() records the public authorization at booking, not at transmission.
    observe_bsr() submits a timestamped observation, snapshot() makes it
    effective only strictly after its public delivery. Repeated cuts are
    supported for sequential within-batch booking. All snapshots are online,
    monotone in time; reading a snapshot never consults the private queue.
    """

    def __init__(self, first_release_ns: int, period_ns: int, relative_deadline_ns: int,
                 report_bytes: int, source_end_ns: int):
        if min(first_release_ns, source_end_ns) < 0 or min(
            period_ns, relative_deadline_ns, report_bytes
        ) <= 0:
            raise ValueError("invalid public periodic stream contract")
        self.first_release_ns = first_release_ns
        self.period_ns = period_ns
        self.relative_deadline_ns = relative_deadline_ns
        self.report_bytes = report_bytes
        self.source_end_ns = source_end_ns
        self._last_cut = -1
        self._last_serial = -1
        self._last_start = -1
        self._grants: dict[int, _Grant] = {}
        self._transmissions: deque[_Grant] = deque()
        self._pending: dict[int, int] = {}
        self._pending_capacity = 0
        self._feedback_deadlines: list[tuple[int, int]] = []
        self._observations: list[tuple[int, int, int]] = []
        self._possible = 0
        self._proven = 0
        self._possible_at_public_sample = 0

    def _count_releases(self, time_ns: int) -> int:
        # The generator is stopped at source_end, while the ledger and radio drain.
        last = min(time_ns, self.source_end_ns - 1)
        return max(0, (last - self.first_release_ns) // self.period_ns + 1)

    def issue(self, serial: int, start_ns: int, capacity_bytes: int,
              feedback_due_ns: int | None) -> None:
        """Book with its known capacity ceiling; actual goodput may be smaller.

        Use None if the public protocol gives no last reply time.
        """
        if (serial <= self._last_serial or start_ns <= self._last_start
                or start_ns < self._last_cut or capacity_bytes < 0):
            raise ValueError("invalid grant order, time or byte capacity")
        if feedback_due_ns is not None and feedback_due_ns < start_ns:
            raise ValueError("feedback deadline precedes the transmission")
        grant = _Grant(serial, start_ns, capacity_bytes, feedback_due_ns)
        self._grants[serial] = grant
        self._transmissions.append(grant)
        self._pending[serial] = capacity_bytes
        self._pending_capacity += capacity_bytes
        if feedback_due_ns is not None:
            heapq.heappush(self._feedback_deadlines, (feedback_due_ns, serial))
        self._last_serial, self._last_start = serial, start_ns

    def observe_bsr(self, public_ns: int, sample_ns: int, serial: int, index: int) -> None:
        """Queue a post-packing aggregate short-BSR tied to an issued grant."""
        grant = self._grants.get(serial)
        if grant is None or grant.start_ns != sample_ns or public_ns < sample_ns:
            raise ValueError("BSR does not identify its issued transmission")
        if grant.report is not None:
            first_public_ns, first_index = grant.report
            if index != first_index:
                raise ValueError("conflicting duplicate grant feedback")
            if public_ns >= first_public_ns:
                return
        if public_ns < self._last_cut:
            raise ValueError("observation arrived after its eligible decision cut")
        if grant.feedback_due_ns is not None and public_ns > grant.feedback_due_ns:
            raise ValueError("observation exceeds the declared public reply bound")
        bsr_range(index, 5)
        grant.report = (public_ns, index)
        heapq.heappush(self._observations, (public_ns, serial, index))

    def _retire(self, serial: int) -> None:
        self._pending_capacity -= self._pending.pop(serial, 0)

    def snapshot(self, cut_ns: int) -> DebtSnapshot:
        if cut_ns < self._last_cut:
            raise ValueError("decision cuts must be monotone")
        self._last_cut = cut_ns

        # Even with unlimited unknown async traffic, periodic service (X) can
        # never exceed the issued capacities nor the bytes already generated.
        while self._transmissions and self._transmissions[0].start_ns <= cut_ns:
            grant = self._transmissions.popleft()
            generated = self._count_releases(grant.start_ns) * self.report_bytes
            self._possible = min(generated, self._possible + grant.capacity)
            grant.possible_after = self._possible

        # For a BSR sampled at s with finite upper bound H:
        # X(s) >= periodic bytes generated by s - H. Later service is monotone,
        # so max over received samples is safe even with reordered notifications.
        while self._observations and self._observations[0][0] < cut_ns:
            _, serial, index = heapq.heappop(self._observations)
            grant = self._grants[serial]
            _, upper = bsr_range(index, 5)
            if upper is not None:
                generated = self._count_releases(grant.start_ns) * self.report_bytes
                lower_service = generated - upper
                if lower_service > grant.possible_after:
                    raise ValueError("public BSR contradicts calendar or recorded grant capacity")
                self._proven = max(self._proven, lower_service)
            self._possible_at_public_sample = max(self._possible_at_public_sample, grant.possible_after)
            self._retire(serial)
        while self._feedback_deadlines and self._feedback_deadlines[0][0] < cut_ns:
            _, serial = heapq.heappop(self._feedback_deadlines)
            # Silence after a known timeout retires an outstanding reservation.
            # It does not certify any bytes of this report as successfully sent.
            self._retire(serial)

        count = self._count_releases(cut_ns)
        if not count:
            return DebtSnapshot(None, None, 0, 0, 0, 0, 0, 0, len(self._pending), self._pending_capacity)
        generated = count * self.report_bytes
        older = generated - self.report_bytes
        release = self.first_release_ns + (count - 1) * self.period_ns
        return DebtSnapshot(
            release_ns=release,
            deadline_ns=release + self.relative_deadline_ns,
            # FIFO maps any bound on cumulative service to outstanding bytes
            # of this particular generation. Overservice never earns credit.
            remaining_lower=min(self.report_bytes, generated - self._possible),
            remaining_upper=min(self.report_bytes, generated - self._proven),
            older_lower=max(0, older - self._possible),
            older_upper=max(0, older - self._proven),
            # Bounds on current-generation service as of the latest BSR sample
            # visible at this cut; they are not application delivery receipts.
            confirmed_lower=max(0, self._proven - older),
            confirmed_upper=max(0, self._possible_at_public_sample - older),
            pending_count=len(self._pending),
            pending_capacity=self._pending_capacity,
        )
