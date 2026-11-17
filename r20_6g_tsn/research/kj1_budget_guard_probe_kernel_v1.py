"""Standalone budget-guard kernels for a technical probe, never an E1 worker.

The baseline reproduces the budget checks in
``standard_nr_kj1_factorized_e1_v1.worker.guard``.  The candidate moves the
inactive-phase scan to explicit state changes.  Neither kernel imports a
scientific runner, opens data, starts work, or changes the production guard.

``caps`` and ``spent`` are copied without changing insertion order.  Treat caps
as fixed and update spent/phase/phase_start only through ``set_state``.  The
caller commits elapsed phase time before that update, as E1's switch does.
``set_state`` consumes no clock values and raises no budget timeout, including
when it receives an already exhausted phase after a checked=False switch.

This module has no executable entry point.  ``validate_equivalence`` is an
explicitly invoked, deterministic fake-clock check; importing is not validation.
"""

from collections.abc import Callable, Mapping
from itertools import permutations
import math
from time import perf_counter


class _BudgetGuardState:
    """Shared state/reporting only; hot-path checks remain visible below."""

    def __init__(
        self,
        caps: Mapping[str, float],
        spent: Mapping[str, float],
        phase: str,
        phase_start: float,
        deadline: float,
        overhead: str,
        clock: Callable[[], float] = perf_counter,
        tail: Callable[[float], None] | None = None,
    ) -> None:
        self.caps = dict(caps)
        self.deadline = deadline
        self.overhead = overhead
        self.clock = clock
        self.tail = tail
        self.next_check = 0.0
        self.call_count = 0
        self.set_state(spent, phase, phase_start)

    def set_state(
        self, spent: Mapping[str, float], phase: str, phase_start: float
    ) -> None:
        self.spent = dict(spent)
        self.phase = phase
        self.phase_start = phase_start

    def clocked(self) -> dict[str, float]:
        """Build a phase-seconds snapshot only when explicitly reporting."""
        phase_now = self.clock()
        return dict(
            self.spent,
            **{self.phase: self.spent.get(self.phase, 0) + phase_now - self.phase_start},
        )


class BaselineBudgetGuard(_BudgetGuardState):
    """Two clock reads, a fresh dict and the original ordered all-phase scan."""

    def __call__(self) -> None:
        self.call_count += 1
        now = self.clock()
        if now >= self.deadline:
            raise TimeoutError("E1_TOTAL_WALL")
        phase_now = self.clock()
        clocked = dict(
            self.spent,
            **{self.phase: self.spent.get(self.phase, 0) + phase_now - self.phase_start},
        )
        for name, value in clocked.items():
            limit = self.caps[name] - (10 if name == self.overhead else 0)
            if value >= limit:
                raise TimeoutError("PHASE_WALL:" + name)
        if now < self.next_check:
            return
        self.next_check = now + .1
        if self.tail is not None:
            self.tail(now)


class CachedBudgetGuard(_BudgetGuardState):
    """Cache inactive exhaustion and active limits, preserving check order.

    Keep ``spent_active + phase_now - phase_start`` left-associated.  Converting
    it to an absolute deadline or ``spent_active + (phase_now-phase_start)``
    changes floating-point rounding at a budget boundary.
    """

    def set_state(
        self, spent: Mapping[str, float], phase: str, phase_start: float
    ) -> None:
        super().set_state(spent, phase, phase_start)
        self._spent_active = self.spent.get(phase, 0)
        self._active_limit = self.caps[phase] - (10 if phase == self.overhead else 0)
        active_position = len(self.spent)  # A missing active key is appended.
        first_inactive_position = len(self.spent) + 1
        first_inactive = None
        for position, (name, value) in enumerate(self.spent.items()):
            if name == phase:
                active_position = position
            elif first_inactive is None:
                limit = self.caps[name] - (10 if name == self.overhead else 0)
                if value >= limit:
                    first_inactive = name
                    first_inactive_position = position
        self._first_inactive = first_inactive
        self._inactive_before_active = first_inactive_position < active_position

    def __call__(self) -> None:
        self.call_count += 1
        now = self.clock()
        if now >= self.deadline:
            raise TimeoutError("E1_TOTAL_WALL")
        phase_now = self.clock()
        active_value = self._spent_active + phase_now - self.phase_start
        if self._inactive_before_active:
            raise TimeoutError("PHASE_WALL:" + self._first_inactive)
        if active_value >= self._active_limit:
            raise TimeoutError("PHASE_WALL:" + self.phase)
        if self._first_inactive is not None:
            raise TimeoutError("PHASE_WALL:" + self._first_inactive)
        if now < self.next_check:
            return
        self.next_check = now + .1
        if self.tail is not None:
            self.tail(now)


class _ScriptedClock:
    """An exact read-count oracle; no wall clock, sleeping or environment work."""

    def __init__(self) -> None:
        self.values: tuple[float, ...] = ()
        self.position = 0
        self.read_count = 0

    def feed(self, values: tuple[float, ...]) -> None:
        self.assert_exhausted()
        self.values = values
        self.position = 0

    def __call__(self) -> float:
        if self.position >= len(self.values):
            raise AssertionError("unexpected clock read")
        value = self.values[self.position]
        self.position += 1
        self.read_count += 1
        return value

    def assert_exhausted(self) -> None:
        if self.position != len(self.values):
            raise AssertionError("missing clock read")


def _fixed_cases() -> list[dict]:
    """All cases are fixed; permutations enumerate six specified key orders."""
    cases = []

    def call(now, phase_now=None, error=None, tail=False):
        times = (now,) if phase_now is None else (now, phase_now)
        return dict(op="call", times=times, error=error, tail=tail)

    def state(spent, phase, phase_start):
        return dict(op="state", spent=spent, phase=phase, phase_start=phase_start)

    def report(phase_now, expected):
        return dict(op="report", times=(phase_now,), expected=expected)

    def add(name, spent, phase, phase_start, actions, caps=None, deadline=100.0):
        cases.append(dict(
            name=name,
            init=dict(caps=caps or {"overhead": 100.0, "alpha": 5.0, "beta": 5.0},
                      spent=spent, phase=phase, phase_start=phase_start,
                      deadline=deadline, overhead="overhead"),
            actions=actions,
        ))

    for order in permutations(("overhead", "alpha", "beta")):
        spent = {key: (0.0 if key == "overhead" else 5.0) for key in order}
        first = next(key for key in order if key != "overhead")
        add("insertion_order_" + "_".join(order), spent, "alpha", 10.0,
            [call(10.0, 10.0, "PHASE_WALL:" + first)])

    add("first_of_multiple_inactive", {"gamma": 4.0, "beta": 5.0, "alpha": 0.0},
        "alpha", 10.0, [call(10.0, 10.0, "PHASE_WALL:gamma")],
        caps={"alpha": 5.0, "beta": 5.0, "gamma": 4.0, "overhead": 100.0})
    add("inactive_after_safe_active", {"alpha": 0.0, "beta": 5.0}, "alpha", 10.0,
        [call(10.0, 10.0, "PHASE_WALL:beta")])
    add("absent_active_appended_after_inactive", {"beta": 5.0, "overhead": 0.0},
        "alpha", 0.0, [call(10.0, 10.0, "PHASE_WALL:beta")])
    add("absent_active_reporting_order", {"beta": 0.0, "overhead": 0.0}, "alpha", 10.0,
        [call(10.25, 10.5, tail=True),
         report(10.75, {"beta": 0.0, "overhead": 0.0, "alpha": .75})])

    below_one = math.nextafter(1.0, -math.inf)
    above_one = math.nextafter(1.0, math.inf)
    for label, value, error in (
        ("below", below_one, None),
        ("equal", 1.0, "PHASE_WALL:alpha"),
        ("above", above_one, "PHASE_WALL:alpha"),
    ):
        add("active_nextafter_" + label, {"alpha": 0.0}, "alpha", 0.0,
            [call(value, value, error, tail=error is None)], caps={"alpha": 1.0})
        add("inactive_nextafter_" + label, {"beta": value, "alpha": 0.0}, "alpha", 0.0,
            [call(0.0, 0.0, None if error is None else "PHASE_WALL:beta",
                  tail=error is None)], caps={"alpha": 1.0, "beta": 1.0})

    for label, phase_now, error in (
        ("below", math.nextafter(10.0, -math.inf), None),
        ("equal", 10.0, "PHASE_WALL:overhead"),
        ("above", math.nextafter(10.0, math.inf), "PHASE_WALL:overhead"),
    ):
        add("ten_second_reserve_" + label, {"overhead": 0.0}, "overhead", 0.0,
            [call(phase_now, phase_now, error, tail=error is None)], caps={"overhead": 20.0})
    add("reserve_only_applies_to_overhead", {"alpha": 0.0}, "alpha", 0.0,
        [call(10.0, 10.0, tail=True)], caps={"alpha": 20.0})
    add("inactive_overhead_reserve", {"overhead": 10.0, "alpha": 0.0}, "alpha", 0.0,
        [call(0.0, 0.0, "PHASE_WALL:overhead")], caps={"overhead": 20.0, "alpha": 20.0})

    for label, now in (("equal", 20.0), ("above", math.nextafter(20.0, math.inf))):
        add("global_priority_" + label, {"beta": 5.0, "alpha": 5.0}, "alpha", 0.0,
            [call(now, error="E1_TOTAL_WALL")], deadline=20.0)
    add("global_nextafter_below", {"alpha": 0.0}, "alpha", 0.0,
        [call(math.nextafter(20.0, -math.inf), 20.0, tail=True)],
        caps={"alpha": 100.0}, deadline=20.0)
    add("second_clock_crosses_global_only", {"alpha": 0.0}, "alpha", 0.0,
        [call(19.9, 20.1, tail=True)], caps={"alpha": 100.0}, deadline=20.0)
    add("second_clock_crosses_phase", {"alpha": 0.0}, "alpha", 0.0,
        [call(.9, 1.0, "PHASE_WALL:alpha")], caps={"alpha": 1.0})
    add("phase_check_precedes_tail_throttle", {"alpha": 0.0}, "alpha", 0.0,
        [call(1.0, 1.0, tail=True), call(1.05, 2.0, "PHASE_WALL:alpha")],
        caps={"alpha": 2.0})
    add("tail_throttle_and_equality", {"alpha": 0.0}, "alpha", 0.0,
        [call(1.0, 1.0, tail=True), call(1.05, 1.06),
         call(math.nextafter(1.1, -math.inf), math.nextafter(1.1, -math.inf)),
         call(1.1, 1.1, tail=True), call(1.15, 1.16),
         call(1.1 + .1, 1.1 + .1, tail=True)], caps={"alpha": 100.0})

    # At this magnitude .25 is swallowed by the first addition.  Reassociating
    # subtraction or precomputing an absolute deadline gives the wrong timeout.
    large_start = float(2**52)
    add("left_association_not_absolute_deadline", {"alpha": .25}, "alpha", large_start,
        [call(large_start, large_start, tail=True), report(large_start, {"alpha": 0.0})],
        caps={"alpha": .125}, deadline=float(2**54))

    add("reentry_and_unchecked_state_changes", {"overhead": .25, "alpha": .25},
        "alpha", 10.0,
        [call(10.125, 10.25, tail=True),
         state({"overhead": .25, "alpha": .5}, "beta", 10.25),
         call(10.375, 10.5, tail=True),
         report(10.75, {"overhead": .25, "alpha": .5, "beta": .5}),
         state({"overhead": .25, "alpha": .5, "beta": .5}, "overhead", 10.75),
         call(10.875, 11.0, tail=True),
         state({"overhead": .5, "alpha": .5, "beta": .5}, "alpha", 11.0),
         call(11.125, 11.25, tail=True),
         state({"overhead": .5, "alpha": 1.0, "beta": .5}, "beta", 12.0),
         call(12.0, 12.0, "PHASE_WALL:alpha"),
         state({"overhead": .5, "alpha": 1.0, "beta": .5}, "alpha", 12.0),
         call(12.125, 12.25, "PHASE_WALL:alpha")],
        caps={"overhead": 12.0, "alpha": 1.0, "beta": 2.0})
    add("state_update_clears_inactive_cache", {"beta": 5.0, "alpha": 0.0}, "alpha", 10.0,
        [call(10.0, 10.0, "PHASE_WALL:beta"),
         state({"beta": 5.0, "alpha": 0.0}, "beta", 10.0),
         call(10.0, 10.0, "PHASE_WALL:beta"),
         state({"beta": 0.0, "alpha": 0.0}, "alpha", 10.0),
         call(10.0, 10.0, tail=True)])
    return cases


def _run_fake_case(guard_type, case: dict) -> dict:
    clock = _ScriptedClock()
    tail_times = []
    guard = guard_type(**case["init"], clock=clock, tail=tail_times.append)
    clock.assert_exhausted()
    if guard.call_count != 0 or tail_times or clock.read_count:
        raise AssertionError("constructor performed a guard check")
    events = []
    for index, action in enumerate(case["actions"]):
        before_calls = guard.call_count
        before_next_check = guard.next_check
        before_reads = clock.read_count
        before_tail = list(tail_times)
        clock.feed(action.get("times", ()))
        op = action["op"]
        if op == "state":
            guard.set_state(action["spent"], action["phase"], action["phase_start"])
            if (guard.call_count != before_calls or guard.next_check != before_next_check
                    or tail_times != before_tail or clock.read_count != before_reads):
                raise AssertionError("set_state performed checks or changed throttle state")
            outcome = "state_updated_without_check"
        elif op == "report":
            snapshot = guard.clocked()
            if list(snapshot.items()) != list(action["expected"].items()):
                raise AssertionError(f"{case['name']} report order/value mismatch")
            if guard.call_count != before_calls or guard.next_check != before_next_check or tail_times != before_tail:
                raise AssertionError("report changed guard or throttle state")
            outcome = [[name, value] for name, value in snapshot.items()]
        else:
            error = None
            try:
                guard()
            except TimeoutError as exc:
                error = str(exc)
            if error != action["error"]:
                raise AssertionError(f"{case['name']} action {index}: {error!r} != {action['error']!r}")
            expected_tail = before_tail + ([action["times"][0]] if action["tail"] else [])
            if tail_times != expected_tail or guard.call_count != before_calls + 1:
                raise AssertionError(f"{case['name']} tail/call count mismatch")
            expected_next = action["times"][0] + .1 if action["tail"] else before_next_check
            if guard.next_check != expected_next:
                raise AssertionError(f"{case['name']} throttle deadline mismatch")
            outcome = error or "ok"
        clock.assert_exhausted()
        events.append(dict(
            op=op, outcome=outcome, call_count=guard.call_count,
            clock_reads=clock.read_count, next_check=guard.next_check,
            tail_times=list(tail_times), phase=guard.phase, phase_start=guard.phase_start,
            spent=[[name, value] for name, value in guard.spent.items()],
        ))
    return dict(name=case["name"], events=events, guard_calls=guard.call_count,
                clock_reads=clock.read_count, tail_calls=len(tail_times))


def validate_equivalence() -> dict:
    """Run only fixed fake-clock cases; raise on any difference or oracle miss.

    This checks budget semantics and shared throttle behavior.  It is not a
    performance measurement, environment validation, or scientific result.
    """
    results = []
    for case in _fixed_cases():
        baseline = _run_fake_case(BaselineBudgetGuard, case)
        cached = _run_fake_case(CachedBudgetGuard, case)
        if baseline != cached:
            raise AssertionError(f"guard inequivalence: {case['name']}")
        results.append(baseline)
    return dict(
        schema="kj1_budget_guard_fake_clock_equivalence_v1",
        equivalent=True,
        case_count=len(results),
        clock="scripted_only",
        environment_steps=0,
        sleep_calls=0,
        performance_measured=False,
        production_guard_modified=False,
        cases=results,
    )
