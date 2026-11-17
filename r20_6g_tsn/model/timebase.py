"""Convert once at the boundary; event clocks never accumulate milliseconds."""
from fractions import Fraction
import math


def integer_tick(value, *, nonnegative=True):
    if type(value) is not int or (nonnegative and value < 0):
        raise ValueError('time must be an integer tick' + (' >= 0' if nonnegative else ''))
    return value


def ms_to_ticks(value, ticks_per_ms=30720):
    """Require exact ticks, allowing only a correctly rounded binary64 encoding.

    A float must be the round-trip representation of the integer/rate rational
    within half an ULP. This cannot absorb even one physical tick. Fractions,
    decimals and strings must represent an exact tick; no arbitrary rounding.
    """
    integer_tick(ticks_per_ms)
    if ticks_per_ms == 0 or isinstance(value, bool):
        raise ValueError('invalid time or resolution')
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError('finite time required')
        exact = Fraction.from_float(value)
        nearest = round(exact * ticks_per_ms)
        target = Fraction(nearest, ticks_per_ms)
        if float(target) != value or abs(exact - target) > Fraction.from_float(math.ulp(value)) / 2:
            raise ValueError('time is not an integer tick encoding')
        return integer_tick(nearest)
    exact = Fraction(value) * ticks_per_ms
    if exact.denominator != 1:
        raise ValueError('time is not exactly representable in ticks')
    return integer_tick(exact.numerator)


def ticks_to_ms(value, ticks_per_ms=30720):
    integer_tick(value, nonnegative=False)
    integer_tick(ticks_per_ms)
    if ticks_per_ms == 0:
        raise ValueError('positive resolution required')
    return Fraction(value, ticks_per_ms)


def symbol_boundaries(lengths):
    boundaries = [0]
    for length in lengths:
        integer_tick(length)
        if length == 0:
            raise ValueError('positive symbol duration required')
        boundaries.append(boundaries[-1] + length)
    return tuple(boundaries)
