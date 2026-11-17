"""FDRS Eq.(3) reference component, NOT a substitute learned UL scheduler.

Source: GLOBECOM 2024, PDF p.3 (printed 1799), Eq.(3), Eq.(10), Algorithm 1.
Literal row-vector multiplication shifts right; the stated tau+m meaning
requires shifting left. Both are explicit; no silent paper repair is made.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class QueueMatrix:
    links: tuple[str, ...]
    horizon: int
    rows: tuple[tuple[int, ...], ...]
    tick_index: int = 0
    unit: str = 'abstract_packet_size_units'

    def __post_init__(self):
        if (type(self.horizon) is not int or self.horizon < 1 or type(self.tick_index) is not int
                or self.tick_index < 0 or type(self.links) is not tuple or not self.links
                or len(set(self.links)) != len(self.links) or any(type(x) is not str for x in self.links)):
            raise ValueError('unique links and positive integer horizon required')
        if (type(self.rows) is not tuple or len(self.rows) != len(self.links)
                or any(type(row) is not tuple or len(row) != self.horizon
                       or any(type(x) is not int or x < 0 for x in row) for row in self.rows)):
            raise ValueError('matrix dimensions/nonnegative abstract length units invalid')

    @classmethod
    def empty(cls, links, deadline_ticks, cycle_ticks):
        if any(type(x) is not int or x <= 0 for x in (deadline_ticks, cycle_ticks)):
            raise ValueError('positive integer ticks required')
        if deadline_ticks % cycle_ticks:
            raise ValueError('paper does not define rounding of nonintegral M=D/Tslot')
        horizon = deadline_ticks // cycle_ticks
        return cls(tuple(links), horizon, tuple((0,) * horizon for _ in links))

    def advance(self, increments, *, convention):
        increments = QueueMatrix(self.links, self.horizon, increments, self.tick_index)
        if convention == 'literal_equation_3':
            shifted = tuple((0,) + row[:-1] for row in self.rows)
        elif convention == 'semantic_tau_plus_m_adapter':
            shifted = tuple(row[1:] + (0,) for row in self.rows)
        else:
            raise ValueError('explicit printed/semantic convention required')
        return QueueMatrix(self.links, self.horizon,
                           tuple(tuple(a + b for a, b in zip(row, inc))
                                 for row, inc in zip(shifted, increments.rows)), self.tick_index + 1)

    def reserve_observed(self, resource_blocks, *, size_units, observed_tick_index):
        """Eq.(3) size increments on EXPLICIT (link,column) occupancy blocks.

        This does not invent the missing decoder-to-injection/route alignment.
        A future offset policy must supply its separately validated Omega path.
        """
        if type(observed_tick_index) is not int or observed_tick_index != self.tick_index:
            raise ValueError('only currently observed decoded flows may enter matrix')
        if type(size_units) is not int or size_units <= 0:
            raise ValueError('invalid observed reservation')
        resource_blocks = tuple(resource_blocks)
        if len(set(resource_blocks)) != len(resource_blocks):
            raise ValueError('one observed flow cannot count twice in the same resource block')
        rows = [list(row) for row in self.rows]
        for link, column in resource_blocks:
            if link not in self.links:
                raise ValueError('unknown link')
            if type(column) is not int or not 0 <= column < self.horizon:
                raise ValueError('reservation exceeds finite matrix horizon')
            rows[self.links.index(link)][column] += size_units
        return QueueMatrix(self.links, self.horizon, tuple(tuple(row) for row in rows), self.tick_index)


class FDRS:
    name = 'FDRS_UNAVAILABLE'
    complexity = 'unavailable: DRQN/QMIX injection-offset policy not supplied'

    def select(self, context):
        raise NotImplementedError('FDRS chooses decoded-flow TSN injection offsets using DRQN/QMIX; '
                                  'no original policy/weights or faithful UL action mapping exists')
