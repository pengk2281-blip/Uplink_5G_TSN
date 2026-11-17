"""Small protocol fixtures, independent of the two development sources."""
from types import SimpleNamespace
import unittest

from r20_6g_tsn.research import kj1_variable_event_runtime_v1 as V
from r20_6g_tsn.research.standard_nr_kj1_sr_successor_v1 import SrScopeExit


def check_actual_segments_and_publication(size, parts, report_hi, phase):
    end = V.HORIZON
    rows = [('diagnostic', 4, 'E2', 0, 50 * V.R.MS, bytes(range(size))),
            ('periodic', 1, 'A1', 1049 * V.R.MS, 1050 * V.R.MS, bytes(range(20)))]
    r, port = V.make_runtime(rows, phase, technical_subset=True)
    for i, expected in enumerate(parts):
        epoch = 2 + i
        tick = epoch * V.R.MS
        r.advance(tick)
        initial = port.drain()
        if not i:
            assert any(row['kind'] == 'SR' and row['ue'] == 4 for _, row in initial)
        g = V.R.Grant(f'part-{i}', 4, epoch, 1, 4, 24, 12, 1, i % 2,
                      epoch, 'first', 1)
        port.submit(g)
        ready = g.interval[1] + V.R.DECODE
        r.advance(ready)
        assert all(row.get('grant_id') != g.grant_id for _, row in port.drain())
        r.advance(ready + 1)
        row, = (row for _, row in port.drain() if row.get('grant_id') == g.grant_id)
        assert row['crc'] == 'OK' and row['event_application_bytes'] == expected
        header, = row['rlc']
        assert header['lcid'] == 4 and header['data_octets'] == expected + (3 if i == 0 else 0)
        if i == 0:
            bsr, = row['bsr']
            assert bsr['upper_bytes'] == report_hi
            assert bsr['lower_bytes'] <= size - expected <= bsr['upper_bytes']
            assert header['si'] == 1
        elif i < len(parts) - 1:
            assert header['si'] == 3
        if i < len(parts) - 1:
            assert row['complete_protocols'] == () and not r._cqf._by_token
        else:
            assert header['si'] == 2 and row['complete_protocols'] == ((4, 0),)
            assert r._cqf._sizes[(4, 4, 0)] == size + 38
    # A previously promised slot stays reserved after completion and can be silent.
    epoch += 1
    r.advance(epoch * V.R.MS)
    port.submit(V.R.Grant('unused', 4, epoch, 1, 4, 24, 12, 1, len(parts) % 2,
                          epoch, 'first', 1))
    r.advance(end)
    c = r.costs
    assert c['DG_actual_PRB_symbols'] == 24 * len(parts)
    assert c['DG_reserved_PRB_symbols'] == 24 * (len(parts) + 1)
    assert c['actual_positive_SR'] >= 1 and c['CCE'] == 2 * c['DCI']
    assert c['CG_reserved_PRB_symbols'] == (1055 + 528) * 24
    assert c['CG_tail_reserved_PRB_symbols'] == 8 * 24
    assert c['CG_tail_actual_PRB_symbols'] == 0 and c['CG_actual_PRB_symbols'] == 24
    assert r.trace[-1][2] == 'skip'
    settlement = r.terminal_summary(require_complete=True)
    assert settlement['classes']['E2']['timely'] == settlement['classes']['A1']['timely'] == 1
    eligible = phase + ((ready + V.R.FORWARD - phase) // V.S.CYCLE + 1) * V.S.CYCLE
    assert r._cqf.deliveries['diagnostic'] == eligible + V.S.CYCLE
    assert r._cqf._sizes[(1, 3, 0)] == 84 and len(r._cqf.service_log) == 2


def check_finite_buffer_accounts_for_real_frame_lengths():
    _, endpoint = V.M.binding(0, scope='technical_subset')
    gateway = V.VariableGateway(endpoint)
    for ue in range(17):
        token = f'event-{ue}'
        gateway.bind_decoded(token, (ue, 4, 0), 200)
        gateway.add(SimpleNamespace(message_id=token), 1)
    assert len(gateway.pending) == 16 and set(gateway.dropped) == {'event-16'}
    gateway.advance_to(2 * V.S.CYCLE)
    assert [e[0][0] for e in gateway.service_log] == list(range(6))
    assert gateway.deliveries['event-0'] == 2 * V.S.CYCLE


class VariableRuntimeTest(unittest.TestCase):
    def test_short(self):
        check_actual_segments_and_publication(100, [24, 27, 27, 22], 102, 0)

    def test_long(self):
        check_actual_segments_and_publication(200, [24, 27, 27, 27, 27, 27, 27, 14],
                                             198, V.R.MS // 16)

    def test_fifo(self):
        check_finite_buffer_accounts_for_real_frame_lengths()

    def test_sr_limit_keeps_incomplete_outcomes_separate(self):
        r, _ = V.make_runtime([('waiting', 4, 'E2', 0, 50 * V.R.MS, bytes(123))],
                              0, technical_subset=True)
        with self.assertRaises(SrScopeExit) as failure:
            r.advance(20 * V.R.MS)
        self.assertEqual(failure.exception.snapshot['ue'], 4)
        result = r.terminal_summary()
        self.assertFalse(result['complete'])
        self.assertIsNone(result['classes'])
