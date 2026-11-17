"""Extract every outgoing message from the nine press workcells in two fixed windows."""
from __future__ import annotations

import csv
import hashlib
import io
import json
from collections import Counter, defaultdict
from decimal import Decimal, ROUND_HALF_EVEN
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[1]
FROZEN = ROOT / 'r20_6g_tsn/artifacts/uwicore_source_readonly_v1_20261106'
OUT = ROOT / 'r20_6g_tsn/artifacts/workcell_gateways_v1_20261115'
ZIP_SHA = '8dc05488302b486c2cde858ddc167c37c6535696f01152264248dcaf7ed9ea89'
MEMBER = 'Smart-Manufacturing-Dataset/data_communications.csv'
NS = 1_000_000_000
STARTS = {'q1': 17_099, 'q3': 51_359}
SPAN = 600
GATEWAYS = {f'UWICORE Press {press} #{line}': (line - 1) * 3 + press - 1
            for line in range(1, 4) for press in range(1, 4)}
TRAFFIC = {'PressStatistics': ('periodic', 'p', 100_000, 500, 60_000),
           'PressState': ('async', 'a', 1_000, 50, -1)}
FIELDS = ['id', 'gateway', 'flow', 'born_ns', 'deadline_ns', 'payload_B', 'src', 'dst']


def ns(value):
    return int((Decimal(value) * NS).to_integral_value(rounding=ROUND_HALF_EVEN))


def sha256(path):
    with path.open('rb') as handle:
        digest = hashlib.sha256()
        for data in iter(lambda: handle.read(1 << 20), b''):
            digest.update(data)
        return digest.hexdigest()


def extract(temp):
    archive = FROZEN / 'Smart-Manufacturing-Dataset.zip'
    if sha256(archive) != ZIP_SHA:
        raise ValueError('source ZIP identity changed')
    full = Counter()
    buckets = defaultdict(Counter)
    sample = {name: [] for name in STARTS}
    received_acks = Counter()
    sample_acks = {name: Counter() for name in STARTS}
    period_waves = defaultdict(list)
    last_before = {name: {} for name in STARTS}
    total_rows = 0
    with ZipFile(archive) as zipped, zipped.open(MEMBER) as member:
        reader = csv.reader(io.TextIOWrapper(member, encoding='utf-8-sig', newline=''))
        header = next(reader)
        for total_rows, row in enumerate(reader, 1):
            tx, rx, kind = row[2:5]
            if tx not in GATEWAYS and not (rx in GATEWAYS and kind == 'ACK'):
                continue
            when = ns(row[1])
            selected = [(label, start * NS) for label, start in STARTS.items()
                        if start * NS <= when < (start + SPAN) * NS]
            if tx not in GATEWAYS:
                received_acks[rx] += 1
                for label, _ in selected:
                    sample_acks[label][rx] += 1
                continue
            flow, mode, payload, latency_ms, period_ms = TRAFFIC[kind]
            if (row[5].lower(), Decimal(row[6]), Decimal(row[7]), Decimal(row[8]), row[10].lower()) != (
                    mode, period_ms, payload, latency_ms, 'true'):
                raise ValueError(f'unexpected contract in record {row[0]}')
            full[tx, rx, kind] += 1
            buckets[when // (SPAN * NS)][flow] += 1
            if flow == 'periodic':
                period_waves[round(when / (60 * NS))].append(when)
            for label, start in STARTS.items():
                if when < start * NS:
                    last_before[label][flow] = when
            for label, origin in selected:
                born = when - origin
                sample[label].append(dict(id=int(row[0]), gateway=GATEWAYS[tx], flow=flow,
                                          born_ns=born, deadline_ns=born + latency_ms * 1_000_000,
                                          payload_B=payload, src=tx, dst=rx))
    last_ns = ns(row[1])
    census = json.loads((FROZEN / 'flows.json').read_text(encoding='utf-8'))
    expected = {(f['tx'], f['rx'], f['message_type']): f['count'] for f in census if f['tx'] in GATEWAYS}
    if dict(full) != expected or total_rows != 12_757_920:
        raise ValueError('source endpoints do not reconcile to frozen complete census')
    by_window = {}
    for label, rows in sample.items():
        assert rows and len({r['id'] for r in rows}) == len(rows)
        assert all(a['born_ns'] <= b['born_ns'] for a, b in zip(rows, rows[1:]))
        path = temp / f'source_{label}.csv'
        with path.open('w', encoding='utf-8', newline='') as dest:
            writer = csv.DictWriter(dest, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        by_window[label] = {
            'original_start_s': STARTS[label], 'duration_s': SPAN, 'sha256': sha256(path),
            'messages': dict(Counter(r['flow'] for r in rows)),
            'payload_bytes': sum(r['payload_B'] for r in rows),
            'before_start_last_tx_age_ns_by_class': {
                flow: STARTS[label] * NS - stamp for flow, stamp in last_before[label].items()},
            'incoming_original_ACKs_by_press': dict(sample_acks[label]),
        }
    full_periods = last_ns // (SPAN * NS)
    flows = [{'src': a, 'dst': b, 'type': kind, 'records': n,
              'application_bytes': n * TRAFFIC[kind][2]} for (a, b, kind), n in sorted(full.items())]
    waves = [v for v in period_waves.values() if len(v) == 9]
    assert len(waves) == len(period_waves)
    stats = {
        'original_archive_sha256': ZIP_SHA, 'member': MEMBER, 'columns': header,
        'total_source_records': total_rows, 'last_source_time_ns': last_ns,
        'gateway_ids': GATEWAYS, 'inputs': by_window, 'full_outbound_flows': flows,
        'full_incoming_original_ACKs_by_press': dict(received_acks),
        'synchronous_statistics_waves': len(waves),
        'max_spread_of_nine_statistics_ns': max(max(v) - min(v) for v in waves),
        'nonoverlapping_complete_600s_source_bins': [
            {'start_s': i * SPAN, **{flow: buckets[i][flow] for flow in ('async', 'periodic')}}
            for i in range(full_periods)],
    }
    (temp / 'source_summary.json').write_text(json.dumps(stats, ensure_ascii=False, indent=2) + '\n',
                                              encoding='utf-8')
    return by_window


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=OUT) as tmp:
        directory = Path(tmp)
        summary = extract(directory)
        for output_file in directory.iterdir():
            output_file.replace(OUT / output_file.name)
    print(json.dumps(summary, ensure_ascii=False))
