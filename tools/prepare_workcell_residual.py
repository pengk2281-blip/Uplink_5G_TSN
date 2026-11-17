"""Build K-J1 background commitments from a common production clock or a measured sender trace."""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import heapq
import io
import json
import struct
import zlib
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from typing import NamedTuple
from urllib.request import Request, urlopen
from zipfile import ZipFile

from tools import prepare_workcell_gateways as source
from tools import replay_workcell_gateways as replay

OUT = source.ROOT / 'r20_6g_tsn/artifacts/workcell_residual_v1_20261115/inputs'
NET = replay.calculate_tbs(132 * 106, *replay.MCS_TABLE_1[28])[0] // 8 - replay.mira.TB_HEAD
END = replay.DRAIN_END
PERIOD = replay.PERIOD
NIST_URL = 'https://data.nist.gov/od/ds/mds2-2242/CoaxChannel_GDB_Data.zip'
NIST_ZIP_SHA = 'e05701949c31f07789ac770f794e2e7409b6564265c9c13f88c6d5321f3e4ffb'
NIST_MEMBER = 'CoaxChannel_GDB_Data/ProcessedData_GDB/Processed_process-CoaxChannel0-60dB_Supervisor_2019-08-22-12-58-40.csv'
NIST_FIRST, NIST_AFTER, NIST_TOTAL = 25_769_046, 49_210_424, 180_929_671
NIST_CRC, NIST_PLAIN_LENGTH = 0x91586AB7, 151_712_824


class Input(NamedTuple):
    when: int
    gw: int
    number: int
    ip: int
    kind: str


@contextmanager
def csv_output(path):
    with path.open('wb') as f, gzip.GzipFile(filename='', fileobj=f, mode='wb', mtime=0) as compressed:
        with io.TextIOWrapper(compressed, encoding='utf-8', newline='') as text:
            yield csv.writer(text, lineterminator='\n')


def save_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def agv_packets():
    archive = source.FROZEN / 'Smart-Manufacturing-Dataset.zip'
    if source.sha256(archive) != source.ZIP_SHA:
        raise ValueError('UWiCoRE archive differs from the frozen version')
    gateways = {f'AGV #{i + 1}': i for i in range(5)}
    segments = {label: [] for label in source.STARTS}
    windows = [(label, start * source.NS) for label, start in source.STARTS.items()]
    with ZipFile(archive) as zipped, zipped.open(source.MEMBER) as f:
        reader = csv.reader(io.TextIOWrapper(f, encoding='utf-8-sig', newline=''))
        next(reader)
        for row in reader:
            if row[2] not in gateways:
                continue
            t = source.ns(row[1])
            if t >= windows[-1][1] + END:
                break  # monotone source, verified in the full-source census
            for label, origin in windows:
                if origin - 2 * source.NS <= t < origin + END:
                    size = int(row[7])
                    assert (row[4], size) in {('ACK', 64), ('TransportCompleted', 1000), ('AGVStatusReport', 250)}
                    segments[label].append(Input(t - origin, gateways[row[2]], int(row[0]), size + 28, row[4]))
    return segments


def nist_packets():
    # HTTP Range covers exactly one ZIP entry. Validate the filename, byte range, decompressed
    # length and the publisher's ZIP-entry CRC. The published whole-archive SHA is metadata.
    request = Request(NIST_URL, headers={'Range': f'bytes={NIST_FIRST}-{NIST_AFTER - 1}',
                                         'User-Agent': 'Industrial-scheduling-research/1'})
    expected_range = f'bytes {NIST_FIRST}-{NIST_AFTER - 1}/{NIST_TOTAL}'
    with urlopen(request, timeout=60) as response:
        if response.status != 206 or response.headers.get('Content-Range') != expected_range:
            raise ValueError(f'unexpected NIST range response: {response.status} {response.headers.get("Content-Range")}')
        blob = response.read()
    header = struct.unpack_from('<4s5H3IHH', blob)
    offset = 30 + header[-2] + header[-1]
    if (header[0] != b'PK\x03\x04' or header[3] != 8 or blob[30:30 + header[-2]].decode() != NIST_MEMBER
            or offset + header[7] != len(blob)):
        raise ValueError('unexpected ZIP member identity or size')
    plain = zlib.decompress(blob[offset:], -15)
    if zlib.crc32(plain) != NIST_CRC or len(plain) != NIST_PLAIN_LENGTH:
        raise ValueError('NIST supervisor member failed integrity check')
    first, last, previous = None, None, None
    inversions = duplicates = input_rows = 0
    unique = {}
    with io.TextIOWrapper(io.BytesIO(plain), encoding='utf-8-sig', newline='') as f:
        for row in csv.DictReader(f):
            input_rows += 1
            t = source.ns(row['frame_epoch_time'])
            first = t if first is None else min(first, t)
            last = t if last is None else max(last, t)
            inversions += previous is not None and t < previous
            previous = t
            if row['copy_type'] != 'tx' or row['ipv4_source'] != row['Node'] or not row['ipv4_packet_len']:
                continue
            no = int(row['frame_number'])
            frame = (t, int(row['ipv4_packet_len']))
            if no in unique:
                if unique[no] != frame:
                    raise ValueError(f'inconsistent repeated sending-side frame {no}')
                duplicates += 1
            else:
                unique[no] = frame
    packets = sorted(Input(t - first, 0, num, ip, 'IPv4') for num, (t, ip) in unique.items())
    assert packets and 0 <= packets[0].when <= packets[-1].when <= last - first < END
    info = {'dataset': 'https://doi.org/10.18434/M32242', 'url': NIST_URL,
            'published_whole_zip_SHA256': NIST_ZIP_SHA, 'range_inclusive': [NIST_FIRST, NIST_AFTER - 1],
            'member_name': NIST_MEMBER, 'uncompressed_member_CRC32': f'{NIST_CRC:08x}',
            'computed_uncompressed_member_SHA256': hashlib.sha256(plain).hexdigest(),
            'original_rows': input_rows, 'chronological_inversions_in_file': inversions,
            'duplicate_identical_tx_frames': duplicates, 'capture_first_epoch_ns': first,
            'capture_last_epoch_ns': last, 'capture_duration_ns': last - first}
    return packets, info


def streaks(masks):
    counts = Counter(masks)
    out = {'by_occupied_mask_0_1_2_3': [counts[k] for k in range(4)],
           'batches_with_free_0_1_2': [counts[3], counts[1] + counts[2], counts[0]]}
    for key, accepts in (('any_occupied', {1, 2, 3}), ('both_occupied', {3}), ('one_occupied', {1, 2})):
        current = longest = runs = 0
        for value in masks:
            if value in accepts:
                runs += current == 0
                current += 1
                longest = max(longest, current)
            else:
                current = 0
        out[key] = {'runs': runs, 'longest_batches': longest}
    return out


def commit(packets, gateways, warm_ns, journal=None):
    """Allocate the previously admitted service first. Only public reports enter the allocation."""
    assert NET == 9721 and warm_ns % PERIOD == 0
    packets = [r for r in packets if -warm_ns <= r.when < END]
    masks = bytearray(END // PERIOD)
    states = [replay.Demand(NET) for _ in range(gateways)]
    queue = [0] * gateways
    feedback = []
    head = 0
    costs = Counter()
    initial = 0
    if journal:
        journal.writerow(['batch','position','external_gateway','evidence','report_public_ns','report_sample_ns',
                          'known_uncovered_ip_B','ip_B_sent','post_send_BSR_index'])

    def release(t):
        nonlocal head
        while head < len(packets) and packets[head].when + warm_ns <= t:
            record = packets[head]
            queue[record.gw] += record.ip
            head += 1

    for batch in range(-warm_ns // PERIOD, END // PERIOD):
        cut = batch * PERIOD + warm_ns
        while feedback and feedback[0][0] < cut:
            pub, sample, gw, kind, serial, value = heapq.heappop(feedback)
            states[gw].observe(pub, sample, kind, serial, value)
        if batch == 0:
            initial = sum(queue) + sum(item.ip for item in packets[head:] if item.when < 0)
        booked = []
        for pos, offset in enumerate(replay.POSITION_OFFSETS):
            eligible = replay.eligible(states, 2 * batch + pos, 'round_robin')
            if not eligible:
                continue
            gw = eligible[0]
            st = states[gw]
            bound, kind = st.estimate()
            pub, sample = (st.sr_public, st.sr_sample) if kind == 'sr' else (st.bsr_public, st.bsr_sample)
            assert sample <= pub < cut
            st.commit(cut + offset)
            booked.append((pos, gw, st.issued, kind, pub, sample, bound))
            if batch >= 0:
                masks[batch] |= 1 << pos
        for pos, offset in enumerate(replay.POSITION_OFFSETS):
            start = cut + offset
            release(start)
            if not booked or booked[0][0] != pos:
                continue
            _, gw, serial, kind, pub, sample, bound = booked.pop(0)
            size = min(NET, queue[gw])
            queue[gw] -= size
            idx = replay.bsr_index(queue[gw], 5) if size else -1
            if size:
                heapq.heappush(feedback, (start + replay.SLOT + replay.FEEDBACK, start, gw, 'bsr', serial, idx))
            if batch >= 0:
                costs['grants'] += 1
                costs['empty'] += not size
                costs['ip_B_sent'] += size
                if journal:
                    journal.writerow((batch,pos,gw,kind,pub-warm_ns,sample-warm_ns,bound,size,idx))
        for gw, size in enumerate(queue):
            if size:
                heapq.heappush(feedback, (cut + PERIOD, cut + replay.POSITION_OFFSETS[1],
                                          gw, 'sr', states[gw].issued, 1))
                if batch >= 0:
                    costs['positive_SR'] += 1
    offered = sum(p.ip for p in packets if p.when >= 0)
    release(END + warm_ns)
    assert initial + offered == costs['ip_B_sent'] + sum(queue)
    assert costs['grants'] == sum(x.bit_count() for x in masks)
    costs.update(whole_slots_available=len(masks)*2, initial_unsent_ip_B=initial, offered_ip_B=offered,
                 final_unsent_ip_B=sum(queue), CCE=costs['grants']*4,
                 PUSCH_PRB_symbols=costs['grants']*106*12, PUCCH_SR_PRB_symbols=len(masks)*gateways*2,
                 BSR_B=2*(costs['grants']-costs['empty']))
    return masks, dict(costs)


def emit(name, packets, gateways, warm_ns, origin):
    if not all(a.when <= b.when for a, b in zip(packets, packets[1:])):
        raise ValueError(f'nonmonotone source for {name}')
    with csv_output(OUT / f'{name}_offered.csv.gz') as f:
        f.writerow(Input._fields)
        f.writerows(packets)
    with csv_output(OUT / f'{name}_grants.csv.gz') as f:
        masks, costs = commit(packets, gateways, warm_ns, f)
    if warm_ns:
        shorter, _ = commit(packets, gateways, warm_ns // 2)
        assert shorter == masks
    (OUT / f'{name}.bin').write_bytes(masks)
    source_len = replay.SOURCE_END // PERIOD
    foreground_span = [x for x in packets if 0 <= x.when < replay.SOURCE_END]
    summary = dict(origin, foreground_span_records=len(foreground_span),
                   foreground_span_IP_B=sum(r.ip for r in foreground_span),
                   record_types=dict(Counter(x.kind for x in foreground_span)),
                   record_counts_by_gateway=dict(Counter(x.gw for x in foreground_span)), costs_including_drain=costs,
                   source_600s=streaks(masks[:source_len]), drain_5s=streaks(masks[source_len:]),
                   inputs_SHA256=source.sha256(OUT / f'{name}_offered.csv.gz'),
                   grants_SHA256=source.sha256(OUT / f'{name}_grants.csv.gz'),
                   masks_SHA256=hashlib.sha256(masks).hexdigest())
    save_json(OUT / f'{name}.json', summary)
    print(name, summary['source_600s'], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', choices=('agv','nist','all'), default='all')
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.source in ('agv','all'):
        for label, messages in agv_packets().items():
            emit(f'agv_{label}', messages, 5, 2*source.NS,
                 {'original_start_s': source.STARTS[label], 'zip_SHA256': source.ZIP_SHA,
                  'warm_start_s': 2, 'one_second_warmup_mask_is_identical': True})
    if args.source in ('nist','all'):
        packets, info = nist_packets()
        emit('nist', packets, 1, 0, info)


if __name__ == '__main__':
    main()
