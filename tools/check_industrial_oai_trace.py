"""Check same-BS scheduling and uplink PHY timestamps in Zenodo 15377254."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import struct
import urllib.request
import zipfile
import zlib

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'r20_6g_tsn/artifacts/kj1_industrial_cross_batch_v1_20261113/trace.json'
ARCHIVE = 'https://zenodo.org/api/records/15377254/files/shared_data.zip/content'
SIZE = 1134708090
SFN_SLOTS = 1024 * 20


def byte_range(first, last):
    span = f'{first}-{last}'
    request = urllib.request.Request(ARCHIVE + '?slice=' + span, headers={'Range': 'bytes=' + span})
    with urllib.request.urlopen(request, timeout=45) as response:
        if response.status != 206 or response.headers.get('Content-Range') != f'bytes {span}/{SIZE}':
            raise ValueError('Zenodo range or version mismatch')
        return response.read()


def archive_index():
    tail = byte_range(SIZE - 65536, SIZE - 1)
    _, _, _, _, count, length, pos, _ = struct.unpack_from('<4s4H2LH', tail, tail.rindex(b'PK\x05\x06'))
    raw = byte_range(pos, pos + length - 1)
    index = {}
    offset = 0
    while offset < length:
        fields = struct.unpack_from('<4s6H3L5H2L', raw, offset)
        if fields[0] != b'PK\x01\x02':
            raise ValueError('invalid central directory')
        lens = fields[10:13]
        name = raw[offset + 46:offset + 46 + lens[0]].decode('utf-8')
        index[name] = fields[-1], fields[4], fields[7], fields[8], fields[9]
        offset += 46 + sum(lens)
    if len(index) != count:
        raise ValueError('incomplete directory')
    return index


def fetch_entry(entry):
    offset, method, crc, compressed, unpacked = entry
    # These LatSeq local headers are <1 KiB. Fetch only this named member.
    block = byte_range(offset, offset + compressed + 1023)
    header = struct.unpack_from('<4s5H3L2H', block)
    start = 30 + sum(header[-2:])
    if header[0] != b'PK\x03\x04' or method != 8 or start > 1024:
        raise ValueError('unexpected ZIP member')
    data = zlib.decompress(block[start:start + compressed], -15)
    if len(data) != unpacked or zlib.crc32(data) != crc:
        raise ValueError('source ZIP CRC or size mismatch')
    return data


def parse(raw):
    rows = []
    for line in raw.splitlines():
        parts = line.split(None, 3)
        if len(parts) != 4 or parts[2] not in (b'pusch.sched', b'phy.ok', b'phy.nok'):
            continue
        s, us = parts[0].split(b'.')
        if len(us) != 6:
            raise ValueError('unexpected LatSeq timestamp resolution')
        fields = {k.decode(): int(v) for k, v in (pair.split(b'=') for pair in parts[3].split(b','))}
        slot = fields['sfn'] * 20 + fields['slot']
        identity = (fields['rnti'], slot, fields['hpid'], fields.get('rnd', fields.get('round')), fields['tbs'])
        rows.append((int(s) * 1000000 + int(us), parts[2].decode(), identity))
    return sorted(rows)


def trace_summary(raw):
    pending, grants, by_phase = {}, [], defaultdict(list)
    counter = Counter()
    for tick, kind, key in parse(raw):
        if kind == 'pusch.sched':
            grant = dict(at=tick, key=key)
            pending[key] = grant
            grants.append(grant)
            by_phase[key[:2]].append(grant)
        elif key in pending and tick - pending[key]['at'] < 5120000:
            grant = pending.pop(key)
            grant.update(result=tick, outcome=kind)
        else:
            counter['unmatched_phy'] += 1
    example = {}
    for grant in grants:
        if 'result' not in grant:
            counter['unmatched_grant'] += 1
            continue
        counter['matched_grant'] += 1
        ue, slot, _, _, _ = grant['key']
        if grant['key'][4] == 261:
            counter['matched_tbs_261B'] += 1
        # Modulo-SFN identities repeat every 10.24 s. The half-wrap check
        # disambiguates runs without assuming a ~5 ms wall-clock difference.
        later = [g for g in by_phase.get((ue, (slot + 10) % SFN_SLOTS), ())
                 if 0 < g['at'] - grant['at'] < 5120000]
        if not later:
            counter['no_next_same_phase'] += 1
            continue
        if len(later) != 1:
            raise ValueError('ambiguous same-UE target slot')
        next_grant = later[0]
        gap = grant['result'] - next_grant['at']
        order = 'still_unknown' if gap > 0 else ('same_microsecond' if gap == 0 else 'phy_already_marked')
        counter[order] += 1
        counter[order + '_' + grant['outcome']] += 1
        if grant['key'][4] == 261:
            counter[order + '_tbs_261B'] += 1
        if order == 'still_unknown' and grant['outcome'] not in example:
            example[grant['outcome']] = dict(prior_key=grant['key'], later_key=next_grant['key'],
                                              first_grant_us=grant['at'], next_grant_us=next_grant['at'],
                                              prior_phy_result_us=grant['result'], gap_us=gap)
    return dict(sha256=hashlib.sha256(raw).hexdigest(), counts=dict(sorted(counter.items())),
                examples=example, grant_total=len(grants))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--zip', type=Path, help='use a local shared_data.zip instead of HTTP ranges')
    parser.add_argument('--output', type=Path, default=OUT)
    args = parser.parse_args()
    index = None if args.zip else archive_index()
    result = {}
    for repeat in range(3):
        name = f'shared_data/OAI/continu_REF/1_0_bitrate/1024/{repeat}/bs.lseq'
        if args.zip:
            with zipfile.ZipFile(args.zip) as archive:
                raw = archive.read(name)
        else:
            raw = fetch_entry(index[name])
        result[name] = trace_summary(raw)
        print(name, result[name]['counts'], flush=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
