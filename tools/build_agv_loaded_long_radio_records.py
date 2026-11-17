"""Build the pre-registered two-car, fixed-phase radio/TSN evidence files."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import gzip
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from tools import agv_loaded_long_radio as radio


DEST = (Path(__file__).resolve().parents[1] / 'r20_6g_tsn' / 'artifacts'
        / 'agv_loaded_long_history_v1_20261115' / 'radio')
POLICIES = ('phase', 'receipt', 'inflight')
REGISTERED = [(60, seed) for seed in range(7100, 7116)] + [(600, 7100), (600, 7101)]


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_condition(tape, seconds, seed, gain):
    """Each completed npz signals that its matching decision archive is ready."""
    ngen = seconds * 200
    stem = f'{seconds}s_{seed}_g{gain}'
    arr_file = DEST / (stem + '.npz')
    pair_file = DEST / (stem + '.jsonl.gz')
    metadata = DEST / (stem + '.json')
    if metadata.exists() and arr_file.exists() and pair_file.exists():
        meta = json.loads(metadata.read_text(encoding='utf8'))
        assert file_hash(arr_file) == meta['npz_sha256']
        assert file_hash(pair_file) == meta['jsonl_gz_sha256']
        return meta

    arr_tmp = arr_file.with_suffix('.npz.tmp')
    pair_tmp = pair_file.with_suffix('.gz.tmp')
    meta_tmp = metadata.with_suffix('.json.tmp')
    start = time.perf_counter()
    arrays, summary = {}, {}
    receipt = None
    for policy in POLICIES:
        data = radio.run(tape, gain, ngen, policy, audit=policy == 'receipt')
        if policy == 'receipt':
            receipt = data
        arrays[policy + '_fast_ns'] = data.fast_ns
        arrays[policy + '_ordinary'] = data.ordinary
        arrays[policy + '_grants'] = data.grants
        arrays[policy + '_retries'] = data.retries
        arrays[policy + '_forks'] = len(data.forks)
        arrays[policy + '_decisions'] = np.asarray([
            (f['slot'], f['gen'], radio.CARS.index(f['choice']), *f['confirmed'], *f['possible'])
            for f in data.forks], dtype=np.int64).reshape((-1, 7))
        summary[policy] = dict(forks=len(data.forks), grants=data.grants, retries=data.retries,
                               ordinary_timely=int(np.sum(data.ordinary)))
    assert receipt is not None

    # Run end-to-end checks at observable positions on 60 s and 600 s traces.
    validation = set()
    if seed == 7100 and seconds == 60 and receipt.forks:
        validation = {receipt.forks[0]['slot'], receipt.forks[-1]['slot']}
    if seed == 7101 and seconds == 600 and receipt.forks:
        validation = {receipt.forks[len(receipt.forks) // 2]['slot']}
    rejoined, exhausted, rows = 0, 0, 0
    with pair_tmp.open('wb') as raw:
        with gzip.GzipFile(filename='', mode='wb', fileobj=raw, compresslevel=5, mtime=0) as out:
            for public, alternative in zip(receipt.forks, radio.alternatives(receipt), strict=True):
                assert all(public[k] == alternative[k] for k in ('gen', 'slot', 'choice'))
                if public['slot'] in validation:
                    full = radio.run(tape, gain, ngen, 'receipt',
                                     force=(public['slot'], alternative['alternate']))
                    radio.check_full_alternative(receipt, full, alternative)
                rows += 1
                if alternative['rejoin_slot'] == tape.slots:
                    exhausted += 1
                else:
                    rejoined += 1
                record = {**public, **alternative}
                out.write(json.dumps(record, separators=(',', ':')).encode('ascii') + b'\n')
    assert rows == len(receipt.forks)
    with arr_tmp.open('wb') as out:
        np.savez_compressed(out, **arrays)
    meta = dict(seconds=seconds, seed=seed, gain_db=gain, generations=ngen, slots=tape.slots,
                policy_summary=summary, receipt_forks=rows, rejoined=rejoined, at_end=exhausted,
                verified_whole_replay_slots=sorted(validation), npz_sha256=file_hash(arr_tmp),
                jsonl_gz_sha256=file_hash(pair_tmp), runtime_sec=round(time.perf_counter()-start, 3))
    meta_tmp.write_text(json.dumps(meta, indent=2) + '\n', encoding='utf8')
    pair_tmp.replace(pair_file)
    arr_tmp.replace(arr_file)
    meta_tmp.replace(metadata)
    print(f'{stem}: {rows} forks, {meta["runtime_sec"]:.2f} s model replay', flush=True)
    return meta


def build(item):
    seconds, seed = item
    DEST.mkdir(parents=True, exist_ok=True)
    tape = radio.make_world(seed, radio.slots_for(seconds * 200))
    return [write_condition(tape, seconds, seed, gain) for gain in radio.GAINS]


def verify_archives():
    cases = json.loads((DEST / 'MANIFEST.json').read_text(encoding='utf8'))['cases']
    assert {(x['seconds'], x['seed'], x['gain_db']) for x in cases} == {
        (s, seed, g) for s, seed in REGISTERED for g in radio.GAINS}
    total_forks = 0
    for case in cases:
        name = f"{case['seconds']}s_{case['seed']}_g{case['gain_db']}"
        arr_path = DEST / (name + '.npz')
        pair_path = DEST / (name + '.jsonl.gz')
        assert file_hash(arr_path) == case['npz_sha256']
        assert file_hash(pair_path) == case['jsonl_gz_sha256']
        with np.load(arr_path) as archive:
            decisions = archive['receipt_decisions']
            ordinary = archive['receipt_ordinary']
            assert case['receipt_forks'] == len(decisions) == case['rejoined'] + case['at_end']
            assert np.all(np.diff(decisions[:, 0]) > 0)
        with gzip.open(pair_path, 'rt', encoding='ascii') as records:
            for decision, line in zip(decisions, records, strict=True):
                row = json.loads(line)
                car = radio.CARS.index(row['choice'])
                assert decision.tolist() == [row['slot'], row['gen'], car, *row['confirmed'], *row['possible']]
                cutoff, gen = row['cutoff_ns'], row['gen']
                assert cutoff == row['slot'] * radio.SLOT and 8 <= gen < case['generations'] - 1
                known = row['confirmed'].copy()
                for sent, name_car, number, attempt in row['pending_crc']:
                    assert sent < row['slot'] and radio.radio.publish(sent) >= cutoff and 1 <= attempt <= 5
                    idx = radio.CARS.index(name_car)
                    if number < gen:
                        known[idx] = max(known[idx], number)
                for name_car, number, projected in row['decoded_in_gate']:
                    assert projected >= cutoff
                    idx = radio.CARS.index(name_car)
                    if number < gen:
                        known[idx] = max(known[idx], number)
                assert known == row['possible']
                assert all(not ordinary[c,b,f-1] for c,b,f in row['ordinary_saved'])
                assert all(ordinary[c,b,f-1] for c,b,f in row['ordinary_lost'])
        total_forks += len(decisions)

    # End effects are excluded on both sides of the common 60 s prefix. The
    # eight-generation margin exceeds all per-block deadlines and the tail.
    margin = 12_000 - 8
    for seed in (7100, 7101):
        for gain in radio.GAINS:
            with np.load(DEST / f'60s_{seed}_g{gain}.npz') as short, \
                    np.load(DEST / f'600s_{seed}_g{gain}.npz') as long:
                for policy in POLICIES:
                    for suffix, width in (('_fast_ns', margin), ('_ordinary', margin // 4)):
                        a, b = short[policy+suffix], long[policy+suffix]
                        assert np.array_equal(a[:, :width], b[:, :width])
                    a, b = short[policy+'_decisions'], long[policy+'_decisions']
                    last = margin * (radio.PERIOD // radio.SLOT)
                    assert np.array_equal(a[a[:, 0] < last], b[b[:, 0] < last])
    print(f'Verified hashes and public records for {len(cases)} conditions, {total_forks} forks; '
          f'all four nested tape prefixes agree over {margin} generations and all three policies.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--seconds', type=int, choices=(60, 600))
    parser.add_argument('--seed', type=int)
    parser.add_argument('--verify', action='store_true', help='Read and verify the complete archive')
    args = parser.parse_args()
    if args.verify:
        verify_archives()
        return
    if args.workers < 1:
        parser.error('At least one worker is required')
    chosen = [pair for pair in REGISTERED if (args.seconds is None or args.seconds == pair[0])
              and (args.seed is None or args.seed == pair[1])]
    if not chosen:
        parser.error('No registered realization matches the request')
    start = time.perf_counter()
    rows = []
    if len(chosen) == 1 or args.workers == 1:
        for item in chosen:
            rows.extend(build(item))
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            jobs = [pool.submit(build, item) for item in chosen]
            for future in as_completed(jobs):
                rows.extend(future.result())
    if len(chosen) == len(REGISTERED):
        rows.sort(key=lambda item: (item['seconds'], item['seed'], item['gain_db']))
        manifest = dict(
            cases=rows, decisions_columns=['slot', 'gen', 'choice_A0_B1', 'confirmed_A',
                                          'confirmed_B', 'possible_A', 'possible_B'],
            fast_ns='[car,5-ms generation] TSN exit nanoseconds; -1 missing',
            ordinary='[car,20-ms generation,flow minus one] bool; delivered by ordinary deadline',
            pending_crc='[issued slot,car name,generation,attempt one-based]; outcome hidden',
            decoded_in_gate='[car name,generation,predicted TSN exit] for a decoded waiting frame',
            fast_changes='[car 0/1,generation,receipt exit ns or -1,alternate exit ns or -1]',
            ordinary_saved_lost='[car 0/1,20-ms generation,flow 1..10] against receipt',
            rejoin_slot='first slot with identical complete live state or slots for horizon',
            elapsed_sec=round(time.perf_counter()-start, 3))
        tmp = DEST / 'MANIFEST.json.tmp'
        tmp.write_text(json.dumps(manifest, indent=2)+'\n', encoding='utf8')
        tmp.replace(DEST / 'MANIFEST.json')
    print(f'Completed {len(rows)} conditions in {time.perf_counter()-start:.2f}s', flush=True)


if __name__ == '__main__':
    main()
