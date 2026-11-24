"""Build common public grant MCS tapes from the registered industrial figure (no traffic reads)."""
import argparse
import csv
import hashlib
import io
import json
import subprocess
from bisect import bisect_right
from pathlib import Path

import numpy as np
from PIL import Image

from r20_6g_tsn.research.jf_r20_channel_aware_profile_separability_v1 import parse_eesm_curves


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'r20_6g_tsn/artifacts/vehicle_workcell_service_history_v1/radio'
MATRICES = ROOT / 'tmp/vehicle_workcell_service_history_v1'
CURVES = ROOT / 'tmp/cttc_lena_nr_v5_1/model/nr-eesm-t1.cc'
PDF_SHA = 'b32f4baa84b5a87515645e74155f4012dfc7a5c6ed6d6ae0179b5d6d3c72e4fc'
EESM_SHA = '979f3a52c1ec1031cbb570b1ff56fdcd8d5cee38f9a505baa19aae66b2d30c91'
BATCHES = 13_706_000  # 68,530 s, covers the last arrival at 68,524.4742732 s + 5 s drain


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as file:
        for block in iter(lambda: file.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def digitize(pdf):
    if sha(pdf) != PDF_SHA:
        raise ValueError('5G-SMART D4.2 PDF differs from the registered source')
    render = subprocess.run(['pdftoppm', '-png', '-r', '144', '-f', '26', '-l', '26', '-singlefile', str(pdf)], check=True, stdout=subprocess.PIPE)
    rgb = np.asarray(Image.open(io.BytesIO(render.stdout)).convert('RGB'), dtype=int)
    # Coordinates are calibrated on the 144-dpi page with plot origin (385,648).
    # The series is blue, unlike the shaded background, orange series, and labels.
    red, green, blue = np.moveaxis(rgb, 2, 0)
    mask = (blue - red > 40) & (green - red > 20) & (blue > green)
    mask[310:353, 705:815] = False  # legend and its blue line
    mask[:303] = False
    mask[649:] = False
    times = (np.arange(300) + 0.5) / 10
    gains = []
    for time in times:
        x = round(385 + time * 440 / 30)
        heights = np.flatnonzero(mask[:, x])
        for radius in range(1, 5):
            if len(heights):
                break
            heights = np.where(mask[:, max(386, x - radius):min(825, x + radius + 1)])[0]
        if not len(heights):
            raise ValueError(f'no curve pixels near {time}s')
        gains.append(5 + (648 - np.median(heights)) * (10 / 346))
    with (OUT / 'bosch31_vertical.csv').open('w', encoding='utf8', newline='') as file:
        writer = csv.writer(file, lineterminator='\n')
        writer.writerow(['time_s', 'gain_db'])
        writer.writerows((f'{time:.2f}', f'{gain:.7f}') for time, gain in zip(times, gains))


def build_calibration(curve_source=CURVES):
    data = np.loadtxt(OUT / 'bosch31_vertical.csv', skiprows=1, delimiter=',')
    reference = float(np.median(data[data[:, 0] < 5, 1]))
    states = np.rint(data[:, 1] - reference).astype(int)
    levels, indices = np.unique(states, return_inverse=True)
    counts = np.zeros((len(levels), len(levels)), dtype=int)
    np.add.at(counts, (indices[:-1], indices[1:]), 1)
    if sha(curve_source) != EESM_SHA:
        raise ValueError('5G-LENA source differs from registered upstream commit')
    table = parse_eesm_curves(curve_source.read_text(encoding='utf8'))
    thresholds = []
    for mcs in range(29):
        size, minus_graph = max((cbs, -graph) for graph, mc in table.items() for cbs in mc[mcs] if cbs > 0)
        sinr, bler = table[-minus_graph][mcs][size]
        point = next(float(s) for s, p in zip(sinr, bler) if p <= 0.10)
        thresholds.append({'mcs': mcs, 'bg': -minus_graph, 'codeblock_bits': size, 'threshold_db': point})
    mcs_by_level = [max((t['mcs'] for t in thresholds if t['threshold_db'] <= thresholds[28]['threshold_db'] + level), default=0) for level in levels]
    return dict(source_pdf_sha256=PDF_SHA, curve_sha256=sha(OUT / 'bosch31_vertical.csv'),
                eesm_file_sha256=EESM_SHA, reference_db=reference,
                thresholds=thresholds, levels_db=levels.tolist(), observed_counts=np.bincount(indices).tolist(),
                transition_counts=counts.tolist(), mcs_by_level=mcs_by_level)


def coarse_path(seed, ue, calibration, intervals):
    rng = np.random.Generator(np.random.PCG64([seed, ue]))
    counts = np.array(calibration['transition_counts'])
    occupancy = np.array(calibration['observed_counts'])
    state = int(rng.choice(len(counts), p=occupancy / occupancy.sum()))
    # Draw run lengths and following states directly from empirical transition rows.
    # This is equivalent in distribution to repeated Bernoulli stay/exit trials.
    cumulative, exit_p = [], []
    for i, row in enumerate(counts):
        exits = row.copy()
        exits[i] = 0
        exit_p.append(float(exits.sum() / max(1, row.sum())))
        cumulative.append(np.cumsum(exits / max(1, exits.sum())).tolist())
    path = np.empty(intervals, dtype=np.uint8)
    cursor = 0
    while cursor < intervals:
        n = int(rng.geometric(exit_p[state])) if exit_p[state] else intervals - cursor
        path[cursor:cursor + n] = state
        cursor += n
        if cursor < intervals:
            state = bisect_right(cumulative[state], rng.random())
    return path


def write_matrix(seed, cal):
    filename = MATRICES / f'{seed}.bin'
    matrix = np.memmap(filename, dtype='u1', mode='w+', shape=(BATCHES, 17))
    matrix[:] = 28
    mcs = np.asarray(cal['mcs_by_level'], dtype='u1')
    totals = []
    for ue in range(9):
        path = coarse_path(seed, ue, cal, (BATCHES + 19) // 20)
        # At cut k, the newest *published* probe is from batch k-2 (equality excluded).
        public = np.repeat(mcs[path], 20)[:BATCHES-2]
        matrix[2:, ue] = public
        totals.append(np.bincount(public, minlength=29).tolist())
        totals[-1][28] += 2
    matrix.flush()
    del matrix
    return {'seed': seed, 'file': str(filename.relative_to(ROOT)), 'rows': BATCHES,
            'gateway_columns': 17, 'bytes': filename.stat().st_size, 'sha256': sha(filename),
            'public_mcs_counts_press0_through_8': totals}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--digitize', type=Path, help='original D4.2 PDF, needed only to redo figure extraction')
    parser.add_argument('--eesm', type=Path, help='original 5G-LENA table, needed only to redo calibration')
    parser.add_argument('--verify', action='store_true', help='check calibration (if requested), clock and paired file digests without replacing matrices')
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True, parents=True)
    MATRICES.mkdir(exist_ok=True, parents=True)
    if args.digitize:
        digitize(args.digitize)
    cal = json.loads((OUT / 'calibration.json').read_text(encoding='utf8'))
    if args.eesm and build_calibration(args.eesm) != cal:
        raise ValueError('independently recomputed calibration differs from frozen data')
    if args.verify:
        for row in json.loads((OUT / 'manifest.json').read_text(encoding='utf8')):
            path = MATRICES / f"{row['seed']}.bin"
            if path.stat().st_size != BATCHES * 17 or sha(path) != row['sha256']:
                raise ValueError(f'invalid radio matrix {path}')
            tape = np.memmap(path, dtype='u1', mode='r', shape=(BATCHES, 17))
            if not np.all(tape[:2] == 28) or not np.all(tape[:, 9:] == 28):
                raise ValueError('incorrect cold start or reference gateway service')
            for gateway in (0, 4, 8):
                hidden = coarse_path(row['seed'], gateway, cal, (BATCHES + 19) // 20)
                for k in (2, 3, 19, 21, 22, 23, 419, 9999, BATCHES-1):
                    expected = cal['mcs_by_level'][hidden[(k - 2) // 20]]
                    if tape[k, gateway] != expected:
                        raise ValueError('incorrect measurement availability')
            print('verified', row['seed'], row['sha256'])
        return
    manifests = []
    for seed in (1811, 1812):
        manifests.append(write_matrix(seed, cal))
        (OUT / 'manifest.json').write_text(json.dumps(manifests, indent=2) + '\n', encoding='utf8')
        print(seed, manifests[-1]['sha256'], flush=True)


if __name__ == '__main__':
    main()
