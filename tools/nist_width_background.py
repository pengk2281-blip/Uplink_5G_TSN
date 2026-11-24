"""Map the frozen NIST supervisor's offered IPv4 bytes onto paid NR grants.

The network tap supplied packet times and sizes. The SR clock, buffer reports,
segmentation, MCS and the precedence of this external bearer are model inputs.
The foreground receives only widths already committed at the current cut.
"""

from __future__ import annotations

import argparse
from bisect import bisect_left, bisect_right
from collections import Counter
import csv
import gzip
import hashlib
import heapq
import io
import json
from pathlib import Path

from tools import prepare_workcell_residual as frozen
from tools import replay_peer_width as width
from tools import replay_workcell_gateways as radio
from tools.replay_workcell_service_debt import GrantDemand


ROOT = width.ROOT.parent / "vehicle_workcell_nist_width_v1"
INITIAL_IP_B = radio.mira.MTU_PAYLOAD + radio.mira.UDP_IPV4
OFFERED_SHA256 = "fdd5c14cfb7606f1c7741ab5ca617dbd33ebd48cdf90abee1068486e286b3146"


def load_offered():
    metadata = json.loads((frozen.OUT / "nist.json").read_text(encoding="utf-8"))
    path = frozen.OUT / "nist_offered.csv.gz"
    if frozen.source.sha256(path) != OFFERED_SHA256 or metadata["inputs_SHA256"] != OFFERED_SHA256:
        raise ValueError("Unexpected NIST offered-packet source")
    epochs, cumulative, identifiers = [], [0], set()
    with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            t, n, size = int(row["when"]), int(row["number"]), int(row["ip"])
            assert row["gw"] == "0" and row["kind"] == "IPv4"
            assert n not in identifiers and 0 < size and 0 <= t <= metadata["capture_duration_ns"]
            assert not epochs or epochs[-1] <= t
            epochs.append(t)
            cumulative.append(cumulative[-1] + size)
            identifiers.add(n)
    assert len(epochs) == metadata["foreground_span_records"]
    assert cumulative[-1] == metadata["foreground_span_IP_B"]
    return epochs, cumulative, metadata


def load_calendar(root, profile):
    """Return {batch: (reserved U0 PRBs, reserved U1 PRBs)} for nonempty batches."""
    folder = Path(root) / "background" / profile
    meta = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    path = folder / "grants.jsonl.gz"
    if frozen.source.sha256(path) != meta["grants_gzip_SHA256"]:
        raise ValueError("NIST grant ledger did not match its receipt")
    result = {}
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for r in map(json.loads, stream):
            batch, pos, w = r["batch"], r["pos"], r["width"]
            pair = result.setdefault(batch, [0, 0])
            assert pos in (0, 1) and pair[pos] == 0 and r["first_prb"] == 0 and 1 <= w <= width.PRBS
            pair[pos] = w
    return {batch: tuple(pair) for batch, pair in result.items()}


def emit(root, profile, epochs, cumulative, metadata):
    mcs, expected_peak = width.peer.PROFILES[profile]
    capacities = width.minimum_widths(mcs)
    assert capacities[-1] == expected_peak and INITIAL_IP_B == 1500
    state = GrantDemand(expected_peak)
    horizon = radio.DRAIN_END // radio.PERIOD
    source_batches = radio.SOURCE_END // radio.PERIOD
    masks = bytearray(horizon)
    counts, widths, cases, width_pairs = Counter(), Counter(), Counter(), Counter()
    sent = 0
    feedback = []
    canonical_digest = hashlib.sha256()
    folder = Path(root) / "background" / profile
    folder.mkdir(parents=True, exist_ok=True)
    ledger = folder / "grants.jsonl.gz"
    # mtime=0 makes both the compressed and the canonical record hashes reproducible.
    with ledger.open("xb") as raw, gzip.GzipFile(filename="", mode="wb", mtime=0, fileobj=raw,
                                                compresslevel=1) as zipped:
        with io.TextIOWrapper(zipped, encoding="utf-8", newline="") as stream:
            for batch in range(horizon):
                cut = batch * radio.PERIOD
                while feedback and feedback[0][0] < cut:
                    pub, sample, signal, serial, value = heapq.heappop(feedback)
                    state.observe(pub, sample, signal, serial, value)
                bookings = {}
                for pos, offset in enumerate(radio.POSITION_OFFSETS):
                    estimate, signal = state.estimate()
                    if not estimate:
                        break
                    probe = signal == "sr"
                    target = INITIAL_IP_B if probe else estimate
                    pub = state.sr_public if probe else state.bsr_public
                    sample = state.sr_sample if probe else state.bsr_sample
                    assert 0 <= sample <= pub < cut
                    w = min(width.PRBS, bisect_left(capacities, target, lo=1))
                    start = cut + offset
                    bookings[pos] = dict(batch=batch, pos=pos, first_prb=0, width=w, cut_ns=cut,
                                         start_ns=start, serial=state.issued + 1, kind=signal,
                                         report_public_ns=pub, report_sample_ns=sample,
                                         bsr_serial=state.bsr_serial, bsr_bin=state.index,
                                         estimate_IP_B=estimate, target_IP_B=target, capacity_IP_B=capacities[w])
                    state.commit_capacity(start, capacities[w])
                if batch < source_batches:
                    width_pairs[tuple(bookings[pos]["width"] if pos in bookings else 0 for pos in (0, 1))] += 1
                for pos, offset in enumerate(radio.POSITION_OFFSETS):
                    start = cut + offset
                    remaining = cumulative[bisect_right(epochs, start)] - sent
                    assert remaining >= 0
                    if pos not in bookings:
                        continue
                    r = bookings[pos]
                    used = min(r["capacity_IP_B"], remaining)
                    sent += used
                    remaining -= used
                    idx = radio.bsr_index(remaining, 5) if used else None
                    ready = start + radio.SLOT + radio.FEEDBACK
                    if used:
                        heapq.heappush(feedback, (ready, start, "bsr", r["serial"], idx))
                        counts["nonempty_grants"] += 1
                    r.update(used_IP_B=used, post_BSR_bin=idx, bsr_public_ns=ready if used else None)
                    line = json.dumps(r, separators=(",", ":")) + "\n"
                    stream.write(line)
                    canonical_digest.update(line.encode("utf-8"))
                    masks[batch] |= 1 << pos
                    widths[r["width"]] += 1
                    cases[r["kind"]] += 1
                    counts["grants"] += 1
                    counts["PUSCH_PRB_symbols_granted"] += r["width"] * width.DATA_SYMBOLS
                    counts["net_IP_B_granted"] += r["capacity_IP_B"]
                if remaining:
                    heapq.heappush(feedback, (cut + radio.PERIOD, cut + radio.POSITION_OFFSETS[-1],
                                              "sr", state.issued, 1))
                    counts["positive_SR"] += 1
    assert sent == cumulative[-1]
    counts.update(used_IP_B=sent, empty_grants=counts["grants"] - counts["nonempty_grants"],
                  CCE_charged=counts["grants"] * width.CCE_PER_DCI,
                  BSR_B_in_TB=2 * counts["nonempty_grants"], PUCCH_SR_PRB_symbols_reserved=2 * horizon,
                  initial_unsent_IP_B=0, final_unsent_IP_B=cumulative[-1] - sent)
    summary = dict(profile=profile, source_SHA256=OFFERED_SHA256, input_rows=len(epochs),
                   capture_end_ns=metadata["capture_duration_ns"], last_offered_ns=epochs[-1],
                   capture_is_looped=False, capture_origin_ns=metadata["capture_first_epoch_ns"],
                   source_first_offer_ns=epochs[0], costs=counts, mcs=mcs, initial_probe_IP_B=INITIAL_IP_B,
                   grants_by_public_signal=cases, width_histogram_PRBs=widths,
                   source_batches_by_width_pair={f"{i},{j}": n for (i, j), n in sorted(width_pairs.items())},
                   source_600s=frozen.streaks(masks[:source_batches]), drain_5s=frozen.streaks(masks[source_batches:]),
                   grants_canonical_SHA256=canonical_digest.hexdigest(), grants_gzip_SHA256=frozen.source.sha256(ledger))
    with (folder / "summary.json").open("x", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2)
        stream.write("\n")
    print(profile, dict(counts), summary["source_600s"]["batches_with_free_0_1_2"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT)
    args = parser.parse_args()
    inputs = load_offered()
    for profile in width.peer.PROFILES:
        emit(args.out, profile, *inputs)
