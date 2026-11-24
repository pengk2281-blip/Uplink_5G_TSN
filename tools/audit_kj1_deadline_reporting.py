"""Check pre-freeze report carriers against existing K-J1 grants, without changing any arm."""
import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import check_kj1_request_deadline_value as value


def original_attempts():
    result = {}
    for stamps, arm, _, attempts, _ in value.prior.records(value.prior.PARENTS / 'episodes.jsonl.gz'):
        if arm == 'vq':
            by_ue = defaultdict(list)
            for row in attempts:
                by_ue[row[1]].append(row)
            result[tuple(stamps)] = by_ue
    assert len(result) == 64
    return result


def reporting_positions(attempts, seq, born_us, due_us, cutoff_us, lag_us):
    # Round=1 is a new MAC payload, even if a same-NDI grant found the HARQ buffer empty.
    # A report for this SDU must precede its first complete transmission in a MAC PDU.
    timely = []
    for row in attempts:
        tx_us = value.prior.tx_us(row[0])
        ready_us = tx_us + value.air.SLOT // value.air.US + lag_us
        if born_us <= tx_us < due_us and ready_us < cutoff_us:
            timely.append((tx_us, row))
    timely.sort()
    slots = Counter()
    first_data_us = None
    for tx_us, row in timely:
        if first_data_us is not None:
            slots['already_transmitted'] += 1
        elif row[5] == 2:
            slots['immutable_retry'] += 1
        elif row[5] == 1 and row[6] == seq:
            slots['first_transmits_all'] += 1
            first_data_us = tx_us
        else:
            # A new-PDU opportunity while this SDU is live and unsent, without sending it.
            # Even an empty grant is included here as an optimistic opportunity.
            slots['separate_carrier'] += 1
    return slots, first_data_us


def main(folder):
    receipt = json.loads((folder / 'result.json').read_text(encoding='utf-8'))
    assert receipt['check_reporting'] and receipt['protocol'] == value.PROTOCOL
    nominations = {value.read_key(r): r for r in value.csv_read(folder / 'nominations.csv')}
    base = original_attempts()
    timelines = value.timelines()
    rows, stats = [], defaultdict(Counter)
    for row in value.csv_read(folder / 'candidate_times.csv'):
        k = value.read_key(row)
        condition, lag, seed, _, _ = k
        ue, born = int(row['ue']), int(row['oracle_birth_us'])
        due = int(row['oracle_due_us'])
        choice = nominations[k]
        cutoff = int(choice['freeze_us'])
        changed = choice['public'] != choice['ideal']
        dates = timelines[seed][ue]
        seq = bisect_left(dates, born)
        assert dates[seq] == born and born < cutoff and due == born + 20000
        slots, first_data_us = reporting_positions(base[k[:-1]][ue], seq, born, due, cutoff, lag)
        inside = int(row['public_birth_lo_us']) <= born <= int(row['public_birth_hi_us'])
        outside_new = row['type'] == 'new' and not inside
        action = row['action']
        keys = [condition + '/all']
        if changed:
            keys.append(condition + '/changed')
            if action in (choice['public'], choice['ideal']):
                keys.append(condition + '/changed_selected')
        for group in keys:
            counts = stats[group]
            counts['candidate_actions'] += 1
            counts['no_earlier_live_slot'] += not bool(slots)
            counts['earlier_full_first_transmission'] += first_data_us is not None
            counts['earlier_immutable_retry'] += slots['immutable_retry'] > 0
            counts['potential_separate_report'] += slots['separate_carrier'] > 0
            counts['fresh_timestamp_outside_public_interval'] += outside_new
        rows.append([*k, action, ue, row['type'], seq, born, due, cutoff, int(changed), int(inside),
                     sum(slots.values()), slots['first_transmits_all'], slots['immutable_retry'],
                     slots['already_transmitted'], slots['separate_carrier'], first_data_us])
    assert len(rows) == 993
    value.csv_write(folder / 'reporting_positions.csv', value.KEY + [
        'action','ue','type','sequence','born_us','due_us','freeze_us','choice_changed',
        'inside_public_interval','past_slots_usable_in_time','full_first_tx','immutable_retry',
        'after_first_tx','potential_separate_report','first_data_tx_us'], rows)
    consequences = defaultdict(Counter)
    for event in value.csv_read(folder / 'events.csv'):
        key = value.read_key(event)
        phase = 'already_generated' if int(event['born_us']) < int(nominations[key]['freeze_us']) else 'later_generation'
        consequences[key[0]][event['effect'] + '/' + phase] += 1
    result = dict(candidate_counts=dict(stats), timing_of_changed_events=dict(consequences),
                  data=value.run.digest(folder / 'reporting_positions.csv'),
                  script=value.run.digest(Path(__file__)), parent=receipt['inputs'],
                  result=value.run.digest(folder / 'result.json'))
    value.run.write(folder / 'reporting.json', result)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=value.OUT)
    args = parser.parse_args()
    if (args.out / 'reporting.json').exists():
        raise FileExistsError('Use the paired-check reproduction folder to repeat the reporting audit.')
    main(args.out)
