"""Score the two saved same-prefix decisions with the registered allocation surrogate."""
import gzip
import json
from collections import Counter

from r20_6g_tsn.research.jf_deferred_spill_model_v1 import SpillModel
from r20_6g_tsn.research.jf_deferred_spill_planner_v1 import MAX_GAP, SpillPlanner
from r20_6g_tsn.research.jf_industrial_mixed_access_v1 import DATA_SLOTS, RBS
from r20_6g_tsn.research.jf_industrial_mixed_flow_v1 import periodic_calendar
from tools.account_jf_deferred_spill import DEST, HORIZON, OLD_CURVE
from tools.replay_jf_industrial_mixed import file_hash


def value(planner, frame, served, gap, grants, scale):
    by_slot = Counter(tile // RBS for tile, _ in grants)
    total = 0
    for slot in range(DATA_SLOTS):
        group = frame * DATA_SLOTS + slot
        take = by_slot[slot]
        if take not in planner._actions[group][served]:
            raise ValueError('saved allocation not eligible')
        if take:
            served += take
            gap = min(MAX_GAP, gap + 1)
        else:
            total += planner._reward(group, gap, scale)
            gap = 0
    return total + planner._values[(frame + 1) * DATA_SLOTS][served][gap]


def main():
    frames = DEST / 'frames.jsonl.gz'
    curve = json.loads(OLD_CURVE.read_bytes())
    pairs = json.loads((DEST / 'registration.json').read_bytes())['pairs']
    family_by_seed = {p['seed']:p['family'] for p in pairs}
    output = {}
    for family in sorted(set(family_by_seed.values())):
        planner = SpillPlanner(periodic_calendar(), HORIZON, SpillModel(family, HORIZON, curve))
        table = Counter()
        scales, changed_scales, clock_gaps, own_margins = [], [], [], []
        with gzip.open(frames, 'rt', encoding='utf8') as stream:
            for row in map(json.loads, stream):
                if family_by_seed[row['seed']] != family:
                    continue
                action = row['arms']['wait_history']
                online, clock = action['grants'], action['same_prefix_clock_grants']
                frame, served, gap, scale = (row['frame'], action['served_before'],
                                             action['gap_before'], action['scale'])
                scales.append(scale)
                if online == clock:
                    continue
                changed_scales.append(scale)
                def score(grants, factor):
                    return value(planner, frame, served, gap, grants, factor)
                clock_gap = score(clock, 1.0) - score(online, 1.0)
                own_margin = score(online, scale) - score(clock, scale)
                if clock_gap < 0 or own_margin < 0:
                    raise ValueError('nonoptimal recorded decision')
                clock_gaps.append(clock_gap)
                own_margins.append(own_margin)
                table['changed'] += 1
                table['clock_exact_ties'] += clock_gap == 0
                table['clock_gap_at_most_0.001_including_ties'] += clock_gap <= 1000
                table['online_exact_ties'] += own_margin == 0
        output[family] = dict(table, total_frames=len(scales), scale_range=[min(scales), max(scales)],
                              changed_scale_range=[min(changed_scales), max(changed_scales)] if changed_scales else [],
                              clock_gap_range_micropackets=[min(clock_gaps), max(clock_gaps)] if clock_gaps else [],
                              own_margin_range_micropackets=[min(own_margins), max(own_margins)] if own_margins else [])
    record = dict(status='post_hoc_model_score_only', frames_sha256=file_hash(frames),
                  old_curve_sha256=file_hash(OLD_CURVE), results=output)
    (DEST / 'action_margins.json').write_text(json.dumps(record, indent=2), encoding='utf8')


if __name__ == '__main__':
    main()
