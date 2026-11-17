"""Optimistic complete-message reachability, not a policy value comparison."""
import json
import time
from pathlib import Path
from r20_6g_tsn.research import jf_r20_rl_successor_e1a0_transition_endpoint_preflight_v1 as T


def run():
    started = time.perf_counter()
    parent_path = T.ROOT / 'r20_6g_tsn/configs/jf_r20_rl_successor_e1a0_temporal_allocation_v1.json'
    parent = T.load(parent_path)
    windows = [w for t in range(6) for w in T.period_windows(parent, t)]
    _, adapter = T.adapter_for('frequency_disjoint_coexistence')
    processing = adapter['time_adapter']['retained_m0_processing_ticks']
    offset = processing['decode'] + processing['radio_to_gateway_forward']
    def earliest(delay):
        return min(end + offset for start, end, _ in windows
                   if any(cb_end + delay <= start for _, cb_end, _ in windows[:8]))
    rows = []
    for low, high in T.S.response_equivalence_classes(parent):
        if time.perf_counter() - started > 120:
            raise TimeoutError('probe cap; no scientific decision')
        entry = earliest(low)
        assert entry == earliest(high), 'response partition is insufficient'
        # Independent direct formula against the inherited boundary function.
        boundaries = [phase + ((entry - phase) // 3840 + 1) * 3840 for phase in range(3840)]
        assert all(b == T.BASE.strict_next_boundary(entry, phase, 3840) for phase, b in enumerate(boundaries))
        for hop in range(1, 7):
            deliveries = [b + hop * 3840 for b in boundaries]
            for deadline in (1, 2, 5):
                rows.append({'response': [low, high], 'hops': hop, 'deadline_ms': deadline,
                             'reachable_phases': sum(t <= deadline * 30720 for t in deliveries),
                             'earliest_delivery_tick': min(deliveries), 'latest_delivery_tick': max(deliveries)})
    return {'decision': 'NECESSARY_REACHABILITY_ONLY__NO_RL_VALUE_CONCLUSION',
            'cells': len(rows), 'all_phase_unreachable': sum(r['reachable_phases'] == 0 for r in rows),
            'all_phase_reachable': sum(r['reachable_phases'] == 3840 for r in rows),
            'phase_dependent': sum(0 < r['reachable_phases'] < 3840 for r in rows),
            'rows': rows, 'seconds': time.perf_counter() - started,
            'parent_sha256': T.sha256(parent_path), 'source_sha256': T.sha256(Path(__file__)),
            'training_updates': 0, 'formal_a0_executed': False}


if __name__ == '__main__':
    output = T.ROOT / 'r20_6g_tsn/artifacts/jf_r20_p_reachability_v1/results.json'
    if output.exists():
        raise FileExistsError('preserve evidence')
    result = run()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({k: v for k, v in result.items() if k != 'rows'}))
