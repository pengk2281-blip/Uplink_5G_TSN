"""Check the archived wide/fit schedule as a conditional periodic-service witness."""
from __future__ import annotations

import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
import json
from pathlib import Path

from tools import audit_nist_peer_width as audit
from tools import replay_workcell_gateways as radio


ROOT = audit.BASE / "vehicle_workcell_infeed_v1"
PERIODIC = {"AGVStatusReport", "PressStatistics"}


def timely_stats(messages):
    return dict(messages=len(messages), timely=sum(m["timely"] for m in messages),
                min_deadline_slack_ns=min(m["deadline_ns"] - m["end_ns"] for m in messages))


def wave_witness(records, waves, fg, bg, capacity):
    starts = [b * radio.PERIOD + offset for b in range(radio.DRAIN_END // radio.PERIOD)
              for offset in radio.POSITION_OFFSETS]
    vehicle_windows = []
    for m in records.values():
        if m["kind"] == "AGVStatusReport":
            first = bisect_left(starts, m["born_ns"])
            last = bisect_left(starts, m["deadline_ns"] - radio.SLOT - radio.FEEDBACK) - 1
            assert first <= last
            vehicle_windows.append((first, last, m))
    out = []
    for wave in waves:
        reports = [records[i] for i in wave["report_ids"]]
        assert len(reports) == len({m["gateway"] for m in reports}) == 9
        assert all(m["kind"] == "PressStatistics" and m["born_ns"] == wave["generation_ns"]
                   and m["deadline_ns"] == wave["deadline_ns"] for m in reports)
        first_batch, last_batch = wave["first_batch"], wave["last_batch"]
        candidates = defaultdict(list)
        for first, last, m in vehicle_windows:
            if first // 2 >= first_batch and last // 2 <= last_batch:
                candidates[m["gateway"]].append((first, last, m))
        vehicles = {}
        for gateway, windows in sorted(candidates.items()):
            windows.sort(key=lambda x: x[0])
            # Each vehicle needs different grants within its own disjoint windows.
            assert all(a[1] < b[0] for a, b in zip(windows, windows[1:]))
            msgs = [m for first, last, m in windows]
            vehicles[gateway] = dict(**timely_stats(msgs), ids=[m["id"] for m in msgs])
            assert str(gateway) in wave["indispensable_vehicle_DCI_by_gateway"]
            assert len(msgs) == wave["indispensable_vehicle_DCI_by_gateway"][str(gateway)]
        min_vehicle = sum(v["messages"] for v in vehicles.values())
        assert len(vehicles) == 5 and min_vehicle == wave["min_vehicle_DCI"] == 25
        presses = {}
        press_dci = 0
        for m in reports:
            dci = (m["ip_B"] + capacity - 1) // capacity
            assert dci == wave["min_DCI_per_press"]
            press_dci += dci
            presses[m["gateway"]] = dict(id=m["id"], end_ns=m["end_ns"],
                                         deadline_slack_ns=m["deadline_ns"] - m["end_ns"])
        assert press_dci == wave["min_DCI_for_nine_presses"] == 99
        slots = [(batch, pos) for batch in range(first_batch, last_batch + 1) for pos in (0, 1)]
        bg_grants = sum(len(bg.get(slot, ())) for slot in slots)
        fg_grants = sum(len(fg.get(slot, ())) for slot in slots)
        upper = 2 * (last_batch - first_batch + 1) - bg_grants
        assert upper == wave["foreground_DCI_upper"] and bg_grants == wave["background_DCI"]
        assert min_vehicle + press_dci <= fg_grants <= upper
        assert all(m["timely"] for m in reports) and all(v["timely"] == v["messages"] for v in vehicles.values())
        out.append(dict(generation_ns=wave["generation_ns"], deadline_ns=wave["deadline_ns"],
                        first_batch=first_batch, last_batch=last_batch,
                        foreground_periodic_DCI_necessary=min_vehicle + press_dci,
                        vehicle_DCI_necessary=min_vehicle, press_DCI_necessary=press_dci,
                        background_DCI_actual=bg_grants, foreground_DCI_upper=upper,
                        archived_fit_foreground_DCI_including_events=fg_grants,
                        archived_fit_unspent_DCI=upper - fg_grants,
                        press_receipts=presses, vehicle_receipts_by_gateway=vehicles))
    return out


def check(previous):
    bounds = json.loads((previous / "control_bound.json").read_text(encoding="utf-8"))["wide"]
    cap = audit.minimum_widths(audit.PROFILES["wide"])
    bg, bg_cost = audit.intervals_and_cost(audit.json_rows(previous / "background/wide/grants.jsonl.gz"), cap)
    batches = radio.DRAIN_END // radio.PERIOD
    result = dict(
        archived_arm="vehicle_workcell_nist_width_v1/wide/{q1,q3}/fit",
        condition=("Three event-only infeed UEs receive independent reserved SR occasions. Their data grants "
                   "may be deferred. Keep the old background and foreground instructions, source, ideal radio "
                   "decoding and TSN gate unchanged. Physical control/data feasibility applies to the original "
                   "periodic obligations only. Waiting infeed events have no timely-delivery guarantee."),
        wave_counting=("Count only vehicle updates whose entire possible PUSCH-start window falls in the "
                       "wave's batches. Check every vehicle update over the entire segment separately. The DCI "
                       "lower bound uses ideal full-width grants and does not certify any event capacity."),
        PUCCH_per_segment=dict(batches_including_drain=batches, PRB_symbols_per_UE_per_batch=2,
                               original_foreground_UE=14, infeed_UE=3, background_UE=1,
                               original_total_reserved_PRB_symbols=15 * batches * 2,
                               incremental_reserved_PRB_symbols=3 * batches * 2,
                               new_total_reserved_PRB_symbols=18 * batches * 2,
                               additional_PUSCH_and_DCI_for_deferred_infeed=0),
        segments={})
    for segment in ("q1", "q3"):
        arm = previous / "wide" / segment / "fit"
        receipts = audit.verify_receipts(arm, audit.source_records(segment))
        fg, costs = audit.intervals_and_cost(audit.json_rows(arm / "grants.jsonl.gz"), cap)
        audit.shared_budget(fg, bg)
        audit.receipt_grants(receipts, fg)
        reported = json.loads((arm / "summary.json").read_text(encoding="utf-8"))["costs"]
        assert all(reported[k] == v for k, v in costs.items())
        assert reported["PUCCH_SR_PRB_symbols_reserved"] == 14 * batches * 2
        by_gateway = defaultdict(list)
        carry = []
        for m in receipts.values():
            if m["kind"] in PERIODIC:
                if m["born_ns"] >= 0:
                    by_gateway[m["gateway"]].append(m)
                else:
                    carry.append(m)
        assert len(by_gateway) == 14
        per_flow = {gw: dict(kind=messages[0]["kind"], **timely_stats(messages))
                    for gw, messages in sorted(by_gateway.items())}
        assert all(v["messages"] == v["timely"] == (10 if gw < 9 else 6000) for gw, v in per_flow.items())
        assert all(m["timely"] for m in carry)
        per_batch = Counter()
        for slots in (fg, bg):
            for (batch, pos), grants in slots.items():
                per_batch[batch] += len(grants)
        assert max(per_batch.values()) == 2
        result["segments"][segment] = dict(
            all_source_periodic_per_gateway=per_flow,
            pre_boundary_carry_ids=[m["id"] for m in carry],
            pre_boundary_carry_timely=sum(m["timely"] for m in carry),
            foreground_DCI=costs["grants"], background_DCI=bg_cost["grants"],
            total_CCE=costs["CCE_charged"] + bg_cost["CCE_charged"], max_CCE_per_batch=8,
            all_grant_PRB_intervals_disjoint=True,
            waves=wave_witness(receipts, bounds[segment]["waves"], fg, bg, cap[-1]))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous", type=Path, default=audit.ROOT)
    parser.add_argument("--out", type=Path, default=ROOT)
    args = parser.parse_args()
    evidence = check(args.previous)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "periodic_feasibility.json").write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
    for seg, row in evidence["segments"].items():
        print(seg, [w["foreground_DCI_upper"] for w in row["waves"]],
              min(v["min_deadline_slack_ns"] for v in row["all_source_periodic_per_gateway"].values()))


if __name__ == "__main__":
    main()
