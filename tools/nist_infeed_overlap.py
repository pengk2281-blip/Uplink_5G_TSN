"""Place the archived wide NIST occupation once on the preregistered source-clock prefix."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from tools import audit_infeed_overlap as check
from tools import audit_nist_peer_width as previous
from tools import replay_infeed_overlap as replay
from tools.audit_vehicle_workcell_peer import json_rows


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify_grants(grants, calendar, costs):
    """Independently account both frequency intervals and global control slots."""
    by_slot = defaultdict(list)
    dci = Counter()
    for b, widths in calendar.items():
        for pos, w in enumerate(widths):
            if w:
                assert 0 < w <= 106
                by_slot[b, pos].append((0, w))
                dci[b] += 1
    bytes_used = prb_symbols = empty = 0
    caps = previous.minimum_widths(28)
    for g in grants:
        b, pos, w = g["batch"], g["pos"], g["width"]
        start = g["first_prb"]
        assert g["cut_ns"] == b * replay.PERIOD and pos in (0, 1)
        assert (g["external_0"], g["external_1"]) == calendar.get(b, (0, 0))
        assert g["candidates_mask"] & (1 << g["gateway"])
        assert g["report_sample_ns"] < g["report_public_ns"] < g["cut_ns"]
        assert g["report_public_ns"] - g["report_sample_ns"] in (500_000, 1_000_000)
        assert 0 <= start < start+w <= 106 and 0 <= g["used_IP_B"] <= caps[w]
        assert all(start+w <= lo or hi <= start for lo,hi in by_slot[b,pos])
        by_slot[b,pos].append((start, start+w))
        dci[b] += 1
        bytes_used += g["used_IP_B"]
        prb_symbols += 12*w
        empty += g["used_IP_B"] == 0
    assert max(dci.values()) <= 2 and 4 * len(grants) == costs["CCE_charged"]
    assert (len(grants), bytes_used, prb_symbols, empty) == tuple(
        costs[k] for k in ("grants", "used_IP_B", "PUSCH_PRB_symbols_granted", "empty_grants"))


def summarize(root, box, pairs, calendar, start, end, flows):
    grants = sorted(replay.rows(box/"grants.csv"), key=lambda g: (g["batch"], g["order"]))
    cuts = [g["cut_ns"] for g in grants]
    costs = load(box/"summary.json")["foreground_costs"]
    verify_grants(grants, calendar, costs)
    receipts = {r["id"]:r for r in replay.rows(box/"receipts.csv")}
    gw = {i:r["gateway"] for i,r in receipts.items()}
    by_flow = defaultdict(Counter)
    for r in receipts.values():
        if start <= r["born_ns"] and r["deadline_ns"] <= end:
            flow = flows[r["flow"]]
            label = " / ".join([flow["src"], flow["dst"], flow["kind"]])
            by_flow[label]["messages"] += 1
            by_flow[label]["timely"] += r["end_ns"] <= r["deadline_ns"]
            by_flow[label]["open_timely"] += r["open_end_ns"] <= r["deadline_ns"]
    targets = []
    for p in pairs:
        press = [receipts[i] for i in p["press_ids"]]
        feed = [receipts[i] for i in p["ids"]]
        at_birth = [check.press_state(press, r["born_ns"]) for r in feed]
        pub = [check.public_state(r, press, grants, cuts, gw) for r in feed]
        targets.append(dict(ids=p["ids"], wave=p["wave_ns"], press_at_each_birth=at_birth,
                            public_at_each_request=pub, feed_receipts=feed, press_receipts=press,
                            first_birth_to_both_end_ns=max(r["end_ns"] for r in feed)-min(p["born_ns"]),
                            feed_timely=sum(r["end_ns"]<=r["deadline_ns"] for r in feed),
                            press_timely=sum(r["end_ns"]<=r["deadline_ns"] for r in press)))
    return dict(targets=targets, covered_by_route=by_flow, foreground_costs=costs), receipts, grants


def run(root):
    meta, _, _ = replay.certified_inputs(root)
    pairs = load(root/"inputs/overlap_pairs.json")
    wave = min(p["wave_ns"] for p in pairs if p["wave_ns"]>0)
    start = wave - 60_000_000_000
    bg_path = previous.ROOT/"background/wide"
    bg = load(bg_path/"summary.json")
    end = start + bg["capture_end_ns"]
    assert start % replay.PERIOD == 0 and not bg["capture_is_looped"]
    pairs = [p for p in pairs if start <= min(p["born_ns"]) and p["wave_ns"] >= start
             and max(max(p["deadline_ns"]), p["wave_ns"]+500_000_000) <= end]
    assert [p["wave_ns"] for p in pairs] == [240_000_000_000, 660_000_000_000]
    background = replay.prior.previous.background.load_calendar(previous.ROOT, "wide")
    calendar = {b+start//replay.PERIOD:tuple(w) for b,w in background.items()}
    costs_bg = bg["costs"]
    assert sum(sum(bool(w) for w in ws) for ws in calendar.values()) == costs_bg["grants"]
    assert sum(sum(ws)*12 for ws in calendar.values()) == costs_bg["PUSCH_PRB_symbols_granted"]
    source_end = 780_000_000_000
    horizon = source_end + 5_000_000_000
    assert end < source_end and max(calendar)*replay.PERIOD < source_end
    out = dict(first_nonstartup_wave_ns=wave, capture_start_ns=start, capture_end_ns=end,
               input_sha256=meta["binary_sha256"], NIST_offered_sha256=bg["source_SHA256"],
               admitted_background_costs=costs_bg, policies={})
    outputs = {}
    wide_receipts = {r["id"]:r for r in replay.rows(root/"full/receipts.csv")}
    for name, cal in (("clear",{}), ("capture",calendar)):
        box = root/("nist_"+name)
        replay.run_case(root/"inputs/source.bin", meta["flows"], source_end, horizon, 0, 0, set(),
                        [], cal, box, all_receipts=True, all_grants=True)
        result, receipts, grants = summarize(root, box, pairs, cal, start, end, meta["flows"])
        outputs[name] = receipts
        if name == "clear":
            shared_ids = set(receipts) & wide_receipts.keys()
            assert all(receipts[i] == wide_receipts[i] for i in shared_ids)
            assert all(i in shared_ids for p in pairs for i in p["ids"]+p["press_ids"])
            out["clear_prefix_receipts_matched_to_full"] = len(shared_ids)
            prefix = [g for g in grants if g["cut_ns"] < start]
        else:
            assert prefix == [g for g in grants if g["cut_ns"] < start]
            out["identical_grants_before_background"] = len(prefix)
        out["policies"][name] = result
    clear, capture = outputs["clear"], outputs["capture"]
    assert clear.keys() == capture.keys()
    changes = defaultdict(Counter)
    for i, r in clear.items():
        if r["born_ns"] < start or r["deadline_ns"] > end:
            continue
        q = capture[i]
        group = changes[meta["flows"][r["flow"]]["kind"]]
        group["generated"] += 1
        group["clear_timely"] += r["end_ns"] <= r["deadline_ns"]
        group["capture_timely"] += q["end_ns"] <= q["deadline_ns"]
        group["saved"] += r["end_ns"] > r["deadline_ns"] >= q["end_ns"]
        group["displaced"] += q["end_ns"] > q["deadline_ns"] >= r["end_ns"]
        group["earlier"] += q["end_ns"] < r["end_ns"]
        group["later"] += q["end_ns"] > r["end_ns"]
    out["covered_capture_vs_clear"] = changes
    (root/"nist_comparison.json").write_text(json.dumps(out,indent=2)+"\n",encoding="utf-8")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=replay.ROOT)
    run(parser.parse_args().root)
