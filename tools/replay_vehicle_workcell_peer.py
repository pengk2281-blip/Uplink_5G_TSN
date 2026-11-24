"""Paired rule-only scheduling of vehicle and workcell uplinks with one shared budget.

All allocation decisions use the periodic contract, previous commitments and received
aggregate SR/BSR only. Source classes and application identities appear in the executor
and post-run receipts only. The public old mask is a conservative radio-byte lower bound;
the new mask identifies a nonperiodic SR since a known empty queue, not a message type.
"""
from __future__ import annotations

import argparse
from bisect import bisect_left
from collections import Counter
import csv
from contextlib import ExitStack
import gzip
import json
from pathlib import Path

from tools import prepare_vehicle_workcell_peer as sources
from tools import replay_workcell_gateways as core
from tools.replay_workcell_service_debt import GrantDemand, net_capacity


GATEWAYS = 14
PROFILES = {"wide": (28, 9721), "matched": (20, 5747)}
POLICIES = ("old", "new", "wait")
DEFAULT_ROOT = Path(__file__).resolve().parents[1] / "r20_6g_tsn/artifacts/vehicle_workcell_peer_v1"
PRESS_BYTES = core.mira.Message(core.mira.MONITOR, 0, 0, 100_000).radio_bytes
VEHICLE_BYTES = core.mira.Message(core.mira.MONITOR, 0, 0, 250).radio_bytes
MENU = ("batch", "pos", "cut_ns", "candidates_mask", "old_mask", "new_mask", "sr_mask",
        "selected", "old_choice", "new_choice", "wait_choice")


class PeerController:
    def __init__(self, phase, profile, policy, menu, decisions):
        self.phase = phase
        self.profile = profile
        self.policy = policy
        mcs, expected = PROFILES[profile]
        self.constant_capacity = net_capacity(106, mcs)
        assert self.constant_capacity == expected
        self.menu = menu
        self.decisions = decisions
        self.starts = [[] for _ in range(GATEWAYS)]
        self.empty_sample = [None] * GATEWAYS
        self.menus = 0
        self.conflicts = 0

    def make_demands(self, gateways, capacity):
        assert gateways == GATEWAYS
        return [GrantDemand(self.constant_capacity) for _ in range(gateways)]

    def capacity(self, gateway, batch):
        return self.constant_capacity

    def issue(self, gw, serial, start, capacity, due):
        starts = self.starts[gw]
        assert capacity == self.constant_capacity and serial == len(starts) + 1
        starts.append(start)

    def observe_bsr(self, gw, public, sample, serial, index):
        if index == 0:
            previous = self.empty_sample[gw]
            self.empty_sample[gw] = sample if previous is None else max(previous, sample)

    def contract(self, gw, cut):
        if gw < sources.VEHICLE_OFFSET:
            first, period, ttl, size = core.SECOND, 60 * core.SECOND, 500 * core.MS, PRESS_BYTES
        else:
            first, period, ttl, size = self.phase, sources.VEHICLE_PERIOD, 100 * core.MS, VEHICLE_BYTES
        last = min(cut, core.SOURCE_END - 1)
        if last < first:
            return None, None, 0
        release = first + ((last - first) // period) * period
        starts = self.starts[gw]
        commitments = len(starts) - bisect_left(starts, release)
        lower = max(0, size - commitments * self.constant_capacity)
        return release, release + ttl, lower

    def choose(self, cut, pos, last_free, candidates, states, prefix_hash):
        if not candidates:
            return None
        old = []
        fresh = []
        sr = []
        evidence = {}
        # core.eligible supplies stable circular ordering for public-wait ties.
        ranked = sorted(candidates, key=lambda g: states[g].priority_time())
        for gw in ranked:
            state = states[gw]
            release, deadline, lower = self.contract(gw, cut)
            if lower and cut < deadline:
                old.append(gw)
            kind = state.estimate()[1]
            if kind == "sr":
                sr.append(gw)
                cleared = self.empty_sample[gw]
                if release is None or (cleared is not None and release <= cleared < state.sr_sample):
                    fresh.append(gw)
            evidence[gw] = (release, deadline, lower, kind)
        assert not set(old).intersection(fresh)
        wait_choice = ranked[0]
        old_choice = new_choice = wait_choice
        if old and fresh:
            old_choice = min(old, key=lambda gw: evidence[gw][1])
            new_choice = fresh[0]
            self.conflicts += 1
            support = {}
            for gw in ranked:
                release, due, lower, _ = evidence[gw]
                support[gw] = dict(states[gw].snapshot(), release_ns=release, due_ns=due,
                                   periodic_remaining_lower_IP_B=lower,
                                   last_zero_bsr_sample_ns=self.empty_sample[gw])
            core.write_line(self.decisions, {
                "batch": cut // core.PERIOD, "pos": pos, "cut_ns": cut,
                "public_prefix_sha256": prefix_hash.hexdigest(), "public": support,
                "old": old, "fresh_nonperiodic": fresh, "old_choice": old_choice,
                "new_choice": new_choice, "wait_choice": wait_choice})
        selected = {"old": old_choice, "new": new_choice, "wait": wait_choice}[self.policy]
        self.menu.writerow((cut // core.PERIOD, pos, cut, core.mask(candidates), core.mask(old),
                            core.mask(fresh), core.mask(sr), selected, old_choice, new_choice, wait_choice))
        self.menus += 1
        return selected


def compressed(stack, folder, name):
    return stack.enter_context(gzip.open(folder / name, "xt", encoding="utf-8", newline="", compresslevel=1))


def run(root, label, profile, policy):
    folder = root / profile / label / policy
    folder.mkdir(parents=True, exist_ok=True)
    records = sources.load_source(label)
    with ExitStack() as stack:
        menu = csv.writer(compressed(stack, folder, "menu.csv.gz"), lineterminator="\n")
        menu.writerow(MENU)
        decisions = compressed(stack, folder, "decisions.jsonl.gz")
        journal = compressed(stack, folder, "grants.jsonl.gz")
        controller = PeerController(sources.load_phase(label), profile, policy, menu, decisions)
        rows, info = core.run(records, "wide", "controlled", gateways=GATEWAYS,
                              controller=controller, journal=journal)
        messages = compressed(stack, folder, "messages.jsonl.gz")
        outcomes = {}
        for msg in records:
            row = rows[msg.key]
            public = row["last_packet_port_ns"]
            radio_end = public - core.FEEDBACK
            row.update(kind=msg.kind, ip_B=msg.radio_bytes, radio_end_ns=radio_end,
                       result_public_ns=public, radio_grant_start_ns=radio_end - core.SLOT)
            core.write_line(messages, row)
            if msg.born >= 0:
                counts = outcomes.setdefault(msg.kind, Counter())
                counts["total"] += 1
                counts["timely"] += row["timely"]
        assert info["IP_B_per_position"] == controller.constant_capacity
        assert info["costs"]["used_IP_B"] == sum(m.radio_bytes for m in records)
    summary = dict(segment=label, policy=policy, profile=profile, scored=outcomes,
                   carried_ids=[m.key for m in records if m.born < 0], menus=controller.menus,
                   conflicts=controller.conflicts, costs=info["costs"], source_costs=info["source_costs"],
                   drain_costs=info["drain_costs"], grants_by_gateway=info["grants_by_gateway"],
                   public_source_costs_period_ns=core.SOURCE_END, net_IP_B=controller.constant_capacity)
    with (folder / "summary.json").open("x", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"{profile}/{label}/{policy}: {controller.conflicts} mixed public decisions; {outcomes}", flush=True)


def verify(root, label, profile, policy):
    """Reconcile public certificates with private queues after both rules have been scored."""
    folder = root / profile / label / policy
    with gzip.open(folder / "decisions.jsonl.gz", "rt", encoding="utf-8") as f:
        forks = {(r["batch"], r["pos"]): r for r in map(json.loads, f)}
    records = sources.load_source(label)
    plane = core.DataPlane(records, GATEWAYS)
    capacity = PROFILES[profile][1]
    counts = Counter()
    chosen = Counter()
    transmitted = Counter()

    def outstanding(gw, release):
        return sum(u.msg.radio_bytes - u.sent for u in plane.queues[gw][1] if u.msg.born == release)

    with gzip.open(folder / "grants.jsonl.gz", "rt", encoding="utf-8") as fp:
        for entry in map(json.loads, fp):
            batch = entry["batch"]
            cut = batch * core.PERIOD
            plane.release(cut)
            # Both assignments are committed at the cut, before packing either position.
            for pos in (0, 1):
                f = forks.get((batch, pos))
                if f is None:
                    continue
                for gw in f["old"]:
                    public = f["public"][str(gw)]
                    real = outstanding(gw, public["release_ns"])
                    assert real >= public["periodic_remaining_lower_IP_B"] > 0
                    counts["old_candidate_positive_lower_bounds_verified"] += 1
                for gw in f["fresh_nonperiodic"]:
                    assert plane.bytes[gw][0] > 0 and plane.bytes[gw][1] == 0
                    counts["fresh_candidate_nonperiodic_buffer_verified"] += 1
            for pos, gw in enumerate(entry["assigned"]):
                start = cut + core.POSITION_OFFSETS[pos]
                plane.release(start)
                f = forks.pop((batch, pos), None)
                if gw is None:
                    assert entry["used_IP_B"][pos] == 0 and f is None
                    continue
                named_release = None
                if f is not None and gw in f["old"]:
                    named_release = f["public"][str(gw)]["release_ns"]
                    before = outstanding(gw, named_release)
                first_packet = len(plane.packets)
                amount = plane.serve(gw, capacity, start + core.SLOT + core.FEEDBACK)
                assert amount == entry["used_IP_B"][pos]
                if f is not None:
                    if named_release is not None:
                        chosen["old_gateway"] += 1
                        chosen["old_generation_served"] += outstanding(gw, named_release) < before
                    elif gw in f["fresh_nonperiodic"]:
                        chosen["new_gateway"] += 1
                        kinds = {p.msg.kind for p in plane.packets[first_packet:]}
                        for kind in kinds:
                            transmitted[kind] += 1
                    else:
                        chosen["other_gateway"] += 1
    assert not forks and not plane.future and not any(any(pair) for pair in plane.bytes)
    output = dict(profile=profile, segment=label, policy=policy, candidates=counts,
                  selected=chosen, fresh_selection_actual_kinds=transmitted)
    with (folder / "public_eligibility_audit.json").open("w", encoding="utf-8") as fp:
        json.dump(output, fp, indent=2)
    print(json.dumps(output), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--profile", choices=PROFILES)
    parser.add_argument("--segment", choices=("q1", "q3"))
    parser.add_argument("--policy", choices=POLICIES)
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--verify", action="store_true",
                        help="Audit existing grant journals and public labels without making scheduling decisions.")
    args = parser.parse_args()
    selected = (args.profile, args.segment, args.policy)
    action = verify if args.verify else run
    if args.all:
        if any(selected):
            parser.error("--all runs both profiles, both segments and all three policies")
        for profile in PROFILES:
            for label in ("q1", "q3"):
                for policy in POLICIES:
                    action(args.out, label, profile, policy)
    else:
        if not all(selected):
            parser.error("provide --all, or supply --profile, --segment and --policy")
        action(args.out, args.segment, args.profile, args.policy)


if __name__ == "__main__":
    main()
