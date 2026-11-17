"""Conditional missing-car priority on the published beam phases and frozen radio.

The imagined message delivers a timestamped application receipt bitmap to the
scheduler without transport time or resources. The two observation endpoints
are evaluated separately; both are scored at the peer. Only the sole missing
source can override the frozen receipt action.
"""

import argparse
from bisect import bisect_left
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import json
from itertools import product
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from tools import agv_loaded_long_radio as r
from tools import check_agv_loaded_long_history as old


N = 120_000
NSLOTS = r.slots_for(N)
NIL = old.MISSING
DEST = old.OUT.parent / "agv_missing_confirmation_v1_20261115"


class Seen:
    def __init__(self, first, delays, edge=None):
        self.first = first
        self.delays = delays
        self.edge = edge
        self.peer = [NIL, NIL]
        self.controller = [NIL, NIL]

    def copy(self):
        new = Seen(self.first, self.delays, self.edge)
        new.peer = self.peer.copy()
        new.controller = self.controller.copy()
        return new

    def capture(self, car, gen, gate):
        at_edge = self.edge is not None and gen == self.edge[car]
        if not at_edge and (gen < self.first[car] or gen % old.TICKS):
            return
        cpu, peer_lag = self.delays
        self.controller[car] = min(self.controller[car], gate + int(cpu[car, gen]))
        self.peer[car] = min(self.peer[car], gate + int(peer_lag[car, gen]))

    def receipt(self, mode):
        return self.controller if mode == "controller" else self.peer

    def forced(self, cutoff, mode):
        watch = self.receipt(mode)
        a = watch[0] < cutoff
        b = watch[1] < cutoff
        if a == b:
            return None
        return "B" if a else "A"


class Accounting(r.Segment):
    def __init__(self, seen):
        super().__init__()
        self.seen = seen

    def delivery(self, car, gen, end, timely):
        super().delivery(car, gen, end, timely)
        self.seen.capture(car, gen, end)


def shell(tape, gain, audit=False):
    return SimpleNamespace(tape=tape, gain=gain, traffic=r._traffic(N), policy="receipt",
                           eval_range=range(8, N - 1), forks=[], snapshots={} if audit else None)


def advance_and_serve(state, slot, settings, out, mode=None, forced=None, collect=False):
    r._advance(state, slot, settings, out)
    choice = forced
    if choice is None and mode is not None:
        choice = out.seen.forced(slot * r.SLOT, mode)
    r._serve(state, slot, settings, out, record_forks=collect, force=choice)


def anchored_original(tape, gain, archives, anchors):
    """One full original-path rerun supplies pre-advance radio checkpoints."""
    data = r.Run(tape, gain, r._traffic(N), "receipt", range(8,N-1), False, False)
    state = r.State()
    result = {}
    for slot in range(tape.slots):
        if slot in anchors:
            result[slot] = state.copy()
        r._advance(state, slot, data, data)
        r._serve(state, slot, data, data)
    assert set(result) == anchors
    assert data.grants == int(archives["receipt_grants"]) and data.retries == int(archives["receipt_retries"])
    assert np.array_equal(data.fast_ns, archives["receipt_fast_ns"])
    assert np.array_equal(data.ordinary, archives["receipt_ordinary"])
    return result


@dataclass
class Paired:
    before: Accounting
    priority: Accounting
    settings: object
    root: r.State
    forks_seen: dict
    stop: int


def pair_replay(tape, gain, first, delays, anchor, root, mode, edge):
    settings = shell(tape, gain, audit=True)
    original, priority = root.copy(), root.copy()
    old_out = Accounting(Seen(first, delays, edge))
    new_out = Accounting(Seen(first, delays, edge))
    forks_seen = {}
    for slot in range(anchor, tape.slots):
        cutoff = slot * r.SLOT
        # After both routes completed, a shared radio state and settled mask
        # imply the two policies make identical decisions on the whole suffix.
        if (max(old_out.seen.peer) < cutoff-r.SLOT and max(new_out.seen.peer) < cutoff-r.SLOT
                and max(new_out.seen.receipt(mode)) < cutoff-r.SLOT and original == priority):
            return Paired(old_out, new_out, settings, root, forks_seen, slot)
        advance_and_serve(original, slot, settings, old_out)
        previous = len(settings.forks)
        advance_and_serve(priority, slot, settings, new_out, mode=mode, collect=True)
        if len(settings.forks) != previous:
            forks_seen[slot] = new_out.seen.copy()
    assert not (priority.pending or priority.retries or priority.in_gate or priority.free)
    return Paired(old_out, new_out, settings, root, forks_seen, tape.slots)


def compatible(readings, other, now):
    # After _advance, every further unpublished CRC has publication >= now.
    # Its future gate, CPU and peer end cannot precede an already delivered value.
    return all(a == b or max(a,b) < now for a,b in zip(readings, other))


def flipped(base, focus, mode, inspect_attempts=False):
    group = base.settings
    slot = focus["slot"]
    first_state = group.snapshots[slot]
    original, changed = first_state.copy(), first_state.copy()
    watched = base.forks_seen[slot]
    cost0 = Accounting(watched.copy())
    cost1 = Accounting(watched.copy())
    if inspect_attempts:
        cost0.log = []
        cost1.log = []
    alternate = "B" if focus["choice"] == "A" else "A"
    r._serve(original, slot, group, cost0, force=focus["choice"])
    r._serve(changed, slot, group, cost1, force=alternate)
    joined = group.tape.slots
    for s in range(slot + 1, group.tape.slots):
        now = s * r.SLOT
        for st, out in ((original,cost0),(changed,cost1)):
            r._advance(st, s, group, out)
        if (original == changed and compatible(cost0.seen.peer, cost1.seen.peer, now)
                and compatible(cost0.seen.receipt(mode), cost1.seen.receipt(mode), now)):
            joined = s
            break
        for st, out in ((original,cost0),(changed,cost1)):
            r._serve(st, s, group, out, force=out.seen.forced(now,mode))
    baseline_peer = base.priority.seen.peer
    if joined < group.tape.slots:
        # If both had the same earliest peer receipt at convergence, inherit
        # also any later shared success on the full baseline. Unequal values
        # must already have occurred on both sides (see compatible).
        alt_peer = [q if p != q else ultimate for p,q,ultimate in
                    zip(cost0.seen.peer,cost1.seen.peer,baseline_peer)]
        assert all(p == q or p == ultimate for p,q,ultimate in
                   zip(cost0.seen.peer,cost1.seen.peer,baseline_peer))
    else:
        assert cost0.seen.peer == baseline_peer
        alt_peer = cost1.seen.peer
    saved = sorted(cost1.ordinary - cost0.ordinary)
    lost = sorted(cost0.ordinary - cost1.ordinary)
    attempts = None
    last_srs = None
    if inspect_attempts:
        attempts = []
        for out in (cost0,cost1):
            attempts.append([dict(slot=s,car=car,attempt=n,decoded=ok,
                                  crc_published_ns=r.radio.publish(s))
                             for s,(car,g),n,ok in out.log if g == focus["gen"]])
        last_srs = public_srs(group.tape,group.gain,slot)
    return dict(peer=alt_peer, ordinary_saved=saved, ordinary_lost=lost,
                retrospective_attempts=attempts, latest_public_srs=last_srs,
                grant_delta=cost1.grants - cost0.grants, retry_delta=cost1.retries - cost0.retries,
                rejoin_slot=joined)


def classify(result, other):
    x, y = max(result), max(other)
    if x == NIL and y == NIL:
        return "both_incomplete", 0
    if x == NIL:
        return "recovered", 0
    if y == NIL:
        return "lost", 0
    return ("faster" if y < x else "slower" if y > x else "tied"), x - y


def visible(watch, now):
    return [t if t < now else None for t in watch]


def public_srs(tape, gain, slot):
    # The SRS is timestamped at the end of a slot with strict-before visibility.
    sampled = slot - 2
    return dict(slot=sampled, observation_ns=(sampled + 1)*r.SLOT,
                measured_db=[10*math.log10(tape.measured(c,sampled,gain)) for c in range(2)])


def frames_from(bits):
    return {(int(c), int(b), int(f)+1) for c,b,f in zip(*np.where(bits))}


def independently_verify(tape, gain, first, delays, mode, slots, archived, expected, edge):
    """No checkpoints or merging. Run a chosen arm from empty through drain."""
    seen = Seen(first, delays, edge)
    class CheckRun(r.Run):
        def delivery(self, car, gen, end, timely):
            super().delivery(car, gen, end, timely)
            seen.capture(car, gen, end)

    data = CheckRun(tape, gain, r._traffic(N), "receipt", range(8,N-1), False, False)
    state = r.State()
    for slot in range(tape.slots):
        cutoff = slot*r.SLOT
        r._advance(state, slot, data, data)
        become = slots[1] if slots and slot == slots[0] else None
        if become is None:
            a,b = visible(seen.receipt(mode),cutoff)
            if a is None and b is not None:
                become = "A"
            if b is None and a is not None:
                become = "B"
        r._serve(state, slot, data, data, force=become)
    assert seen.peer == expected["peer"]
    prev = archived["receipt_ordinary"]
    assert frames_from(data.ordinary & ~prev) == set(expected["saved"])
    assert frames_from(prev & ~data.ordinary) == set(expected["lost"])
    assert data.grants - int(archived["receipt_grants"]) == expected["grant_delta"]
    assert data.retries - int(archived["receipt_retries"]) == expected["retry_delta"]


def feedback_deadlines(base, rows, orig_prefix, orig_suffix, mode):
    """Earliest mismatch for a hypothetical equal delivery delay on publish AND clearing.

    Before the first differing grant the simulated zero-delay prefix is exact.
    No inference about downstream effects is made after a mismatch.
    """
    from itertools import chain
    times = base.priority.seen.receipt(mode)
    in_order = sorted(range(2), key=lambda c: times[c])
    t1, t2 = (times[c] for c in in_order)
    fixed_ns = (625000, 5000000, 10000000)
    first = {str(d): None for d in fixed_ns}
    critical = None
    if t1 == t2:
        return dict(first_possible_departure=None,first_mismatch_at_delay=first)
    who = "AB"[in_order[1]]
    for f in chain(rows[:orig_prefix],base.settings.forks,rows[orig_suffix:]):
        cutoff = f["slot"]*r.SLOT
        conventional = r._action(base.settings,f["gen"],f["confirmed"],f["possible"])
        lo, hi = max(0,cutoff-t2), cutoff-t1
        # Strictly received before cutoff: at lo the second is still missing,
        # at hi even the first report has not reached the scheduler.
        baseline = who if lo <= 0 < hi else conventional
        assert baseline == f["choice"]
        if lo >= hi or conventional == who:
            continue
        threshold = hi if lo == 0 else lo
        if critical is None or threshold < critical["delay_ns"]:
            critical=dict(delay_ns=threshold,slot=f["slot"],at_ns=cutoff,
                          reason="first_report_not_visible" if lo==0 else "clearing_not_visible")
        for d in fixed_ns:
            delayed = who if lo <= d < hi else conventional
            if first[str(d)] is None and delayed!=baseline:
                first[str(d)] = dict(slot=f["slot"],choice_zero=baseline,choice_delayed=delayed)
    return dict(first_possible_departure=critical,first_mismatch_at_delay=first)


def evaluate_case(seed, gain, stage, mode, tape, archives, rows, original_slots, base, first, delays, anchor, edge_case):
    edge = tuple(edge_case["first"]) if edge_case else None
    secured = base.priority.ordinary - base.before.ordinary
    dropped = base.before.ordinary - base.priority.ordinary
    orig_gates = archives["receipt_fast_ns"]
    for c in range(2):
        ticks = np.arange(first[c], N, old.TICKS)
        if edge is not None:
            ticks = np.unique(np.append(ticks,edge[c]))
        ticks = ticks[orig_gates[c,ticks] >= 0]
        for endpoint, lag in ((base.before.seen.peer, delays[1]),
                              (base.before.seen.controller, delays[0])):
            assert min((int(orig_gates[c,g] + lag[c,g]) for g in ticks),default=NIL) == endpoint[c]
    before = bisect_left(original_slots,anchor)
    after_start = bisect_left(original_slots,base.stop)
    # Before the start every path returns to the common original state before
    # any marker transmission. After the stop both receipts are in the past.
    early_gen = min((*first,*(edge or first)))*r.PERIOD//r.SLOT
    assert all(row["rejoin_slot"] <= early_gen for row in rows[:before])
    prefix_ties = before
    suffix_ties = len(rows)-after_start
    counts = Counter(tied=prefix_ties+suffix_ties)
    safe = Counter()
    witnesses = []
    masks = Counter()
    cross_srs = {"missing_weaker": Counter(), "missing_equal_or_stronger": Counter()}
    changed_decisions = []
    grants = base.priority.grants-base.before.grants
    retries = base.priority.retries-base.before.retries
    max_gain = max_safe = max_increase = 0
    fullcheck = None
    focal_witness = None
    for fork in base.settings.forks:
        slot = fork["slot"]
        now = slot*r.SLOT
        observed = base.forks_seen[slot]
        recommended = observed.forced(now,mode)
        ref_choice = r._action(base.settings,fork["gen"],fork["confirmed"],fork["possible"])
        assert fork["choice"] == (recommended or ref_choice)
        masks[recommended or "tie"] += 1
        seen = visible(observed.receipt(mode),now)
        if recommended is not None and recommended != ref_choice:
            changed_decisions.append([slot,recommended,min(now-v for v in seen if v is not None)])
        is_focal = edge_case is not None and slot == edge_case["slot"]
        d = flipped(base,fork,mode,inspect_attempts=is_focal)
        tag, diff = classify(base.priority.seen.peer, d["peer"])
        fsrs = None
        if edge_case and recommended:
            fsrs = public_srs(tape,gain,slot)
            i = "AB".index(recommended)
            order = fsrs["measured_db"][i] < fsrs["measured_db"][1-i]
            group = cross_srs["missing_weaker" if order else "missing_equal_or_stronger"]
            group[tag] += 1
            group["forks"] += 1
            group["ordinary_loss"] += bool(d["ordinary_lost"])
            if not d["ordinary_lost"]:
                group["safe_"+tag] += 1
                if d["grant_delta"]<=0:
                    group["no_extra_grants_safe_"+tag] += 1
        counts[tag] += 1
        max_gain = max(max_gain,diff)
        max_increase = max(max_increase,-diff)
        if not d["ordinary_lost"]:
            safe[tag] += 1
            max_safe = max(max_safe,diff)
            if d["grant_delta"] <= 0:
                safe["grants_nonincreasing_"+tag] += 1
        new_lost = (dropped-set(d["ordinary_saved"])) | (set(d["ordinary_lost"])-secured)
        if not new_lost:
            safe["ordinary_vs_original_"+tag] += 1
        if tag not in ("tied", "both_incomplete") or is_focal:
            details = dict(slot=slot, generation=fork["gen"], choice=fork["choice"], cause=tag,
                                  saving_ns=diff, baseline_peer_ns=base.priority.seen.peer, alternate_peer_ns=d["peer"],
                                  cutoff_ns=now, visible_control_ns=visible(observed.controller,now),
                                  visible_peer_ns=visible(observed.peer,now), visible_in_policy_ns=seen,
                                  since_single_receipt_ns=(now-min(v for v in seen if v is not None)) if recommended else None,
                                  ordinary_saved=d["ordinary_saved"],ordinary_lost=d["ordinary_lost"],
                                  ordinary_vs_original_lost_n=len(new_lost),grant_delta=d["grant_delta"],
                                  retry_delta=d["retry_delta"])
            if is_focal:
                details["retrospective_focal_attempts"]=d["retrospective_attempts"]
                details["latest_public_srs"]=d["latest_public_srs"]
            if fsrs is not None:
                details["latest_public_srs"]=fsrs
            if tag not in ("tied","both_incomplete"):
                witnesses.append(details)
            if is_focal:
                focal_witness=details
        do_check = seed==7100 and gain==0 and stage==4 and mode=="peer" and (
            (edge_case is None and first[0]<first[1]) or (edge_case is not None and edge_case["original_gain"]==0))
        if do_check and (fullcheck is None or is_focal):
            fullcheck = (slot, fork["choice"], d,
                         (secured-set(d["ordinary_lost"])) | (set(d["ordinary_saved"])-dropped), new_lost)
    assert sum(counts.values()) == prefix_ties+suffix_ties+len(base.settings.forks)
    if fullcheck is not None:
        independently_verify(tape,gain,first,delays,mode,None,archives,
                             dict(peer=base.priority.seen.peer, saved=secured,lost=dropped,
                                  grant_delta=grants,retry_delta=retries),edge)
        slot, choice, d, saved, lost = fullcheck
        forced = (slot,"B" if choice=="A" else "A")
        independently_verify(tape,gain,first,delays,mode,forced,archives,
                             dict(peer=d["peer"], saved=saved,lost=lost,
                                  grant_delta=grants+d["grant_delta"],retry_delta=retries+d["retry_delta"]),edge)
    scope = dict(prefix_identical_before_any_report=prefix_ties, explicit_forks=len(base.settings.forks),
                 suffix_after_both_steps_closed=suffix_ties, start_slot=anchor, receipt_rejoin_slot=base.stop,
                 checked_independent_slot=fullcheck[0] if fullcheck else None)
    original_complete = max(base.before.seen.peer)
    priority_complete = max(base.priority.seen.peer)
    edge_gates=None
    if edge is not None:
        edge_gates=[]
        for c,g in enumerate(edge):
            was=int(orig_gates[c,g])
            now=(base.priority.fast.get((c,g),-1) if (c,g) in base.before.fast or (c,g) in base.priority.fast
                 else was)
            edge_gates.append(dict(car="AB"[c], gen=g, original_gate_ns=was, priority_gate_ns=now))
        if focal_witness is None:
            slot=edge_case["slot"]
            pos=bisect_left(original_slots,slot)
            in_shared=(slot<anchor or slot>=base.stop)
            enabled=in_shared and pos<len(rows) and rows[pos]["slot"]==slot
            focal_witness=dict(slot=slot,eligible=enabled,
                               cause="outside_step_already_closed_or_unstarted" if enabled else "not_a_fork",
                               choice=rows[pos]["choice"] if enabled else None)
    result = dict(stage=stage,mode=mode,first_timer_generations=list(first),scope=scope,
                edge_case=edge_case,first_edge_gates=edge_gates,previous_witness_on_priority_path=focal_witness,
                equal_feedback_delay=feedback_deadlines(base,rows,before,after_start,mode),
                default_peer_ns=base.before.seen.peer,missing_priority_peer_ns=base.priority.seen.peer,
                default_controller_ns=base.before.seen.controller,missing_priority_controller_ns=base.priority.seen.controller,
                completion_status=classify(base.before.seen.peer,base.priority.seen.peer)[0],
                saving_vs_original_ns=original_complete-priority_complete if max(original_complete,priority_complete)<NIL else None,
                ordinary_saved_vs_original=sorted(secured),ordinary_lost_vs_original=sorted(dropped),
                grant_delta_vs_original=grants,retry_delta_vs_original=retries,
                eligible_mask=sorted(masks.items()),changes_to_radio_receipt_choice=changed_decisions,
                cf_classification=dict(counts),cf_safe_within_explicit_range=dict(safe),
                max_cf_saving_ns=max_gain,max_cf_saving_ordinary_safe_ns=max_safe,
                max_cf_harm_ns=max_increase,witnesses=witnesses)
    if edge_case:
        result["single_missing_previous_srs"]=cross_srs
    return result


def run_seed(task):
    seed, include_edge=task
    print(f"Preparing original 600 s tape {seed}",flush=True)
    tape = r.make_world(seed,NSLOTS)
    delays=(np.asarray([old.control.draws("fifo",2601,car,N) for car in "AB"]),old.lags(N))
    panels=json.loads((old.OUT/"beam_phases.json").read_text(encoding="utf8"))["panels"]
    stages={stage:[np.unique(old.generation_range(p["phase_entries"][stage-1]["interval_s"],c,"timer")[1]).tolist()
                   for c,p in enumerate(panels)] for stage in (4,5,6)}
    setups=[]
    if include_edge:
        source=json.loads((old.OUT/"600s_beam_summary.json").read_text(encoding="utf8"))
        for ref_gain in (0,14):
            for phase in source[f"7100_{ref_gain}"]["phases"]:
                if phase["mode"]!="edge_timer":
                    continue
                row=max(phase["witnesses"],key=lambda w:w["max_shorter_ns"])
                first=tuple(row["snapshot_gen_at_max"])
                edge=dict(first=row["pair_at_max"],slot=row["slot"],original_gain=ref_gain,
                          old_max_ns=row["max_shorter_ns"],original_cutoff_choice=row["choice"])
                setups.append((int(phase["stage"]),first,edge))
    else:
        for stage,(ta,tb) in stages.items():
            for first in product(ta,tb):
                setups.append((stage,first,None))
    records=[]
    for gain in (0,14):
        archives,rows=old.read_run(600,seed,gain)
        original_slots=[f["slot"] for f in rows]
        candidates={min((*first, *(edge["first"] if edge else first))) * r.PERIOD // r.SLOT
                    for _,first,edge in setups}
        # Search only pre-marker state convergence; no performance labels enter the cut.
        anchors={first:min([first]+[f["slot"] for f in rows if f["slot"]<first<f["rejoin_slot"]])
                 for first in candidates}
        roots=anchored_original(tape,gain,archives,set(anchors.values()))
        for stage,first,edge in setups:
            fedge=tuple(edge["first"]) if edge else None
            anchor=anchors[min((*first,*(fedge or first)))*r.PERIOD//r.SLOT]
            for mode in ("peer","controller"):
                case=pair_replay(tape,gain,first,delays,anchor,roots[anchor],mode,fedge)
                result=evaluate_case(seed,gain,stage,mode,tape,archives,rows,original_slots,
                                     case,first,delays,anchor,edge)
                records.append(dict(seed=seed,gain=gain,**result))
        print(f"Finished {seed} {gain} dB",flush=True)
    return records


def write_summary():
    archive={}
    for filename in ("continuous.json","continuous_edge.json"):
        rows=json.loads((DEST/filename).read_text(encoding="utf8"))
        summary={}
        for mode in ("peer","controller"):
            cases=[row for row in rows if row["mode"]==mode]
            outcomes=Counter(row["completion_status"] for row in cases)
            signs=Counter()
            safe_improvements=[]
            for row in cases:
                signs.update(row["cf_classification"])
                for witness in row["witnesses"]:
                    if witness["saving_ns"]>0 and not witness["ordinary_lost"]:
                        safe_improvements.append(dict(seed=row["seed"],gain=row["gain"],stage=row["stage"],
                            timers=row["first_timer_generations"],edge=row["edge_case"],slot=witness["slot"],
                            choice=witness["choice"],saving_ns=witness["saving_ns"],grant_delta=witness["grant_delta"],
                            ordinary_saved=len(witness["ordinary_saved"]),ordinary_lost_vs_original=witness["ordinary_vs_original_lost_n"]))
            limits=[row["equal_feedback_delay"]["first_possible_departure"]
                    for row in cases if row["equal_feedback_delay"]["first_possible_departure"]]
            changed=[x[2] for row in cases for x in row["changes_to_radio_receipt_choice"]]
            summary[mode]=dict(cases=len(cases),outcomes_against_radio=dict(outcomes),
                radio_ordinary_no_new_loss=sum(not r["ordinary_lost_vs_original"] for r in cases),
                range_grant_delta=[min(r["grant_delta_vs_original"] for r in cases),
                                   max(r["grant_delta_vs_original"] for r in cases)],
                alternative_outcomes=dict(signs),ordinary_safe_improvements=safe_improvements,
                override_cases=sum(bool(r["changes_to_radio_receipt_choice"]) for r in cases),
                override_count=len(changed),first_receipt_age_range_ns=[min(changed),max(changed)],
                earliest_grant_mismatch_uniform_delay=min(limits,key=lambda r:r["delay_ns"]) if limits else None,
                matching_whole_trajectory_at_uniform_delay={str(d):sum(x["equal_feedback_delay"]
                    ["first_mismatch_at_delay"][str(d)] is None for x in cases) for d in (625000,5000000,10000000)})
            if "single_missing_previous_srs" in cases[0]:
                summary[mode]["single_missing_previous_srs"]={
                    name:dict(sum((Counter(x["single_missing_previous_srs"][name]) for x in cases),Counter()))
                    for name in cases[0]["single_missing_previous_srs"]}
        archive[filename]=summary
    target=DEST/"continuous_summary.json"
    tmp=target.with_suffix(".tmp")
    tmp.write_text(json.dumps(archive,indent=1)+"\n",encoding="utf8")
    tmp.replace(target)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed",type=int,choices=(7100,7101))
    parser.add_argument("--edge-witnesses",action="store_true")
    parser.add_argument("--summary",action="store_true",help="Summarize both existing full archives.")
    args=parser.parse_args()
    if args.summary:
        write_summary()
        return
    seeds=[args.seed] if args.seed else [7100,7101]
    tasks=[(seed,args.edge_witnesses) for seed in seeds]
    if len(tasks)==1:
        results=run_seed(tasks[0])
    else:
        with ProcessPoolExecutor(max_workers=2) as pool:
            results=[row for items in pool.map(run_seed,tasks) for row in items]
    DEST.mkdir(exist_ok=True)
    name="continuous"+("_edge" if args.edge_witnesses else "")+(f"_{args.seed}" if args.seed else "")+".json"
    target=DEST/name
    tmp=target.with_suffix(".tmp")
    tmp.write_text(json.dumps(results,indent=1)+"\n",encoding="utf8")
    tmp.replace(target)
    print(f"{len(results)} continuous conditional cases archived in {target}",flush=True)


if __name__ == "__main__":
    main()
