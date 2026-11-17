"""Evaluate one loaded-step handshake on paired, fixed-phase uplink replays."""

import gzip
import hashlib
import json
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import product

from tools import agv_loaded_radio_replay as net
from tools import check_agv_processing_control_pairs as control
from tools import check_agv_processing_retry as radio


DEST = radio.DEST.parent / "agv_loaded_step_history_v1_20261115"
HORIZON = 120_000_000
POLICIES = ("phase", "receipt", "inflight", "A", "B")
PATTERNS = {"PP": (-1, -1), "PC": (-1, 0), "CP": (0, -1), "CC": (0, 0)}
MODES = ("level", "once")
READOUTS = ("gateway", "peer")


@lru_cache(maxsize=2)
def return_lags(car):
    peer = "B" if car == "A" else "A"
    cpu = control.draws("fifo", 2601, car, 20)
    downlink = control.draws("dl", 2601, peer, 20)
    return [int(value) for value in cpu + downlink]


def quantify(blocks, log):
    ends = radio.all_ends(blocks, log)
    assert ends == radio.endpoint(blocks, log)
    assert all(time <= HORIZON for time in ends.values())
    fast = {}
    ordinary = set()
    fast_timely = 0
    ordinary_total = 0
    for (car, gen), block in blocks.items():
        for frame in block.frames:
            if frame.flow == 0:
                if frame in ends:
                    gate = ends[frame]
                    fast[car, gen] = (gate, gate + return_lags(car)[gen])
                    fast_timely += gate <= frame.deadline
            else:
                ordinary_total += 1
                if frame in ends and ends[frame] <= frame.deadline:
                    ordinary.add(f"{car}/{frame.flow}/{frame.born}")
    assert ordinary_total == 100
    return fast, dict(ordinary=sorted(ordinary), fast_timely=fast_timely, grants=len(log),
                      retries=sum(attempt > 1 for _, _, attempt, _ in log))


def transitions(blocks, fast, gen):
    result = {}
    for pattern, shifts in PATTERNS.items():
        gens = [gen + shift for shift in shifts]
        both_ready = max(blocks[car, g].frames[0].born for car, g in zip("AB", gens))
        result[pattern] = {}
        for mode in MODES:
            endpoints = []
            for car, first in zip("AB", gens):
                eligible = range(first, 20) if mode == "level" else (first,)
                arrivals = [fast[car, i] for i in eligible if (car, i) in fast]
                endpoints.append([min((row[k] for row in arrivals), default=None) for k in (0, 1)])
            result[pattern][mode] = {}
            for k, name in enumerate(READOUTS):
                receipts = [row[k] for row in endpoints]
                arrived = None if None in receipts else max(both_ready, *receipts)
                complete = arrived is not None and arrived <= HORIZON
                wait = (arrived if complete else HORIZON) - both_ready
                result[pattern][mode][name] = dict(wait_ns=wait, complete=complete, receipts=receipts)
    return result


def verify_step(blocks, fast, gen, result):
    # Independent event ordering for the receiver's two completion latches.
    for index, end in enumerate(READOUTS):
        delivered = sorted((times[index], car, number) for (car, number), times in fast.items())
        for pattern, shifts in PATTERNS.items():
            first = dict(zip("AB", (gen + shift for shift in shifts)))
            ready = max(blocks[car, number].frames[0].born for car, number in first.items())
            for mode in MODES:
                received = set()
                release = None
                for time, sender, sequence in delivered:
                    if time > HORIZON:
                        break
                    if sequence == first[sender] or (mode == "level" and sequence > first[sender]):
                        received.add(sender)
                    if len(received) == 2:
                        release = max(time, ready)
                        break
                actual = result[pattern][mode][end]
                assert actual["complete"] == (release is not None)
                assert actual["wait_ns"] == (release if release is not None else HORIZON) - ready


def log_prefix(log, slot):
    return [row for row in log if row[0] < slot]


def identity(rows):
    compact = json.dumps(rows, separators=(",", ":")).encode()
    return hashlib.sha256(compact).hexdigest()


def decide(first, second):
    if first < second:
        return "A"
    if first > second:
        return "B"
    return "="


def fork_pair(blocks, gen, base, settings):
    arms = {}
    prefix = None
    public = None
    active = next((f for f in base[1] if f["gen"] == gen), None)
    if active is None:
        return None
    slot = active["slot"]
    for car in "AB":
        log, records = base if active["choice"] == car else net.replay(
            blocks, "phase", force=(gen, car), **settings)
        other = next(f for f in records if f["gen"] == gen)
        before = log_prefix(log, slot)
        if prefix is None:
            prefix, public = before, radio.public_view(log, slot)
        assert other["slot"] == slot and other["choice"] == car
        assert prefix == before and public == radio.public_view(log, slot)
        fast, resources = quantify(blocks, log)
        step = transitions(blocks, fast, gen)
        verify_step(blocks, fast, gen, step)
        arms[car] = dict(transition=step, resources=resources)
    winners = {}
    for pattern, mode, end in product(PATTERNS, MODES, READOUTS):
        left, right = [arms[car]["transition"][pattern][mode][end]["wait_ns"] for car in "AB"]
        winners[f"{pattern}/{mode}/{end}"] = decide(left, right)
    return dict(fork=active, prefix=public, public_hash=identity(public), arms=arms, winners=winners)


def natural(blocks):
    sources, pairs = [], []
    for gain, seed in product((0, 14), range(7100, 7116)):
        world = radio.cal.service.world(seed, gain)
        outputs = {}
        baseline = None
        for policy in POLICIES:
            log, forks = net.replay(blocks, policy, world=world)
            if policy == "phase":
                baseline = (log, forks)
            fast, resources = quantify(blocks, log)
            by_gen = {str(gen): transitions(blocks, fast, gen) for gen in net.EVAL_GENS}
            for gen in net.EVAL_GENS:
                verify_step(blocks, fast, gen, by_gen[str(gen)])
            outputs[policy] = dict(resources=resources, forks=forks, steps=by_gen, grants=log)
        for fork in baseline[1]:
            pair = fork_pair(blocks, fork["gen"], baseline, dict(world=world))
            pairs.append(dict(seed=seed, gain=gain, **pair))
        sources.append(dict(seed=seed, gain=gain, policies=outputs))
    return sources, pairs


def controlled(blocks):
    pairs, skipped, flips = [], [], []
    for gen, a_faults, b_faults in product(net.EVAL_GENS, (0, 1, 5), (0, 1, 5)):
        settings = dict(focal=gen, past=(a_faults, b_faults))
        base = net.replay(blocks, "phase", **settings)
        pair = fork_pair(blocks, gen, base, settings)
        case = [gen, a_faults, b_faults]
        if pair is None:
            skipped.append(case)
            continue
        pairs.append(dict(case=case, **pair))
        for s, key, _, ok in pair["prefix"]:
            if ok is not None or key[1] >= gen:
                continue
            alt = dict(**settings, flip_slot=s)
            alternate = net.replay(blocks, "phase", **alt)
            other = fork_pair(blocks, gen, alternate, alt)
            assert other is not None and other["public_hash"] == pair["public_hash"]
            flips.append(dict(case=case, flipped=s, **other))
    return pairs, skipped, flips


def compare(values):
    # Each item is one paired query. Positive means the history rule saved wait.
    differences = [left["wait_ns"] - right["wait_ns"] for left, right in values]
    return dict(n=len(values), improved=sum(d > 0 for d in differences),
                worsened=sum(d < 0 for d in differences), equal=differences.count(0),
                total_saved_ns=sum(max(0, d) for d in differences),
                total_added_ns=sum(max(0, -d) for d in differences),
                min_gain_ns=min(differences), max_gain_ns=max(differences),
                incomplete_ref=sum(not a["complete"] for a, _ in values),
                incomplete_rule=sum(not b["complete"] for _, b in values))


def natural_summary(sources):
    result = {}
    for gain in (0, 14):
        sample = [s["policies"] for s in sources if s["gain"] == gain]
        counts = [len(item["phase"]["forks"]) for item in sample]
        report = dict(phase_forks=sum(counts), seeds_with_forks=sum(n > 0 for n in counts),
                      seeds_with_repeated_forks=sum(n > 1 for n in counts), forks_per_seed=counts)
        for policy in POLICIES:
            rows = [item[policy] for item in sample]
            costs = Counter()
            rescued, displaced = Counter(), Counter()
            per_flow = Counter()
            for item, row in zip(sample, rows):
                current = row["resources"]
                for name in ("grants", "retries", "fast_timely"):
                    costs[name] += current[name]
                ref = set(item["phase"]["resources"]["ordinary"])
                target = set(current["ordinary"])
                costs["ordinary_timely"] += len(target)
                for values, counter in ((target - ref, rescued), (ref - target, displaced), (target, per_flow)):
                    counter.update("/".join(label.split("/")[:2]) for label in values)
            costs["cce"] = 4 * costs["grants"]
            costs["pusch_prb_symbols"] = 720 * costs["grants"]
            costs["srs_prb_symbols"] = 120 * radio.cal.service.STEPS * len(sample)
            step_scores = {}
            for pattern, mode, end in product(PATTERNS, MODES, READOUTS):
                values = []
                seed_gains = []
                for item, row in zip(sample, rows):
                    paired = [(item["phase"]["steps"][str(g)][pattern][mode][end],
                               row["steps"][str(g)][pattern][mode][end]) for g in net.EVAL_GENS]
                    seed_gains.append(sum(x["wait_ns"]-y["wait_ns"] for x,y in paired))
                    values.extend(paired)
                step_scores[f"{pattern}/{mode}/{end}"] = dict(
                    **compare(values), seeds_improved=sum(v > 0 for v in seed_gains),
                    seeds_worsened=sum(v < 0 for v in seed_gains))
            report[policy] = dict(costs=dict(costs), ordinary_saved=dict(rescued),
                                  ordinary_displaced=dict(displaced), ordinary_by_flow=dict(per_flow),
                                  scores=step_scores)
        result[str(gain)] = report
    return result


def causal_summary(pairs, flipped):
    res = {}
    for mode, end in product(MODES, READOUTS):
        groups, settled = defaultdict(dict), defaultdict(dict)
        hidden_both = []
        for row in pairs:
            gen, a, b = row["case"]
            f = row["fork"]
            directions = set()
            for pat in PATTERNS:
                key = (gen, f["slot"], pat)
                winner = row["winners"][f"{pat}/{mode}/{end}"]
                groups[key][a,b] = winner
                if all(r[3] is not None for r in row["prefix"]):
                    settled[key][a,b] = winner
                directions.add(winner)
            if {"A","B"} <= directions:
                hidden_both.append(row["case"])
        def opposite(mapping):
            return [list(key) for key, values in mapping.items() if {"A", "B"} <= set(values.values())]

        found = opposite(groups)
        uncertain = []
        for alt in flipped:
            row = next(q for q in pairs if q["case"] == alt["case"])
            for pat in PATTERNS:
                key = f"{pat}/{mode}/{end}"
                if {row["winners"][key], alt["winners"][key]} == {"A","B"}:
                    uncertain.append([alt["case"], alt["flipped"], pat])
        comparisons = {}
        for pat in PATTERNS:
            for rule in ("receipt", "inflight"):
                values = []
                for row in pairs:
                    fork = row["fork"]
                    rule_choice = net.history_choice(rule, fork["gen"], fork["confirmed"], fork["possible"])
                    left, right = (row["arms"][c]["transition"][pat][mode][end]
                                   for c in (fork["choice"], rule_choice))
                    values.append((left, right))
                comparisons[f"{pat}/{rule}"] = compare(values)
        res[f"{mode}/{end}"] = dict(n_groups=len(groups), both_directions=found,
                                    both_directions_settled=opposite(settled),
                                    hidden_markers_both=hidden_both, pending_crc_both=uncertain,
                                    rules_vs_phase=comparisons)
    return res


def main():
    blocks = net.make_blocks()
    sources, natural_pairs = natural(blocks)
    pairs, skipped, flips = controlled(blocks)
    summary = dict(phase=net.phase_actions(), natural=natural_summary(sources),
                   controlled=causal_summary(pairs, flips), controlled_forks=len(pairs),
                   controlled_skipped=skipped, pending_experiments=len(flips),
                   natural_pairs=len(natural_pairs))
    DEST.mkdir(parents=True, exist_ok=True)
    with gzip.open(DEST/"paired.json.gz","wt",encoding="utf8") as stream:
        json.dump(dict(sources=sources, natural_forks=natural_pairs, controlled_forks=pairs,
                       pending_flips=flips), stream, separators=(",",":"), allow_nan=False)
    (DEST/"summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2,allow_nan=False),
                                     encoding="utf8")
    print(json.dumps({k:v for k,v in summary.items() if k not in ("natural","controlled")}))


if __name__ == "__main__":
    main()
