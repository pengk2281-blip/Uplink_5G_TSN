"""Check paid resources, second-grant choices, and the frozen reference's logged public menus."""

import csv
import gzip
import json
import struct
from collections import Counter, defaultdict
from pathlib import Path


ART = Path(__file__).resolve().parents[1] / "r20_6g_tsn" / "artifacts"
OUT = ART / "vibration_service_interval_v1"
PRIOR = ART / "vibration_press_late_v1"
ROW = struct.Struct("<q7h")
STAGES = ("startup", "discovery", "validation", "drain")


def csv_rows(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path,"rt",encoding="utf-8-sig",newline="") as f:
        yield from csv.DictReader(f)


def reference(seed):
    sample = [r for r in csv_rows(PRIOR / "public_controls.csv") if int(r["seed"]) == seed]
    pool_at = {int(r["cut_ns"]): r for r in sample}
    old = defaultdict(dict)
    for r in csv_rows(PRIOR / str(seed) / "five_public.csv.gz"):
        cut, gw = int(r["cut_ns"]), int(r["gateway"])
        if cut in pool_at and gw < 9:
            old[cut][gw] = r
    want = {}
    for cut, record in pool_at.items():
        incumbent = int(record["incumbent"])
        pool = [int(gw) for gw in record["eligible_presses"].split()]
        if pool == [incumbent]:
            continue
        obs = old[cut]
        def key(gw):
            r = obs[gw]
            return (-int(r["press_short_recognized"]), int(int(r["pending_count"]) > 0), int(r["last_issue_start_ns"]))
        winner = min(pool, key=lambda gw:(key(gw), gw != incumbent, gw))
        mask = lambda members: sum(1 << g for g in members)
        assert all(int(obs[g]["eligible"]) for g in pool)
        want[cut] = (incumbent, mask(pool), mask(g for g in pool if int(obs[g]["press_short_recognized"])),
                     mask(g for g in pool if int(obs[g]["pending_count"])), mask(g for g in pool if key(g) == key(winner)), winner)
    return want


def check(seed, arm, end_ns, reference_rows):
    base = OUT / str(seed) / arm
    phases = list(csv_rows(base / "interval_phases.csv"))
    assert tuple(p["phase"] for p in phases) == STAGES
    total = json.loads((base / "costs.json").read_text(encoding="utf-8"))
    for name in phases[0].keys() & total.keys():
        assert sum(int(p[name]) for p in phases) == total[name], name
    hits = Counter()
    changed = Counter()
    matched = 0
    previous = -1
    with gzip.open(base / "interval_menus.bin.gz","rb") as f:
        while block := f.read(65536 * ROW.size):
            for cut, first, incumbent, pool, short, pending, ties, proposed in ROW.iter_unpack(block):
                assert previous < cut and not pool & (1 << first)
                previous = cut
                assert pool and pool & ~511 == 0 and pool & short == short and pool & pending == pending
                top = short or pool
                top = (top & ~pending) or top
                assert ties and ties & top == ties
                winner = incumbent if ties & (1 << incumbent) else (ties & -ties).bit_length() - 1
                assert winner == proposed
                phase = STAGES[sum(cut >= t for t in (500_000_000,44_341_000_000_000,end_ns))]
                hits[phase] += 1
                changed[phase] += proposed != incumbent
                if arm == "calendar" and cut in reference_rows:
                    assert (incumbent, pool, short, pending, ties, proposed) == reference_rows[cut]
                    matched += 1
    assert matched == (len(reference_rows) if arm == "calendar" else 0)
    for phase in phases:
        name = phase["phase"]
        assert hits[name] == int(phase["choice_positions"])
        assert changed[name] == int(phase["proposals"])
        assert int(phase["applied"]) == (changed[name] if arm == "last_issue" else 0)
    return {"nontrivial_menus": sum(hits.values()), "shadow_changes": sum(changed.values()),
            "matched_prior_public_menus":matched, "cost_fields_reconciled":sorted(phases[0].keys() & total.keys())}


def main():
    inp = json.loads((OUT/"inputs.json").read_text(encoding="utf-8"))
    results = {}
    for seed in (1811,1812):
        ref = reference(seed)
        results[seed] = {a:check(seed,a,inp["source_end_exclusive_ns"],ref) for a in ("calendar","last_issue")}
    (OUT/"policy_validation.json").write_text(json.dumps(results,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(results))


if __name__ == "__main__":
    main()
