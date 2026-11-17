"""Trace every rule-delivered, PPO-never-transmitted event to its last legal first grant."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
from pathlib import Path
import time

import torch

from tools import eval_kj1_hidden_age as frozen

age, trial, base = frozen.age, frozen.trial, frozen.base
policy, air = age.policy, base.AIR
OUT = age.OUT.with_name("industrial_first_tx_opportunity_20261117")
MODELS = {}


def setup():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    for rep in trial.REPS:
        net = trial.Net()
        net.load_state_dict(torch.load(age.OUT / f"vq_{rep}.pt", weights_only=True))
        MODELS[rep] = net.eval()


def dump(path, records):
    with gzip.open(path, "wt", encoding="utf8", compresslevel=2) as stream:
        for r in records:
            stream.write(json.dumps(r, separators=(",", ":")) + "\n")


def archive(seed):
    rows = {}
    with gzip.open(age.OUT / f"business_{seed}.jsonl.gz", "rt", encoding="utf8") as stream:
        for line in stream:
            # Read only the two registered arms.
            if '"new_vq"' not in line[:100] and '"deadline"' not in line[:100]:
                continue
            (s, lag, rep, arm), block, metrics, _ = json.loads(line)
            assert s == seed and (arm == "new_vq" or rep == 0)
            rows[lag, rep] = block, metrics
    assert len(rows) == 10
    return rows


class Public(age.LoggedPublic):
    def observe(self, tick, records):
        records = list(records)
        if not hasattr(self, "sr_read"):
            self.sr_read = {}
        for ready, (kind, data) in records:
            if kind == "sr":
                self.sr_read[data[0]] = (ready, tick)
        super().observe(tick, records)


class Episode(age.Episode):
    state_type = Public


def chosen_kind(g, h):
    if g is None:
        return "stop"
    if g.ue < 12:
        return "required_state" if g.ue in h.required else "optional_state"
    return "regrant" if g.retry else "fresh_event"


def fresh_slots(menu, ue):
    return {g.slot % 2: policy.action_id(g) for g in menu if g and g.ue == ue and not g.retry}


def timing(batch, off, ue, before, successes):
    start = batch * 5000 + 4000 + 500 * off
    ready = (start + 1000) * air.US
    slot = 2 * batch + off
    earlier = [u for u, s in before if s == slot and u < ue]
    # Two configured states per slot are guaranteed at the nominal source times.
    # Event and state queues are separate under gates. In the open FIFO smaller
    # UE numbers enter first on the same readiness timestamp.
    clk = ready
    opened = ready
    if batch < air.SOURCE_END // 5000:
        opened += 2 * 1360
    for u in sorted(earlier):
        if u < 12:
            opened += 1360
        elif (u, slot) in successes:
            clk = air.wire_finish(clk, False)
            opened += 2160
    end = air.wire_finish(clk, False)
    # Public conservative bound at the prefix: every already granted smaller
    # event at that slot succeeds. Future unissued optional events are excluded.
    upper = ready
    for u in earlier:
        if u >= 12:
            upper = air.wire_finish(upper, False)
    return start, end, air.wire_finish(upper, False), opened + 2160


class Census(trial.Actor):
    def __init__(self, rep, targets, block):
        super().__init__(MODELS[rep], vq=True)
        self.by_batch = defaultdict(list)
        self.targets = targets
        self.successes = {(r[1], r[0]) for r in block["attempts"] if r[7]}
        self.before = []
        for row in targets.values():
            for b in range(max(0, row["born"] // 5000 - 1), row["due"] // 5000 + 1):
                self.by_batch[b].append(row)

    def choose(self, st):
        self.st = st
        return super().choose(st)

    def emit(self, b, m, a, menu, n):
        if m == 0:
            self.before = []
        selected = menu[a]
        if self.by_batch.get(b):
            st = self.st
            physical = st.legal_actions()
            protected = self.history.menu(st)[0].values()
            for row in self.by_batch[b]:
                u = row["key"][-2]
                req = st.pending.get(u)
                fresh = fresh_slots(menu.values(), u)
                raw = fresh_slots(physical, u)
                contract = fresh_slots(protected, u)
                gate, opened = [], []
                for off in (0, 1):
                    start, end, upper, open_end = timing(b, off, u, self.before, self.successes)
                    if not row["born"] <= start < row["due"]:
                        continue
                    if req and "first_pending" not in row:
                        row["first_pending"] = [b, m, st.tick // air.US, req.first_us, req.low_us, req.high_us]
                    if off in fresh and open_end <= row["due"] * air.US:
                        opened.append(off)
                    if end > row["due"] * air.US:
                        continue
                    row["stages"]["calendar"] = True
                    if req:
                        row["stages"]["pending"] = True
                    if off in raw:
                        row["stages"]["physical"] = True
                    if off in contract:
                        row["stages"]["protected"] = True
                        if off not in fresh:
                            floor = self.book.floor(self.book.states)
                            detail = [b, m, off, *self.balance(), floor]
                            row.setdefault("first_quota_block",detail)
                            row["last_quota_block"] = detail
                    if off in fresh:
                        gate.append([off, fresh[off], end, upper])
                if opened:
                    row["open_last"] = [b, m, opened]
                if gate:
                    off, alternative, end, upper = min(gate, key=lambda v: (
                        selected is not None and v[0] != selected.slot % 2, v[0]))
                    row["n_opportunities"] += 1
                    other = st.pending.get(selected.ue) if selected and not selected.retry else None
                    row["last"] = dict(pos=[b, m], action=a, kind=chosen_kind(selected, self.history),
                        recipient=None if selected is None else [selected.ue, selected.slot],
                        recipient_request=None if other is None else [other.first_us,other.low_us,other.high_us],
                        alternative=alternative, slot=2*b+off, options=gate,
                        end_ns=end, robust=upper <= row["due"]*air.US, tick_us=st.tick//air.US,
                        cutoff_us=st.tick//air.US-st.clock.freeze_us, request=[req.first_us,req.low_us,req.high_us],
                        next_earliest_ns=air.wire_finish((b+2)*air.CYCLE,False),
                        debt={str(k):v for k,v in self.history.debt.items()}, required=sorted(self.history.required),
                        inflight=sorted(st.committed), balance=self.balance(), prefix=st.history_digest.hex(),
                        menu=sorted(menu), before=list(self.before))
        if selected:
            self.before.append((selected.ue, selected.slot))
        return super().emit(b, m, a, menu, n)


def census(job):
    seed, parent_digest, deadline = job
    path = age.OUT / f"business_{seed}.jsonl.gz"
    assert base.checksum(path) == parent_digest
    data = archive(seed)
    out = []
    for lag in base.CLOCKS:
        rule = data[lag, 0][0]
        rule_tx = defaultdict(list)
        for slot, ue, _, _, _, rnd, seq, ok in rule["attempts"]:
            if seq is not None:
                rule_tx[ue, seq].append([slot, rnd, ok])
        for rep in trial.REPS:
            assert time.time() < deadline
            fact, metrics = data[lag, rep]
            assert [r[:4] for r in rule["messages"]] == [r[:4] for r in fact["messages"]]
            sent = {(r[1], r[6]) for r in fact["attempts"] if r[6] is not None}
            targets = {}
            for rr, fr in zip(rule["messages"][1200:],fact["messages"][1200:]):
                ue, seq, born, due = rr[:4]
                if rr[5] and (ue, seq) not in sent:
                    assert fr[4] is None and not fr[5]
                    targets[ue, seq] = dict(key=[seed,lag,rep,ue,seq], born=born, due=due,
                        rule_tx=rule_tx[ue,seq], rule_end_ns=rr[4], stages={}, sr=[], n_opportunities=0)
            assert len(targets) <= metrics["missed_unsent"]
            src = base.inputs(seed,lag)
            ctrl = Census(rep, targets, fact)
            ep = Episode(base.PROFILE, src[0], ctrl, src[1], src[2])
            while not ep.complete:
                ep.step()
            rebuilt = base.capture(ep,ep.result(),ctrl)
            assert trial.trace_hash(rebuilt) == trial.trace_hash(fact)
            for b, heads in enumerate(ep.runtime.sr_heads):
                sample_ns = b*air.CYCLE + 4500*air.US
                for ue, msg in heads.items():
                    row = targets.get((ue,msg.seq))
                    if row:
                        ready,tick = ep.public.sr_read[sample_ns]
                        assert ready == sample_ns+air.SLOT and ready < tick-src[1].freeze_us*air.US
                        row["sr"].append([sample_ns//air.US,ready//air.US,tick//air.US])
            for row in targets.values():
                last = row.get("last")
                if last:
                    row["class"] = last["kind"]
                else:
                    row["class"] = next(name for stage,name in (
                        ("calendar","no_radio_calendar"),("pending","no_timely_pending"),
                        ("physical","no_timely_physical"),("protected","blocked_by_protection"),
                        ("budget","blocked_by_quota")) if not row["stages"].get(stage))
                out.append(row)
    return out


class Override(trial.Actor):
    def __init__(self, case):
        super().__init__(MODELS[case["key"][2]],vq=True)
        self.intervention = case
        self.fired = 0

    def choose(self, st):
        self.st = st
        return super().choose(st)

    def emit(self, b, m, a, menu, n):
        c = self.intervention["last"]
        if [b,m] == c["pos"]:
            assert self.st.history_digest.hex() == c["prefix"] and self.balance() == c["balance"]
            assert sorted(menu) == c["menu"] and a == c["action"]
            assert chosen_kind(menu[a],self.history) == "optional_state"
            a = c["alternative"]
            assert (menu[a].ue,menu[a].slot,menu[a].retry) == (self.intervention["key"][-2],c["slot"],False)
            self.fired += 1
        return super().emit(b,m,a,menu,n)


def branches(job):
    seed, cases, deadline = job
    data = archive(seed)
    records, blocks = [], []
    for case in cases:
        assert time.time() < deadline
        _,lag,rep,ue,seq = case["key"]
        fact,old_met = data[lag,rep]
        ctrl = Override(case)
        block,_,met,_ = trial.execute(seed,lag,ctrl)
        assert ctrl.fired == 1 and met["fixed"] == old_met["fixed"] == 800
        c = case["last"]
        pos = next(i for i,r in enumerate(fact["decisions"]) if r[:2] == c["pos"])
        assert block["decisions"][:pos] == fact["decisions"][:pos]
        assert block["decisions"][pos][2] == c["alternative"]
        changes = defaultdict(list)
        for a,b in zip(fact["messages"],block["messages"]):
            assert a[:4] == b[:4]
            if a[5] != b[5]:
                changes[("event" if a[0]>=12 else "state") + ("_saved" if b[5] else "_lost")].append(a[:2])
            if a[:2] == [ue,seq]:
                target_after = b
        tx = [r for r in block["attempts"] if r[1]==ue and r[6]==seq]
        assert tx[0][0] == c["slot"] and tx[0][5] == 1 and not tx[0][2]
        delta = {k:met[k]-old_met[k] for k in ("on","actual","locked","grants","flex","fixed","empty","tb_retry")}
        for k,p in (("on","event"),("flex","state")):
            assert delta[k] == len(changes[p+"_saved"]) - len(changes[p+"_lost"])
        records.append(dict(key=case["key"],pos=c["pos"],branch_trace=trial.trace_hash(block),
                            policy_trace=trial.trace_hash(fact),target_after=target_after,
                            target_tx=tx,delta=delta,changes=dict(changes)))
        blocks.append([case["key"],block])
    dump(OUT/f"branches_{seed}.jsonl.gz",blocks)
    return records


def choose_cases(rows):
    groups = {lag:sorted([r for r in rows if r["key"][1]==lag and r["class"]=="optional_state"],
                         key=lambda r:trial.trace_hash(r["key"])) for lag in base.CLOCKS}
    first = [r for g in groups.values() for r in g[:64]]
    tail = [r for g in groups.values() for r in g[64:]]
    return first + tail[:128-len(first)]


def main():
    reg = OUT/"receipt.json"
    assert not reg.exists(), "separate a new audit version before rerunning"
    ev = age.read(age.OUT/"evaluation.json")
    tr = age.read(age.OUT/"training.json")
    assert ev["status"] == tr["status"] == "complete"
    assert ev["training"] == base.checksum(age.OUT/"training.json")
    for arm in tr["arms"]:
        if arm["arm"] == "vq":
            assert arm["model"] == base.checksum(age.OUT/f"vq_{arm['rep']}.pt")
    now = time.time()
    deadline = now+1080
    with ProcessPoolExecutor(max_workers=4,initializer=setup) as pool:
        jobs = [(s["seed"],s["file"],deadline) for s in ev["sources"]]
        assert [s for s,_,_ in jobs] == list(age.NEW)
        rows = [r for group in pool.map(census,jobs) for r in group]
        assert len({tuple(r["key"]) for r in rows}) == len(rows)
        cases = choose_cases(rows)
        keys = {tuple(r["key"]) for r in cases}
        for r in rows:
            r["selected"] = tuple(r["key"]) in keys
        dump(OUT/"census.jsonl.gz",rows)
        print("census",len(rows),Counter(r["class"] for r in rows),"selected",len(cases),flush=True)
        jobs = [(s,[r for r in cases if r["key"][0]==s],deadline) for s in age.NEW]
        results = [r for group in pool.map(branches,[j for j in jobs if j[1]]) for r in group]
        assert len(results)==len(keys) and {tuple(r["key"]) for r in results}==keys
        dump(OUT/"changes.jsonl.gz",results)
    paths = [OUT/"PROTOCOL.md",OUT/"census.jsonl.gz",OUT/"changes.jsonl.gz",*sorted(OUT.glob("branches_*.jsonl.gz"))]
    base.save(reg,dict(status="complete",seconds=time.time()-now,trajectories=len(jobs)*8,
        n_targets=len(rows),n_branches=len(results),code=base.checksum(Path(__file__)),
        parent=base.checksum(age.OUT/"evaluation.json"),files={p.name:base.checksum(p) for p in paths}))
    print("complete",len(results),flush=True)


if __name__ == "__main__":
    main()
