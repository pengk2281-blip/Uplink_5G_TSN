"""Replay archived actions only. Shadow plans and private labels never select grants."""
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from tools.run_kj1_industrial_autonomous_ppo import ART, REPLICAS, load_models, sha, write_json
from r20_6g_tsn.research import kj1_industrial_autonomous_ppo_v1 as p
from r20_6g_tsn.research.kj1_industrial_rules_v1 import two_batch_plan


def reconstructed(raw, state, menu):
    # Decode only the stored float features used by BC. The clock phase is fixed.
    t = state.tick // p.air.CYCLE * 5000
    def timestamp(x):
        return t - round(float(x) * 40000)
    pending, last = {}, {}
    for u in p.air.EVENT_UES:
        row = raw[2 * (u - 12)]
        if row[4]:
            pending[u] = p.air.Request(*(timestamp(row[i]) for i in (7, 8, 9)))
        if row[10]:
            last[u] = timestamp(row[11])
    assert pending == state.pending and last == state.last_rx
    public = SimpleNamespace(profile=p.PROFILE, tick=state.tick, pending=pending,
                             last_rx=last, legal_actions=lambda: tuple(menu.values()))
    return tuple(map(p.action_id, two_batch_plan(public, service_ties=True)))


class Archived:
    def __init__(self, batches, predictions=None):
        self.steps = dict(batches)
        self.prev = -1
        self.info = {}
        self.predictions = predictions

    def choose(self, state):
        b = state.tick // p.air.CYCLE
        menu = {p.action_id(g): g for g in state.legal_actions()}
        if b != self.prev:
            self.prev, self.micro = b, 0
            raw, q, mask = p.observation(state, menu)
            plan = tuple(map(p.action_id, two_batch_plan(state, service_ties=True)))
            assert plan == reconstructed(raw, state, menu)
            self.info[b] = dict(plan=plan, picks=[], actions=[], requests=dict(state.pending))
        a, bits, _ = self.steps[b][self.micro]
        assert bits == (1 << p.STOP) + sum(1 << i for i in menu)
        self.micro += 1
        if self.predictions is not None and menu:
            raw, q, mask = p.observation(state, menu)
            with torch.inference_mode():
                x = torch.from_numpy(raw[None])
                z = torch.from_numpy(np.zeros_like(q)[None])
                mask_tensor = torch.from_numpy(mask[None])
                for rep, (model, counts) in self.predictions.items():
                    scores, _ = model(x, z, mask_tensor)
                    pred = int(scores.argmax())
                    counts['choice'] += 1
                    counts['wrong'] += pred != a
                    if a == p.STOP:
                        counts['teacher_stop'] += 1
                        counts['missed_stop'] += pred != a
                    if pred != a and a != p.STOP and pred != p.STOP:
                        counts['other_ue'] += pred//2 != a//2
                        counts['same_ue_other_position'] += pred//2 == a//2
        if a != p.STOP:
            self.info[b]['actions'].append(a)
            self.info[b]['picks'].append((a, tuple(menu)))
        return menu.get(a)


def review(d, predictions):
    ctrl = Archived(d['batches'], predictions)
    messages = p.source(d['seed'])
    ep = p.Episode(p.PROFILE, messages, ctrl, p.CLOCK)
    while not ep.complete:
        ep.step()
    journal = ep.result()
    assert sorted([m.ue,m.seq,m.born,m.due,ep.runtime.sent.get(m),ep.runtime.decoded.get(m),
                   end,ep.runtime.egress.always_open.get(m),ok] for m,(end,ok) in journal.items()) == d['messages']
    sent = ep.runtime.sent
    physical = {(m.ue,s):m for m,s in sent.items()}
    sources = defaultdict(list)
    for m in messages:
        sources[m.ue].append(m)
    counts = Counter()
    empties = []
    first = None
    replacement = None
    for b, rec in ctrl.info.items():
        plan, acts = rec['plan'], rec['actions']
        if d['arm'] == 'rule':
            assert tuple(acts) == plan
        if set(plan) != set(acts):
            counts['physical_plan_disagree'] += 1
            if first is None:
                first = [b, plan, acts]
            counts['grant_count_disagree'] += len(plan) != len(acts)
            counts['ue_set_disagree'] += {a//2 for a in plan} != {a//2 for a in acts}
        for a, menu in rec['picks']:
            ue, pos = 12+a//2, a%2
            slot = 2*b+pos
            tx = b*5000 + 4000 + pos*500
            finish = p.air.wire_finish((b+1)*p.air.CYCLE + pos*p.air.SLOT,False)
            head = ep.runtime.sr_heads[b-2][ue]
            old = rec['requests'][ue]
            assert old.low_us <= head.born <= old.high_us
            msg = physical.get((ue,slot))
            impossible = (old.high_us+20000)*1000 < finish
            if impossible:
                unassigned = [i for i in menu if i%2==pos and i//2 not in {x//2 for x in acts}
                              and (rec['requests'][12+i//2].low_us+20000)*1000 >= finish]
                if unassigned and replacement is None:
                    replacement = b,a,min(unassigned)
                counts['grant_to_known_late_head'] += 1
                counts['known_late_grant_timely_successor'] += msg is not None and journal[msg][1]
            else:
                counts['grant_to_possibly_timely_head'] += 1
            if msg is not None:
                counts['served_successor'] += msg != head
                continue
            assert head.due <= tx and head not in sent
            alternative = []
            for action in menu:
                if action%2 != pos or action == a:
                    continue
                alt_ue = 12+action//2
                # The menu excludes any UE already granted earlier in this batch.
                # At this isolated slot hold the earlier batches fixed.
                for m in sources[alt_ue]:
                    if m.born <= tx < m.due and (m not in sent or sent[m]//2 >= b) and finish <= m.due*1000:
                        alternative.append(action)
            teacher = next((i for i in plan if i%2==pos),None)
            compatible = [i for i in alternative if i in plan]
            alt_public = []
            for i in alternative:
                req = rec['requests'][12+i//2]
                if (req.low_us+20000)*1000 >= finish:
                    alt_public.append(i)
            unused = [i for i in alt_public if i//2 not in {x//2 for x in acts}]
            counts.update(dict(empty=1, expired_at_freeze=head.due<=b*5000,
                               certain_old_expired=old.high_us+20000<=tx,
                               certain_old_late=(old.high_us+20000)*1000<finish,
                               any_timely_alt=bool(alternative), teacher_timely_alt=bool(compatible),
                               known_timely_ue_left_out=bool(unused),
                               guaranteed_timely_alt=bool(alt_public), teacher_same=teacher==a,
                               teacher_vacant=teacher is None))
            empties.append(dict(batch=b,action=a,head=[head.ue,head.seq,head.born,head.due],
                                bounds=[old.low_us,old.high_us],tx_us=tx,teacher=teacher,
                                left_out=[[i,rec['requests'][12+i//2].low_us,rec['requests'][12+i//2].high_us]
                                          for i in unused],
                                timely_alternatives=alternative,public_certain_alternatives=alt_public))
    assert counts['empty'] == d['metrics']['resource']['empty_dg']
    return counts,first,empties,replacement


def single_replacement(seed, model, d, replacement):
    # First eligible discrepancy per archived BC trajectory, before inspecting
    # the alternative endpoint. Both tests for selection use public bounds.
    if replacement is not None:
        b,a,alt = replacement
        acts = {i:[s[0] for s in steps] for i,steps in d['batches']}
        k = acts[b].index(a)
        ctrl = p.Controller(model, override=(b,k,alt))
        ep,journal = p.rollout(p.source(seed),ctrl)
        prefix = [x.action for x in ctrl.decisions if (x.batch,x.micro)<(b,k)]
        assert prefix == [act for batch, steps in acts.items() for micro, act in enumerate(steps)
                          if (batch,micro)<(b,k)]
        assert next(x.action for x in ctrl.decisions if (x.batch,x.micro)==(b,k))==alt
        original = {(r[0],r[1]) for r in d['messages'] if r[0]>=12 and r[-1]}
        changed = {(m.ue,m.seq) for m,(_,ok) in journal.items() if not m.periodic and ok}
        return dict(batch=b,micro=k,old=a,new=alt,saved=sorted(changed-original),
                    lost=sorted(original-changed),grants_delta=len(ep.grant_log)-d['metrics']['grants'])


def main():
    torch.set_num_threads(1)
    run = json.loads((ART/'run.json').read_text())
    for name,digest in {**run['frozen_before_evaluation'],'heldout_traces.jsonl.gz':run['outputs_sha256']['heldout_traces.jsonl.gz']}.items():
        assert sha(ART/name)==digest
    predictions = {r:(load_models(ART,r)['bc'],Counter()) for r in REPLICAS}
    totals = defaultdict(Counter)
    details = {}
    with gzip.open(ART/'heldout_traces.jsonl.gz','rt') as f:
        for ln in f:
            d=json.loads(ln)
            if d['arm']=='masked':
                continue
            k=f"{d['replica']}/{d['arm']}"
            stats,first,empty,replace=review(d,predictions if d['arm']=='rule' else None)
            totals[k].update(stats)
            details[f"{d['seed']}/{k}"]=dict(first_mismatch=first,empty=empty)
            if d['arm']=='bc':
                details[f"{d['seed']}/{k}"]['replacement']=single_replacement(
                    d['seed'],predictions[d['replica']][0],d,replace)
    out=dict(same_teacher_state={r:c for r,(_,c) in predictions.items()},totals=totals,trajectories=details)
    write_json(ART/'clone_diagnostic.json',out)
    print(json.dumps({k:v for k,v in out.items() if k!='trajectories'}))


if __name__=='__main__':
    main()
