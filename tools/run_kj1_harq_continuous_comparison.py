"""Run the preregistered frozen-policy comparison and ordered common-suffix replays."""
import argparse
from collections import Counter
import csv
from fractions import Fraction
import gzip
from itertools import islice
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import replay_kj1_harq_last_slot as slot
from tools import run_kj1_event_harq_ppo as run

OUT = run.OUT.parent / 'kj1_harq_last_slot_continuous_v1_20261114'
PROTOCOL = 'afe80df8379113e568ae3c96c21c4be41e66efc6edfbd1263f2417fa3cb0a626'
ARMS = ('matched', 'individual', 'vq')
PAIRS = (('matched', 'individual'), ('matched', 'vq'), ('individual', 'vq'))
SEEDS = range(104000, 104024)


def gz(path):
    return gzip.open(path, 'wt', compresslevel=1, encoding='utf-8')


def nominate(view, batch, actor, first):
    menu = view['menu']
    assert first != run.p.STOP and first % 2 != menu[0] % 2
    ends = [slot.previous.finish(2 * batch + j) for j in range(4)]
    windows = {}
    for action in menu:
        ue = slot.grant_ue(action)
        if slot.is_retry(action):
            raw = view['ledger'][ue][5]
        else:
            _, lo, hi = view['fresh'][ue]
            raw = slot.previous.shares(lo, hi, ends)
        windows[action] = [Fraction(str(round(x, 14))) for x in raw]
    scenarios = {a: slot.scenario(a, menu, windows) for a in menu}
    scores = dict(zip([*menu, run.p.STOP], view['scores'][0]))
    assert actor == max(scores, key=lambda a: (scores[a], -a))
    choices = {'vq': actor}
    for method in ('individual', 'matched'):
        choices[method] = run.p.STOP if actor == run.p.STOP else max(
            menu, key=lambda a: (round(scenarios[a][method], 12), scores[a], -a))
    return dict(choices=choices, first=first, menu=menu, scores=scores, actions=scenarios,
                windows={a: list(map(float, w)) for a, w in windows.items()},
                fresh=view['fresh'], unresolved=view['unresolved'], ledger=view['ledger'],
                committed=view['commitments'])


class Controller:
    """Scoring wrapper. Observation, actor, actual commitment and HARQ remain upstream."""
    def __init__(self, model, rate, left, right=None, through=None):
        self.base = run.p.Policy(model, 'vq', rate, inspect=True)
        self.left, self.right, self.through = left, right, through
        self.steps, self.mixed = [], {}

    def choose(self, state):
        grant = self.base.choose(state)
        batch, micro, actor, _, _, digest = self.base.choices.pop()
        self.base.decisions.clear()
        view = self.base.changes.pop((batch, micro), None)
        actual = actor
        if micro == 1 and view is not None and slot.mixed_menu(view):
            assert self.steps[-1][:2] == [batch, 0] and len(state.issued) == 1
            data = nominate(view, batch, actor, self.steps[-1][2])
            method = self.right if self.through is not None and batch > self.through else self.left
            actual = data['choices'][method]
            self.mixed[str(batch)] = data
            if actual != actor:
                grant = next(g for g in state.legal_actions() if run.p.code(g) == actual)
        self.steps.append([batch, micro, actual, digest])
        return grant


def play(env, model, left, right=None, through=None):
    messages, radio, clock = env
    c = Controller(model, radio.first_failure, left, right, through)
    ep = run.p.Episode(run.rules.PROFILE, messages, c, clock, radio)
    while not ep.complete:
        ep.step()
    assert sum(a != run.p.STOP for _, _, a, _ in c.steps) == len(ep.grant_log)
    assert len({b for b, _, _, _ in c.steps}) == 205
    return run.rules.capture(ep, ep.result(), messages, c.base.mix_batches, c.mixed), c.steps, c.mixed


def models_and_inputs():
    receipt = json.loads((run.OUT / 'run.json').read_text('utf-8'))
    assert receipt['status'] == 'complete' and run.digest(OUT / 'PROTOCOL.md') == PROTOCOL
    source_files = [Path(run.__file__), Path(run.p.__file__), Path(run.p.ppo.__file__),
                    Path(run.p.harq.__file__), Path(run.rules.__file__), run.rules.OUT / 'source_counts.json']
    for f in source_files:
        assert run.digest(f) == receipt['code'][f.name]
    prior = json.loads((slot.OUT / 'run.json').read_text('utf-8'))
    assert prior['script'] == run.digest(Path(slot.__file__)) and prior['status'] == 'complete'
    models = {}
    files = [*source_files, Path(slot.__file__), Path(slot.previous.__file__), Path(__file__)]
    for rep in run.REPS:
        f = run.OUT / f'vq_{rep}.pt'
        assert receipt['frozen_before_evaluation'][f.name] == run.digest(f)
        net = run.p.ppo.GrantNet(run.p.RAW, run.p.VQ)
        net.load_state_dict(run.torch.load(f, map_location='cpu', weights_only=True))
        models[rep] = net.eval()
        files.append(f)
    return models, {str(f.relative_to(ROOT)): run.digest(f) for f in files}


def compatibility(models):
    # Historical positive used only for verification of unchanged action definitions.
    key = ['oai', 0, 93005, 137]
    env = run.source(key[2], tuple(key[:2]))
    arm, steps, mixed = play(env, models[137], 'vq')
    old, prev, _, _ = run.learn_trace(env, models[137], 'vq', inspect=True)
    assert steps == [[b, m, a, h] for b, m, a, _, _, h in prev]
    assert arm[1:3] == old[1:3] and arm[0]['costs'] == old[0]['costs']
    compared = 0
    for st, s in slot.previous.records(slot.OUT / 'cases.jsonl.gz'):
        if st == key:
            v = mixed[str(s['batch'])]
            assert v['choices'] == dict(vq=s['full'], matched=s['matched'], individual=s['individual'])
            assert all(v['actions'][a]['next_unavoidable_count'] == s['actions'][str(a)]['next_unavoidable_count']
                       for a in v['menu'])
            compared += 1
    assert compared == len(mixed) and mixed['168']['choices'] == dict(vq=3, individual=3, matched=17)
    return dict(source=key, matched_historical_menus=compared, original_grants=arm[0]['grants'])


def check_time(start):
    if time.monotonic() - start > 1200:
        raise TimeoutError('registered continuous and replay budget (1200 s)')


def continuous(out, models, start, counts, sink):
    with gz(out / 'continuous.jsonl.gz') as logs, gz(out / 'decisions.jsonl.gz') as decisions, gz(
            out / 'comparisons.jsonl.gz') as comparisons:
        for seed in SEEDS:
            for tag, lag in run.CASES:
                env = run.source(seed, (tag, lag))
                assert env[1].seed == seed + 100000
                for rep in run.REPS:
                    st = [tag, lag, seed, rep]
                    arms = {}
                    for method in ARMS:
                        check_time(start)
                        arm, steps, mixed = play(env, models[rep], method)
                        run.rules.record(logs, st, method, arm)
                        run.line(decisions, [st, method, steps, mixed])
                        arms[method] = arm
                        counts['continuous'] += 1
                    for left, right in PAIRS:
                        diff = run.rules.compare(arms[right], arms[left], sink, [*st, left, right, 'full', ''])
                        changes = run.grant_diffs(arms[right], arms[left])
                        run.line(comparisons, [st, left, right, diff, changes])
            print('continuous through', seed, 'episodes', counts['continuous'], flush=True)


def verify_prefix(a_steps, b_steps, a_arm, b_arm, b, before, after, first):
    i = next(i for i, s in enumerate(a_steps) if s[:2] == [b, 1])
    assert a_steps[:i] == b_steps[:i] and a_steps[i][3] == b_steps[i][3]
    assert a_steps[i][2] == after and b_steps[i][:3] == [b, 1, before]
    assert a_steps[i-1][:3] == [b, 0, first]
    def physical(arm):
        return {r[0]: list(r) for r in arm[2] if r[0]//2 <= b}
    p, q = physical(a_arm), physical(b_arm)
    focal = 2*b + before%2
    assert before%2 == after%2 and slot.action_code(p.pop(focal)) == after
    assert slot.action_code(q.pop(focal)) == before and p == q
    return a_steps[i][3]


def attribution(out, models, start, counts, sink):
    raw = slot.previous.records(out / 'continuous.jsonl.gz')
    decisions = slot.previous.records(out / 'decisions.jsonl.gz')
    with gz(out / 'branches.jsonl.gz') as branchlog, gz(out / 'attribution.jsonl.gz') as manifest:
        for chunk in iter(lambda: list(islice(raw, len(ARMS))), []):
            st = chunk[0][0]
            tag, lag, seed, rep = st
            arms, paths, contexts = {}, {}, {}
            for stamps, method, metrics, rows, journal in chunk:
                check_st, check_method, steps, mixed = next(decisions)
                assert check_st == stamps == st and method == check_method
                arms[method] = slot.original_arms((metrics, rows, journal))
                paths[method], contexts[method] = steps, mixed
            env = run.source(seed, (tag, lag))
            for left, right in PAIRS:
                prior_arm, prior_steps, previous_name = arms[right], paths[right], right
                switches = [(int(b), v) for b, v in contexts[left].items()
                            if v['choices'][left] != v['choices'][right]]
                if not switches:
                    assert arms[left][1:3] == arms[right][1:3] and paths[left] == paths[right]
                    assert arms[left][0]['costs'] == arms[right][0]['costs']
                for pos, (b, view) in enumerate(switches):
                    check_time(start)
                    if pos == len(switches) - 1:
                        new_arm, new_steps, name = arms[left], paths[left], left
                    else:
                        new_arm, new_steps, _ = play(env, models[rep], left, right, b)
                        name = f'{left}_{right}_through_{b}'
                        run.rules.record(branchlog, st, name, new_arm)
                        counts['interior'] += 1
                    picks = view['choices']
                    history = verify_prefix(new_steps, prior_steps, new_arm, prior_arm, b,
                                            picks[right], picks[left], view['first'])
                    ix = next(i for i, s in enumerate(new_steps) if s[:2] == [b, 1])
                    assert new_steps[:ix+1] == paths[left][:ix+1]
                    diff = run.rules.compare(prior_arm, new_arm, sink, [*st, left, right, 'switch', b])
                    run.line(manifest, [st, left, right, b, previous_name, name, history, picks, diff])
                    counts['switches'] += 1
                    prior_arm, prior_steps, previous_name = new_arm, new_steps, name
            if st[0:2] == list(run.CASES[-1]) and rep == run.REPS[-1]:
                print('attributed through', seed, dict(counts), flush=True)
    assert next(decisions, None) is None


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, default=OUT)
    out = ap.parse_args().out
    out.mkdir(exist_ok=True, parents=True)
    if any(f.name != 'PROTOCOL.md' for f in out.iterdir()):
        raise ValueError('use a fresh output directory')
    run.torch.set_num_threads(1)
    run.torch.set_num_interop_threads(1)
    run.torch.use_deterministic_algorithms(True)
    models, inputs = models_and_inputs()
    checks = compatibility(models)
    receipt = dict(protocol=PROTOCOL, frozen_inputs=inputs, compatibility=checks,
                   python=sys.version.split()[0], torch=str(run.torch.__version__), status='running')
    run.write(out/'run.json', receipt)
    counts = Counter()
    start = time.monotonic()
    try:
        with (out/'events.csv').open('w', newline='', encoding='utf-8') as stream:
            sink = csv.writer(stream)
            sink.writerow('condition lag_us seed rep left right stage batch ue seq born_us due_us effect baseline_exit_ns new_exit_ns baseline_attempts new_attempts'.split())
            continuous(out, models, start, counts, sink)
            receipt['continuous_seconds'] = time.monotonic()-start
            run.write(out/'run.json', receipt)
            attribution(out, models, start, counts, sink)
        check_time(start)
        assert counts['continuous'] == 576
        receipt['status'] = 'complete'
    except Exception as exc:
        receipt.update(status='incomplete', reason=repr(exc))
        raise
    finally:
        receipt.update(counts=counts, seconds=time.monotonic()-start)
        run.write(out/'run.json', receipt)


if __name__ == '__main__':
    main()
