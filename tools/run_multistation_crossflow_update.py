"""Registered adaptive risk discovery and cross-flow constrained PPO successor."""
import argparse
import copy
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from torch.nn.utils import parameters_to_vector, vector_to_parameters

from tools import run_multistation_risk_replay as previous

old, b, prev, endpoint = previous.old, previous.b, previous.prev, previous.endpoint
REPO = old.REPO
ROOT = REPO / 'r20_6g_tsn/artifacts/multistation_crossflow_update_v6_20261124'
BOX = REPO / 'tmp/multistation_crossflow_update_v6_20261124'
PREV = previous.ROOT
PREV_BOX = previous.BOX
save, load, HASH = old.save, old.load, old.HASH
SEEDS, RADIOS = (73, 137), (1811, 1812)
ARMS = ('adaptive_ppo', 'crossflow')
FULL_END = previous.FULL_END
UPDATES = 4
SCAN_END = 18000
SCAN_CUTOFF = 17999
ORDINARY = (0, 4480, 8960, 13440)
b.ROOT, b.BOX = ROOT, BOX
previous.ROOT, previous.BOX = ROOT, BOX


def remaining():
    r = load(ROOT / 'registration.json')
    return r['registered_epoch'] + r['wall_budget_seconds'] - time.time()


def verify(hashes=False):
    assert remaining() > 0, 'v6 four-hour scientific budget exhausted'
    if hashes:
        for p, h in load(ROOT / 'registration.json')['frozen'].items():
            assert HASH(Path(p)) == h, p


previous.verify = verify
run = previous.run


def parameters(net):
    return [p for p in net.parameters() if p.requires_grad]


def vector(net):
    return parameters_to_vector(parameters(net)).detach().clone()


def assign(net, x):
    with torch.no_grad():
        vector_to_parameters(x, parameters(net))


def project_halfspaces(delta, gradients, iterations=500):
    """Euclidean projection onto G delta <= 0, nonnegative dual CD."""
    delta = np.asarray(delta, np.float64)
    g = np.asarray(gradients, np.float64)
    if not len(g):
        return delta.copy(), dict(rows=0, rounds=0, max_violation=0., converged=True)
    norms = np.linalg.norm(g, axis=1)
    g = g[norms > 1e-12] / norms[norms > 1e-12, None]
    if not len(g):
        return delta.copy(), dict(rows=0, rounds=0, max_violation=0., converged=True)
    gram, rhs = g @ g.T, g @ delta
    dual = np.zeros(len(g))
    tol = 1e-8 * max(1., float(np.linalg.norm(delta)))
    for sweep in range(iterations):
        for i in range(len(g)):
            dual[i] = max(0., dual[i] + (rhs[i] - gram[i] @ dual) / gram[i, i])
        residual = rhs - gram @ dual
        if float(residual.max()) <= tol:
            break
    x = delta - g.T @ dual
    violation = float(np.max(g @ x))
    converged = violation <= tol * 1.01
    if not converged:
        x = np.zeros_like(delta)
    return x, dict(rows=len(g), rounds=sweep + 1, max_violation=violation,
                   converged=bool(converged), original_norm=float(np.linalg.norm(delta)),
                   projected_norm=float(np.linalg.norm(x)), originally_conflicting=int((rhs > tol).sum()))


def project_proposal(net, parent, data, advantages, counts, seed):
    proposed = vector(net)
    assign(net, parent)
    flows = np.flatnonzero(counts > 0)
    n = len(data['action'])
    size = min(4096, n, max(1, 4 * n // max(1, len(flows))))
    rng = np.random.default_rng(seed)
    ix = torch.from_numpy(np.sort(rng.choice(n, size=size, replace=False)))
    x = b.slice_data(data, ix)
    adv = torch.from_numpy(advantages[ix.numpy()][:, 1 + flows].copy())
    adv = (adv - adv.mean(0)) / adv.std(0, unbiased=False).clamp_min(1e-6)
    lp, _, _ = b.probability(net, x)
    anchor = lp.detach().clone()
    grads = []
    for j in range(len(flows)):
        cost = (lp * adv[:, j]).mean()
        g = torch.autograd.grad(cost, parameters(net), retain_graph=j + 1 < len(flows), allow_unused=True)
        grads.append(torch.cat([(z if z is not None else torch.zeros_like(p)).reshape(-1)
                                for z, p in zip(g, parameters(net))]).detach().numpy())
    projected, report = project_halfspaces((proposed - parent).numpy(), grads)
    projected = torch.from_numpy(projected).to(parent)
    trials = []
    chosen = 0.
    for alpha in (1., .5, .25, .125):
        assign(net, parent + alpha * projected)
        with torch.no_grad():
            new, _, _ = b.probability(net, x)
            ratio = (new - anchor).clamp(-30, 30).exp()
            change = ((ratio - 1.)[:, None] * adv).mean(0)
            divergence = float(((new - anchor).square() / 2).mean())
            peak = float(change.max()) if len(flows) else 0.
        trials.append(dict(alpha=alpha, max_surrogate_increase=peak, log_ratio_square=divergence))
        if peak <= 1e-6 and divergence <= .03 and torch.isfinite(new).all():
            chosen = alpha
            break
    if chosen == 0:
        assign(net, parent)
    report.update(flows=flows.tolist(), sample_size=size, gradient_records=size * len(flows),
                  screening_records=size * len(trials), trials=trials, accepted_alpha=chosen,
                  parameter_change_norm=float((vector(net) - parent).norm()))
    return report


def scan_summary(meta):
    """Post-rollout training labels only; never appended to an online view."""
    out, radio = Path(meta['out']), meta['seed']
    a = endpoint.ends(out)
    eligible = (a['born'] >= .5e9) & (a['due'] < SCAN_CUTOFF * 1e9)
    protected = prev.protected_for(a, radio)
    bad = eligible & protected & ~endpoint.timely(a)
    failures = [dict(id=int(z['id']), flow=int(z['flow']), born_ns=int(z['born']), due_ns=int(z['due'])) for z in a[bad]]
    g = endpoint.binary(out, 'widths.bin', endpoint.WIRE)
    m = g['batch'].astype(np.int64) * 5000000 < SCAN_CUTOFF * 1e9
    return dict(radio=radio, failures=failures, flow_misses=np.bincount(a['flow'][bad], minlength=50).tolist(),
                generated=int(eligible.sum()), area=int(g['width'][m].astype(np.int64).sum() * 12),
                grants=int(m.sum()), out=str(out))


def acceptance(parent, candidate):
    details = []
    for radio in RADIOS:
        p, c = parent[str(radio)], candidate[str(radio)]
        pi, ci = {x['id'] for x in p['failures']}, {x['id'] for x in c['failures']}
        details.append(dict(radio=radio, newly_harmed=sorted(ci - pi), repaired=sorted(pi - ci),
                            area_delta=c['area'] - p['area'], parent_misses=len(pi), candidate_misses=len(ci)))
    no_harm = all(not x['newly_harmed'] for x in details)
    repaired = any(x['repaired'] for x in details)
    area_better = all(x['area_delta'] <= 0 for x in details) and any(x['area_delta'] < 0 for x in details)
    return dict(accept=no_harm and (repaired or area_better), no_new_identity_harmed=no_harm,
                repaired_any=repaired, area_better=area_better, details=details)


def window_start(born):
    return max(0, int(born // 120000000000) * 120 - 1)


def choose_windows(update, bank, usage):
    selected = [ORDINARY[update - 1]]
    reasons = [dict(start=selected[0], reason='fixed ordinary')]
    # Fair rotation across affected flows; feedback order is algorithmic.
    candidates = {}
    for r in bank:
        start = window_start(r['born_ns'])
        if start + 121 > SCAN_END:
            continue
        candidates.setdefault(int(r['flow']), []).append((r.get('priority', 2), usage.get(start, 0), start, r['id']))
    queues = {f: sorted(set(v)) for f, v in candidates.items()}
    flows = sorted(queues)
    if flows:
        k = (update - 1) % len(flows)
        flows = flows[k:] + flows[:k]
    for tier in (0, 1, 2):
        active = {f: [x for x in queues[f] if x[0] == tier] for f in flows}
        while len(selected) < 4 and any(active.values()):
            for flow in flows:
                if len(selected) == 4:
                    break
                while active[flow]:
                    priority, used, start, identity = active[flow].pop(0)
                    if all(abs(start - s) >= 121 for s in selected):
                        selected.append(start)
                        reasons.append(dict(start=start, reason='observed risk', flow=flow, id=identity,
                                            priority=priority, previous_uses=used))
                        break
    for start in (1120 * i for i in range(16)):
        if len(selected) == 4:
            break
        if all(abs(start - s) >= 121 for s in selected):
            selected.append(start)
            reasons.append(dict(start=start, reason='ordinary fill'))
    assert len(selected) == 4 and max(selected) + 121 <= SCAN_END
    for s in selected:
        usage[s] = usage.get(s, 0) + 1
    return sorted(selected), reasons


def tests():
    x, p = project_halfspaces(np.array([1., -1.]), np.array([[1., 0.], [0., -1.]]))
    np.testing.assert_allclose(x, [0, 0], atol=1e-7)
    x, p = project_halfspaces(np.array([1., 2.]), np.array([[-1., 0.]]))
    np.testing.assert_allclose(x, [1., 2.])
    x, p = project_halfspaces(np.array([2., 1.]), np.array([[1., 0.], [-1., 1.]]))
    assert max(np.array([[1., 0.], [-1., 1.]]) @ x) <= 1e-7
    parent = {str(r): dict(failures=[dict(id=1)], area=10) for r in RADIOS}
    good = {str(r): dict(failures=[], area=11) for r in RADIOS}
    bad = {str(r): dict(failures=[dict(id=2)], area=1) for r in RADIOS}
    assert acceptance(parent, good)['accept'] and not acceptance(parent, bad)['accept']
    assert not acceptance(parent, parent)['accept']
    bank = [dict(id=70, flow=6, born_ns=600e9, priority=0)]
    windows, why = choose_windows(1, bank, {})
    assert window_start(600e9) in windows
    net = old.Net(True)
    net.load_state_dict(torch.load(ROOT / 'init_73/bc.pt', weights_only=True))
    for p in net.value.parameters():
        p.requires_grad_(False)
    critic = prev.Critic(net)
    before = prev.previous.fingerprint(net)
    fake = dict(raw=torch.randn(2, 35, 45), extra=torch.randn(2, 35, 12))
    opt = torch.optim.Adam(critic.parameters(), lr=.001)
    opt.zero_grad(); critic(fake).square().mean().backward(); opt.step()
    assert before == prev.previous.fingerprint(net)
    # Exercise the real actor/width graph on archived public observations only.
    data, _ = b.records(PREV_BOX / 'runs/transparency_new/1811/output')
    data = b.slice_data(data, torch.arange(min(64, len(data['action']))))
    parent = vector(net)
    gen = torch.Generator().manual_seed(604)
    assign(net, parent + torch.randn(parent.shape, generator=gen) * 1e-5)
    adv = np.random.default_rng(604).normal(size=(len(data['action']), 51)).astype(np.float32)
    check = project_proposal(net, parent, data, adv, np.ones(50), 604)
    assert torch.isfinite(vector(net)).all()
    if check['accepted_alpha']:
        assert check['trials'][-1]['max_surrogate_increase'] <= 1e-6
    save(ROOT / 'preflight.json', dict(complete=True, projection_sign=True, conflicting_constraints=True,
         identity_no_compensation=True, unchanged_rejected=True, adaptive_risk_windows=True,
         critic_actor_separated=True, real_actor_projection=check, no_business_run=True))


def prepare():
    ROOT.mkdir(parents=True, exist_ok=True)
    BOX.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(PREV_BOX / 'ResourceRL.exe', BOX / 'ResourceRL.exe')
    assert HASH(BOX / 'ResourceRL.exe') == load(PREV / 'build.json')['executable_sha256']
    initial = {}
    jobs = load(PREV / 'full_jobs.json')
    for seed in SEEDS:
        folder = ROOT / f'init_{seed}'
        folder.mkdir(exist_ok=True)
        for name in ('bc.pt', 'bc.bin'):
            shutil.copyfile(PREV / f'init_{seed}' / name, folder / name)
        h = HASH(folder / 'bc.bin')
        initial[str(seed)] = {}
        for radio in RADIOS:
            job = next(x for x in jobs if x.get('model_sha256') == h and x['seed'] == radio)
            initial[str(seed)][str(radio)] = scan_summary(job)
    save(ROOT / 'initial_scans.json', initial)
    tests()


def register():
    assert not (ROOT / 'registration.json').exists()
    assert load(ROOT / 'preflight.json')['complete']
    frozen = load(PREV / 'registration.json')['frozen'].copy()
    files = [ROOT / 'PROTOCOL.md', ROOT / 'initial_scans.json', ROOT / 'preflight.json',
             Path(__file__), Path(__file__).with_name('audit_multistation_crossflow_update.py'),
             BOX / 'ResourceRL.exe', PREV / 'closeout.json', PREV / 'full_jobs.json']
    files += [ROOT / f'init_{s}' / n for s in SEEDS for n in ('bc.pt', 'bc.bin')]
    for path, h in frozen.items():
        assert HASH(Path(path)) == h, path
    frozen.update({str(p): HASH(p) for p in files})
    save(ROOT / 'registration.json', dict(registered_epoch=time.time(), wall_budget_seconds=14400,
        frozen=frozen, arms=ARMS, seeds=SEEDS, radios=RADIOS, updates=UPDATES,
        max_logical_windows=128, max_training_prefix=32, max_candidate_scan=32, max_new_full=8,
        max_transparency=2, final_update=4, data_role='examined development source; no independent confirmation'))
    snap = ROOT / 'sources'; snap.mkdir(exist_ok=True)
    for p in files:
        if p.suffix in ('.py', '.md'):
            shutil.copyfile(p, snap / p.name)


def transparency():
    model = ROOT / 'init_73/bc.bin'
    a, ma = run('transparent_no_log', 1811, 5, model)
    z, mz = run('transparent_logged', 1811, 5, model, windows=[(1, 4)], log=True)
    names = ('receipts.bin', 'widths.bin', 'costs.csv', 'radio_costs.csv', 'flows.csv')
    assert all(HASH(a / n) == HASH(z / n) for n in names)
    b.compact(z)
    save(ROOT / 'logging_transparency.json', dict(passed=True, jobs=[ma, mz]))


def train(seed, arm):
    verify(True)
    torch.manual_seed(seed)
    folder = ROOT / f'{seed}_{arm}'; folder.mkdir(exist_ok=False)
    net = old.Net(True)
    net.load_state_dict(torch.load(ROOT / f'init_{seed}/bc.pt', weights_only=True))
    for p in net.value.parameters():
        p.requires_grad_(False)
    critic = prev.Critic(net)
    cop = torch.optim.Adam(critic.parameters(), lr=.001)
    opt = torch.optim.Adam(parameters(net), lr=.0003)
    old.export(net, folder / 'u00.bin'); torch.save(net.state_dict(), folder / 'u00.pt')
    current_scan = load(ROOT / 'initial_scans.json')[str(seed)]
    bank = [dict(x, priority=1) for s in current_scan.values() for x in s['failures']]
    historical = {x['id']: x for x in bank}
    usage, logs = {}, []
    accepted_count = 0
    for u in range(1, UPDATES + 1):
        verify(); began = time.time()
        windows, reasons = choose_windows(u, bank, usage)
        save(folder / f'u{u:02d}_windows.json', dict(starts=windows, reasons=reasons,
             available_risk_ids=sorted(historical), chosen_before_collection=True))
        model = folder / 'rollout.bin'; old.export(net, model)
        parts, ds, rs, runs = [], [], [], []
        counts = np.zeros(50, np.int64); misses = counts.copy()
        for radio in RADIOS:
            out, m = run(f'{folder.name}_u{u:02d}_train_{radio}', radio, max(windows) + 121, model,
                         [(s, s + 121) for s in windows], True, True, rng=seed + 100 * u + radio)
            whole, dwhole = b.records(out)
            cached = b.read_binary(out / 'rl_rewards.bin', b.REW), endpoint.ends(out)
            for lo in windows:
                ix = np.flatnonzero((dwhole['cut'] >= lo * 1e9) & (dwhole['cut'] < (lo + 121) * 1e9))
                data = b.slice_data(whole, torch.from_numpy(ix)); d = dwhole[ix].copy()
                r, c, f, ids = previous.labels(out, d, lo, lo + 120, radio, lo + 121, cached)
                with torch.no_grad():
                    lp, _, _ = b.probability(net, b.slice_data(data, torch.arange(min(256, len(d)))))
                err = float(np.max(abs(lp.numpy() - d['logp'][:len(lp)])))
                assert err < 2e-5, err
                runs.append(dict(**m, window_start=lo, window_end=lo + 120, flow_generated=c.tolist(),
                     flow_misses=f.tolist(), failed_ids=ids, logged_decisions=len(d), probability_max_error=err))
                counts += c; misses += f; parts.append(data); ds.append(d); rs.append(r)
            b.compact(out)
        data = {k: torch.cat([x[k] for x in parts]) for k in parts[0]}
        target = torch.from_numpy(np.concatenate([prev.returns_and_advantages(d, r) for d, r in zip(ds, rs)]))
        parent, parent_state = vector(net), copy.deepcopy(net.state_dict())
        opt_state = copy.deepcopy(opt.state_dict())
        before = prev.previous.fingerprint(net)
        fit = prev.fit_critic(critic, cop, data, target, seed + u * 10007)
        assert before == prev.previous.fingerprint(net)
        values = prev.infer(critic, data)
        advantages = []; at = 0
        for d, r in zip(ds, rs):
            advantages.append(prev.returns_and_advantages(d, r, values[at:at + len(d)])); at += len(d)
        adv = np.concatenate(advantages); d = np.concatenate(ds)
        objective = prev.choose_objective('flow_rectify', counts, misses, 100.)
        actor = prev.actor_update(net, opt, data, d, adv, seed + u * 20011, objective)
        old.export(net, folder / f'raw_u{u:02d}.bin')
        projection = None
        if arm == 'crossflow':
            projection = project_proposal(net, parent, data, adv, counts, seed + u * 30011)
        proposal = folder / f'proposal_u{u:02d}.bin'
        old.export(net, proposal); torch.save(net.state_dict(), folder / f'proposal_u{u:02d}.pt')
        scans, scan_runs = {}, []
        for radio in RADIOS:
            out, m = run(f'{folder.name}_u{u:02d}_scan_{radio}', radio, SCAN_END, proposal)
            scans[str(radio)] = scan_summary(m); scan_runs.append(m)
        judgment = acceptance(current_scan, scans)
        changed = bool(torch.any(vector(net) != parent))
        accepted = changed and (arm == 'adaptive_ppo' or judgment['accept'])
        parent_ids = {x['id'] for s in current_scan.values() for x in s['failures']}
        candidate_ids = {x['id'] for s in scans.values() for x in s['failures']}
        new_ids = candidate_ids - parent_ids
        for s in scans.values():
            for x in s['failures']:
                historical[x['id']] = dict(x, priority=0 if x['id'] in new_ids else 1)
        if accepted:
            current_scan = scans; accepted_count += 1
        else:
            net.load_state_dict(parent_state); opt.load_state_dict(opt_state)
        current_ids = {x['id'] for s in current_scan.values() for x in s['failures']}
        bank = [dict(x, priority=0 if identity in new_ids else 1 if identity in current_ids else 2)
                for identity, x in historical.items()]
        info = dict(update=u, windows=windows, decisions=len(d), flow_generated=counts.tolist(),
             flow_misses=misses.tolist(), protected_misses=int(misses.sum()), runs=runs, scan_runs=scan_runs,
             learning=dict(critic=fit, actor=actor, objective=objective, projection=projection),
             candidate_scan=scans, accepted_scan=current_scan, guard=judgment, accepted=accepted,
             candidate_parameter_changed=changed, accepted_count=accepted_count,
             newly_observed_ids=sorted(new_ids), historical_ids=sorted(historical), seconds=time.time() - began)
        logs.append(info); save(folder / 'training.json', logs)
        old.export(net, folder / f'u{u:02d}.bin'); torch.save(net.state_dict(), folder / f'u{u:02d}.pt')
        torch.save(critic.state_dict(), folder / f'critic_u{u:02d}.pt')
        print(f'{folder.name} update {u}: sampled_loss={misses.sum()} accepted={accepted} new_risks={len(new_ids)}', flush=True)
    save(folder / 'completed.json', dict(complete=True, updates=UPDATES, accepted_count=accepted_count,
         final_model=str(folder / 'u04.bin'), differs_from_bc=HASH(folder / 'u04.bin') != HASH(folder / 'u00.bin')))


def pipeline():
    verify(True); transparency()
    def worker(job):
        seed, arm = job
        log = ROOT / f'{seed}_{arm}_worker.log'
        with log.open('w', encoding='utf-8') as stream:
            p = subprocess.Popen([sys.executable, '-B', '-m', 'tools.run_multistation_crossflow_update',
                 'train', '--seed', str(seed), '--arm', arm], cwd=REPO, stdout=stream, stderr=subprocess.STDOUT)
            print(f'train {seed}_{arm} pid={p.pid}', flush=True)
            try:
                p.wait(timeout=max(1, remaining()))
            except subprocess.TimeoutExpired:
                p.terminate(); p.wait(); raise TimeoutError(f'{seed}_{arm}')
        if p.returncode:
            raise RuntimeError(log.read_text(encoding='utf-8')[-4000:])
        return dict(seed=seed, arm=arm, complete=True)
    finished = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        for m in pool.map(worker, [(s, a) for s in SEEDS for a in ARMS]):
            finished.append(m); save(ROOT / 'training_completion.json', finished)
    from tools import audit_multistation_crossflow_update as audit
    audit.full(); audit.training(); audit.closeout()


if __name__ == '__main__':
    torch.set_num_threads(2); torch.set_num_interop_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['prepare', 'register', 'pipeline', 'train'])
    parser.add_argument('--seed', type=int); parser.add_argument('--arm', choices=ARMS)
    args = parser.parse_args()
    if args.stage == 'train':
        train(args.seed, args.arm)
    else:
        globals()[args.stage]()
