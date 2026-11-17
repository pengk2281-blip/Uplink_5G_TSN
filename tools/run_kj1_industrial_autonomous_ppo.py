"""Run the preregistered industrial freeze_500 development comparison."""
import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
import copy
import csv
import gzip
import hashlib
import json
from pathlib import Path
import platform
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from r20_6g_tsn.research import kj1_industrial_autonomous_ppo_v1 as p


ART = ROOT / "r20_6g_tsn/artifacts/kj1_industrial_autonomous_ppo_v1_20261114"
PROTOCOL = "7738f4aa0a7463b310f5947221d7aaffdf91e80256ac2857383677c755bb1383"
DEMOS = tuple(range(1000, 1016))
TRAIN = tuple(range(2000, 2032))
EVAL = tuple(range(4000, 4012))
REPLICAS = (73, 137)
MODELS = ("rule", "bc", "no_vq", "vq", "masked")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    temporary = path.with_suffix(".part")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def check_time(start):
    if time.monotonic() - start > 1200:
        raise TimeoutError("registered 20-minute compute budget")


def fit(out, start):
    demo = []
    for seed in DEMOS:
        check_time(start)
        ctrl = p.Controller()
        p.rollout(p.source(seed), ctrl)
        demo.extend(ctrl.decisions)
    print(f"Finished {len(DEMOS)} demonstration sources, {len(demo)} decisions", flush=True)
    logs = {}
    for rep in REPLICAS:
        torch.manual_seed(rep)
        bc = p.GrantNet()
        stats = p.clone_teacher(bc, demo, torch.Generator().manual_seed(rep))
        torch.save(bc.state_dict(), out / f"bc_{rep}.pt")
        with torch.no_grad():
            if torch.count_nonzero(bc.queues.weight).item() != 0:
                raise ValueError("cloned policy did not start at shared zero queue weights")
            audit = [row for row in demo if row.mask.sum() > 1][:256]
            x, q, m, _ = p.packed(audit, True)
            if not all(torch.equal(a, b) for a, b in zip(bc(x, q, m), bc(x, q * 0, m))):
                raise ValueError("initial actor/critic parity")
        logs[str(rep)] = {"bc": stats}
        for name in ("no_vq", "vq"):
            use_queues = name == "vq"
            model = copy.deepcopy(bc)
            optimizer = torch.optim.Adam(model.parameters(), lr=.0003)
            rng = torch.Generator().manual_seed(rep + 1)
            updates = []
            for offset in range(0, len(TRAIN), 2):
                episodes, timely = [], []
                for seed in TRAIN[offset:offset + 2]:
                    check_time(start)
                    ctrl = p.Controller(model, queues=use_queues, stochastic=True, replica=rep, seed=seed)
                    _, journal = p.rollout(p.source(seed), ctrl)
                    timely.append(sum(ok for msg, (_, ok) in journal.items() if not msg.periodic))
                    episodes.append((ctrl.decisions, journal))
                step = p.update(model, optimizer, episodes, use_queues, rng)
                updates.append(dict(step, sources=TRAIN[offset:offset + 2], timely=timely))
            if use_queues != bool(torch.count_nonzero(model.queues.weight).item()):
                raise ValueError("unexpected VQ branch optimization")
            torch.save(model.state_dict(), out / f"{name}_{rep}.pt")
            logs[str(rep)][name] = updates
            print(f"Finished training replica {rep}, {name} ({len(updates)} updates)", flush=True)
        write_json(out / "training.json", logs)
    return logs


def load_models(out, rep):
    models = {}
    for name in ("bc", "no_vq", "vq"):
        model = p.GrantNet()
        model.load_state_dict(torch.load(out / f"{name}_{rep}.pt", weights_only=True))
        model.eval()
        models[name] = model
    return models


def trace(messages, ctrl):
    ep, journal = p.rollout(messages, ctrl)
    return capture(ep, journal, ctrl)


def capture(ep, journal, ctrl):
    histories = defaultdict(list)
    direct = {}
    cutoffs = []
    for d in ctrl.decisions:
        code = int(sum(1 << int(i) for i in np.flatnonzero(d.mask)))
        histories[d.batch].append((d.action, code, d.masked_pick))
        if d.masked_pick is not None and d.masked_pick != d.action:
            def detail(i):
                return list(map(float, d.queues[i]))
            direct[d.batch, d.micro] = (d.action, d.masked_pick, detail(d.action), detail(d.masked_pick))
        if d.micro == 0:
            cutoffs.append([d.batch, int(round(d.raw[p.STOP, 21] * 4)),
                            int(round(d.raw[p.STOP, 22] * 6))])
    # Message evidence fields: slot, decoded ns, gated ns, always-open ns, timely.
    msgs = {m: (ep.runtime.sent.get(m), ep.runtime.decoded.get(m), end,
                ep.runtime.egress.always_open.get(m), bool(ok)) for m, (end, ok) in journal.items()}
    good = {m for m, v in msgs.items() if not m.periodic and v[4]}
    by_status = [sum(v[4] for m, v in msgs.items() if m.ue == u) for u in range(12)]
    res = {k: ep.runtime.resource[k] for k in (
        "cg_reserved_prb_symbols", "cg_actual_prb_symbols", "dg_reserved_prb_symbols",
        "dg_actual_prb_symbols", "pdcch_reserved_cce", "dci_cce", "sr_reserved_prb_symbols",
        "positive_sr", "empty_dg")}
    grants = len(ep.grant_log)
    if res["dci_cce"] != 4 * grants or res["dg_reserved_prb_symbols"] != 180 * grants:
        raise ValueError("dynamic resource reconciliation")
    if res["dg_actual_prb_symbols"] != 180 * (grants - res["empty_dg"]):
        raise ValueError("unreconciled used slots")
    if any(sum(m.ue == u for m in msgs) != 100 for u in range(12)):
        raise ValueError("periodic denominator changed")
    max_consecutive = []
    for u in range(12):
        consecutive = longest = 0
        for m in sorted(m for m in msgs if m.ue == u):
            consecutive = 0 if msgs[m][4] else consecutive + 1
            longest = max(longest, consecutive)
        max_consecutive.append(longest)
    metrics = dict(events=sum(not m.periodic for m in msgs), timely=len(good),
                   status=by_status, longest_status_miss=max_consecutive, grants=grants,
                   resource=res, max_sr=ep.runtime.max_run, mask_flips=len(direct),
                   decisions=len(ctrl.decisions), contested=sum(int(d.mask.sum() > 1) for d in ctrl.decisions),
                   event_inflight_batches=sum(bool(n) for _, n, _ in cutoffs),
                   inflight_and_multiple_UE=sum(n > 0 and len({i // 2 for i in range(p.STOP)
                       if histories[b][0][1] & (1 << i)}) >= 2 for b, n, _ in cutoffs),
                   gate_crossed=sum(v[4] != (v[3] is not None and v[3] <= m.due * p.air.US)
                                    for m, v in msgs.items() if not m.periodic))
    return dict(histories=dict(histories), direct=direct, msgs=msgs, good=good, metrics=metrics, cutoffs=cutoffs)


def csv_sink(stack, path, columns):
    writer = csv.writer(stack.enter_context(path.open("w", newline="", encoding="utf-8")))
    writer.writerow(columns.split())
    return writer


def export(raw, seed, rep, name, replay):
    payload = dict(seed=seed, replica=rep, arm=name, metrics=replay["metrics"],
                   batches=[[b, steps] for b, steps in replay["histories"].items()],
                   inflight=replay["cutoffs"],
                   messages=[[m.ue, m.seq, m.born, m.due, *data] for m, data in sorted(replay["msgs"].items())])
    raw.write(json.dumps(payload, separators=(",", ":")) + "\n")


def event_diffs(vq, other, prefix, output):
    if vq["msgs"].keys() != other["msgs"].keys():
        raise ValueError("unpaired message set")
    saved = sorted(vq["good"] - other["good"])
    lost = sorted(other["good"] - vq["good"])
    for sign, group in ((1, saved), (-1, lost)):
        for m in group:
            v, o = vq["msgs"][m], other["msgs"][m]
            output.writerow([*prefix, sign, m.ue, m.seq, m.born, m.due,
                             o[0], v[0], o[1], v[1], o[2], v[2]])
    if len(saved) - len(lost) != vq["metrics"]["timely"] - other["metrics"]["timely"]:
        raise ValueError("message reconciliation")
    return len(saved), len(lost)


def choices(history):
    return [a for a, _, _ in history if a != p.STOP]


def batch_diffs(vq, other, prefix, writer):
    count = Counter(physical=0, order_only=0)
    for b, row in vq["histories"].items():
        actual = choices(row)
        reference = choices(other["histories"][b])
        if actual == reference:
            continue
        kind = "physical" if set(actual) != set(reference) else "order_only"
        count[kind] += 1
        writer.writerow([*prefix, b, b * 5000, kind, *(" ".join(map(str, v)) for v in (
            reference, actual, sorted(set(reference) - set(actual)), sorted(set(actual) - set(reference))))])
    return dict(count)


def check_prefix(original, branch, b, micro, replacement):
    hist = original["histories"]
    alt = branch["histories"]
    for t in range(b):
        if [(a, m) for a, m, _ in hist[t]] != [(a, m) for a, m, _ in alt[t]]:
            raise ValueError("counterfactual changed the past")
    for k in range(micro):
        if hist[b][k][:2] != alt[b][k][:2]:
            raise ValueError("counterfactual changed same-batch prefix")
    if alt[b][micro][0] != replacement or alt[b][micro][1] != hist[b][micro][1]:
        raise ValueError("counterfactual did not intervene on exact menu")


def evaluate(out, start):
    models = {rep: load_models(out, rep) for rep in REPLICAS}
    records, pairs, interventions = {}, {}, {}
    with ExitStack() as stack:
        raw = stack.enter_context(gzip.open(out / "heldout_traces.jsonl.gz", "wt", encoding="utf-8", compresslevel=4))
        head = "seed replica other intervention_batch intervention_micro sign ue seq born_us due_us other_slot vq_slot other_radio_ns vq_radio_ns other_exit_ns vq_exit_ns"
        diffs = csv_sink(stack, out / "event_differences.csv", head)
        local = csv_sink(stack, out / "intervention_events.csv", head)
        grants = csv_sink(stack, out / "grant_differences.csv",
                          "seed replica other batch freeze_us type other_order vq_order removed added")
        flips = csv_sink(stack, out / "same_state_changes.csv",
                         "seed replica batch micro freeze_us legal_mask vq_action masked_action vq_features masked_action_features replayed saved lost delta_grants previous_event_inflight")
        for seed in EVAL:
            check_time(start)
            messages = p.source(seed)
            rule = trace(messages, p.Controller())
            export(raw, seed, 0, "rule", rule)
            records[str(seed)] = {"rule": rule["metrics"]}
            for rep in REPLICAS:
                arms = {"rule": rule}
                stored = {}
                for name in MODELS[1:]:
                    model = models[rep]["vq" if name == "masked" else name]
                    ctrl = p.Controller(model, queues=name == "vq", inspect=name == "vq")
                    replay = trace(messages, ctrl)
                    arms[name] = replay
                    stored[name] = replay["metrics"]
                    export(raw, seed, rep, name, replay)
                records[str(seed)][str(rep)] = stored
                vq = arms["vq"]
                key = f"{seed}/{rep}"
                pairs[key] = {}
                for name in ("rule", "bc", "no_vq", "masked"):
                    saved, lost = event_diffs(vq, arms[name], [seed, rep, name, "", ""], diffs)
                    changed = batch_diffs(vq, arms[name], [seed, rep, name], grants)
                    pairs[key][name] = dict(saved=saved, lost=lost, **changed)
                trials = []
                for i, ((b, micro), (a, alt, feat, alt_feat)) in enumerate(vq["direct"].items()):
                    saved = lost = cost = ""
                    if i < 8:
                        check_time(start)
                        branch = trace(messages, p.Controller(models[rep]["vq"], queues=True, override=(b, micro, alt)))
                        check_prefix(vq, branch, b, micro, alt)
                        saved, lost = event_diffs(vq, branch, [seed, rep, "one_action", b, micro], local)
                        cost = vq["metrics"]["grants"] - branch["metrics"]["grants"]
                        trials.append(dict(batch=b, micro=micro, saved=saved, lost=lost,
                                           grants_delta=cost, branch_status=branch["metrics"]["status"],
                                           branch_resource=branch["metrics"]["resource"]))
                    flips.writerow([seed, rep, b, micro, b * 5000, vq["histories"][b][micro][1],
                                    a, alt, json.dumps(feat), json.dumps(alt_feat), int(i < 8),
                                    saved, lost, cost, vq["cutoffs"][b][1]])
                interventions[key] = trials
            print(f"Closed held-out source {seed}, elapsed {time.monotonic() - start:.1f}s", flush=True)
    check_time(start)
    return dict(by_source=records, pairs=pairs, single_interventions=interventions)


def summarize(results):
    stats = {}
    records = results["by_source"]
    draws = np.random.default_rng(3401).integers(0, len(EVAL), (10000, len(EVAL)))
    for other in ("rule", "bc", "no_vq", "masked"):
        paired = []
        totals = {}
        for seed in EVAL:
            rec = records[str(seed)]
            diff = []
            for rep in REPLICAS:
                v = rec[str(rep)]["vq"]["timely"]
                o = (rec["rule"] if other == "rule" else rec[str(rep)][other])["timely"]
                diff.append(v - o)
            paired.append(diff)
        for j, rep in enumerate(REPLICAS):
            counts = [row[j] for row in paired]
            totals[str(rep)] = sum(counts)
        means = np.mean(paired, axis=1)
        dist = means[draws].mean(1)
        stats[other] = dict(per_replica_net=totals, paired_mean=float(means.mean()),
                            ci95=np.quantile(dist, [.025, .975]).tolist(),
                            source_w_t_l=[int((means > 0).sum()), int((means == 0).sum()), int((means < 0).sum())])
    results["summary"] = stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ART)
    parser.add_argument("--resume-evaluation", action="store_true",
                        help="resume a stopped evidence export using the original frozen checkpoints")
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    if (out / "run.json").exists() and not args.resume_evaluation:
        parser.error("existing recorded run; choose a new output directory for an independent reproduction")
    if sha(ART / "PROTOCOL.md") != PROTOCOL or len(set(DEMOS + TRAIN + EVAL)) != 60:
        raise ValueError("registration or partition changed")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    code = [ROOT / "tools/run_kj1_industrial_autonomous_ppo.py", Path(p.__file__)]
    code.extend(Path(p.__file__).parent / f"kj1_industrial_{name}_v1.py"
                for name in ("cross_batch", "mixed", "flow_profile", "rules"))
    start = time.monotonic()
    manifest = dict(status="running", protocol_sha256=PROTOCOL, code_sha256={f.name: sha(f) for f in code},
                    demo=DEMOS, training=TRAIN, evaluation=EVAL, replicas=REPLICAS,
                    python=platform.python_version(), numpy=np.__version__, torch=torch.__version__,
                    torch_threads=1)
    if args.resume_evaluation:
        old = json.loads((out / "run.json").read_text(encoding="utf-8"))
        weights = {f.name: sha(f) for f in sorted(out.glob("*.pt"))}
        if (old["status"] != "stopped" or old["protocol_sha256"] != PROTOCOL or
                len(weights) != 6 or weights != old["frozen_before_evaluation"] or
                old["code_sha256"][Path(p.__file__).name] != sha(Path(p.__file__))):
            raise ValueError("cannot resume mismatched frozen comparison")
        for f in code[1:]:
            if old["code_sha256"][f.name] != sha(f):
                raise ValueError("physical or policy code changed after freezing")
        manifest["prior_attempt"] = old
        manifest["frozen_before_evaluation"] = weights
        start -= old["elapsed_s"]
    write_json(out / "run.json", manifest)
    try:
        if not args.resume_evaluation:
            fit(out, start)
            manifest["frozen_before_evaluation"] = {f.name: sha(f) for f in sorted(out.glob("*.pt"))}
            write_json(out / "run.json", manifest)
        results = evaluate(out, start)
        summarize(results)
        write_json(out / "results.json", results)
        manifest["status"] = "complete"
        manifest["outputs_sha256"] = {f.name: sha(f) for f in out.iterdir()
                                      if f.suffix in (".csv", ".gz") or f.name in ("training.json", "results.json")}
    except Exception as error:
        manifest["status"] = "stopped"
        manifest["error"] = repr(error)
        raise
    finally:
        manifest["elapsed_s"] = round(time.monotonic() - start, 3)
        write_json(out / "run.json", manifest)


if __name__ == "__main__":
    main()
