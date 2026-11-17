"""Read saved results and capacity matrix; no executor, policy or DP imports."""
import hashlib
import json
from collections import Counter, defaultdict
from fractions import Fraction as F
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "r20_6g_tsn"
OUT = BASE / "artifacts/thesis_business_gap_readonly_20261016"
SETTINGS = BASE / "configs/stage8c3c.json"
PROFILE = BASE / "configs/study_profile.json"
RECORDS = BASE / "artifacts/g8_thesis_representation_p1_eval_complete_v1/records.json"
MATRIX = BASE / "artifacts/g8_three_arm_mvp_capacity_v2/matching.npz"


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def main():
    settings = load(SETTINGS)
    params = {k: v["value"] for k, v in load(PROFILE)["parameters"].items()}
    ticks = params["timebase_ticks_per_ms"]

    def ms(key):
        original = params[key]
        value = F.from_float(original) * ticks if isinstance(original, float) else F(str(original)) * ticks
        rounded = round(value)
        if isinstance(original, float):
            assert float(F(rounded, ticks)) == original
        else:
            assert value == rounded
        return rounded

    entries = [r for r in load(RECORDS) if r["job"].startswith("validation/")]
    assert len(entries) == 1216 and len({r["job"] for r in entries}) == 1216
    traces, sources, groups = {}, [], defaultdict(list)
    common_packet_metadata = None
    for r in entries:
        path = ROOT / r["source"]
        raw = path.read_bytes()
        d = json.loads(raw)
        assert d["job"] == r["job"] and d["full_FLUSH"] and d["decisions"] == 128
        parts = r["job"].split("/")
        if len(parts) == 3:
            method, seed, mode, index, repeat = parts[1], None, "greedy", int(parts[2]), 0
        else:
            method, seed, mode, index, repeat = parts[2], int(parts[1]), parts[3], int(parts[4]), int(parts[5])
        pp = {p["packet_id"]: p for p in d["packet_outcomes"]}
        assert len(pp) == len(d["packet_outcomes"]) == d["metrics"]["generated"] == 104
        metadata = sorted((p["packet_id"], p["flow"], p["generation"], p["deadline"]) for p in pp.values())
        if common_packet_metadata is None:
            common_packet_metadata = metadata
        assert metadata == common_packet_metadata
        good = sum(p["on_time"] for p in pp.values())
        assert good == d["metrics"]["on_time"]
        h = d["metrics"]["accounting_tick"]
        flow = {}
        for f in d["metrics"]["flows"]:
            fid = f["flow"]
            ps = [p for p in pp.values() if p["flow"] == fid]
            n, m = len(ps), sum(not p["on_time"] for p in ps)
            assert (n, m) == (f["N"], f["M"])
            c = settings["contracts"][f["traffic_class"]]
            avg = F(m, n)
            tm = F(f["U_ticks"], h) if f["traffic_class"] == "A" else None
            assert abs(float(avg) - f["miss_rate"]) < 1e-12
            assert tm is None or abs(float(tm) - f["time_ratio"]) < 1e-12
            flow[fid] = dict(N=n, M=m, U=f["U_ticks"], miss_rate=float(avg),
                             time_ratio=None if tm is None else float(tm),
                             average_failed=avg > F(c["epsilon"]),
                             time_failed=tm is not None and tm > F(c["eta_time"]))
        if method == "recent":
            assert all(r["legal"][r["actions"].index(r["action"])] for r in d["public_rule_audit"])
            violations = 0
        else:
            violations = d["input_checks"]["H_priority_violations"]
        row = dict(job=r["job"], method=method, seed=seed, mode=mode, index=index, repeat=repeat,
                   packets=pp, good=good, attempts=d["metrics"]["attempts"], flows=flow,
                   executed_actions=tuple(a['action'] for a in d['actions']),
                   H_violations=violations, late=d["metrics"]["late"], overflow=d["metrics"]["cqf_overflow"],
                   good_minus_q_attempts=float(F(good)-F(9, 10)*d["metrics"]["attempts"]))
        assert len(row['executed_actions'])==128 and sum(a!='idle' for a in row['executed_actions'])==row['attempts']
        traces[method, seed, mode, index, repeat] = row
        groups[method, seed, mode].append(row)
        sources.append(dict(path=path.relative_to(ROOT).as_posix(), sha256=hashlib.sha256(raw).hexdigest()))
    assert not any(r["late"] or r["overflow"] for r in traces.values())

    def compare(rows, refs):
        outcomes = Counter()
        rescue = lost = 0
        changes = Counter()
        net_values = []
        for row, ref in zip(rows, refs):
            assert row["index"] == ref["index"] and row["packets"].keys() == ref["packets"].keys()
            plus = [p for pid, p in row["packets"].items() if p["on_time"] and not ref["packets"][pid]["on_time"]]
            minus = [p for pid, p in row["packets"].items() if not p["on_time"] and ref["packets"][pid]["on_time"]]
            net = len(plus) - len(minus)
            assert net == row["good"] - ref["good"]
            outcomes["net_positive" if net > 0 else "net_negative" if net < 0 else "net_zero"] += 1
            if net == 0 and plus:
                outcomes["net_zero_with_changed_packets"] += 1
            if net == 0 and any(row["flows"][i]["M"] != ref["flows"][i]["M"] for i in row["flows"]):
                outcomes["net_zero_with_changed_flow_misses"] += 1
            rescue += len(plus)
            lost += len(minus)
            net_values.append(net)
            for p in plus:
                changes[p["flow"]] += 1
            for p in minus:
                changes[p["flow"]] -= 1
        net_sum = rescue-lost
        loo = [(net_sum-n)/(len(net_values)-1) for n in net_values] if len(net_values)>1 else []
        return dict(paths=len(rows), outcome_counts=dict(outcomes), rescued=rescue, lost=lost, net=net_sum,
                    net_per_flow=dict(changes), delta_Ps_pp=100*net_sum/(104*len(rows)),
                    one_for_one_turnover_pairs=min(rescue, lost),
                    leave_one_path_mean_net_min=min(loo) if loo else None,
                    leave_one_path_mean_net_max=max(loo) if loo else None)

    result_groups = []
    for (method, seed, mode), rows in sorted(groups.items(), key=lambda x: str(x[0])):
        rows.sort(key=lambda r: (r["index"], r["repeat"]))
        assert {r["index"] for r in rows} == set(range(32))
        n = len(rows)
        contracts = {}
        for fid in rows[0]["flows"]:
            fs = [r["flows"][fid] for r in rows]
            contracts[fid] = dict(N=fs[0]["N"], mean_M=sum(f["M"] for f in fs)/n,
                                  mean_miss_pct=100*sum(f["miss_rate"] for f in fs)/n,
                                  mean_time_pct=None if fs[0]["time_ratio"] is None else 100*sum(f["time_ratio"] for f in fs)/n,
                                  average_violation_paths=sum(f["average_failed"] for f in fs),
                                  time_violation_paths=sum(f["time_failed"] for f in fs),
                                  any_violation_paths=sum(f["average_failed"] or f["time_failed"] for f in fs))
        ref_rows = [traces["recent", None, "greedy", r["index"], 0] for r in rows]
        strict_h = [r for r in rows if r["H_violations"] == 0]
        assert all(r["attempts"] == traces["recent",None,"greedy",r["index"],0]["attempts"] for r in strict_h)
        result_groups.append(dict(method=method,seed=seed,mode=mode,paths=n,realizations=32,
                                  repeats_per_realization=n//32,
                                  mean_Ps_pct=100*sum(r["good"] for r in rows)/(104*n),
                                  mean_good=sum(r["good"] for r in rows)/n,
                                  mean_attempts=sum(r["attempts"] for r in rows)/n,
                                  H_violation_paths=sum(r["H_violations"]>0 for r in rows),
                                  H_violation_decisions=sum(r["H_violations"] for r in rows),
                                  all_flow_contracts_satisfied_paths=sum(all(not f["average_failed"] and not f["time_failed"] for f in r["flows"].values()) for r in rows),
                                  contracts=contracts,vs_recent=compare(rows,ref_rows)))

    arm_pairs=[]
    for seed in (42,43,44):
        for ref in ("A0","S","C"):
            v=[traces["V",seed,"greedy",i,0] for i in range(32)]
            rr=[traces[ref,seed,"greedy",i,0] for i in range(32)]
            arm_pairs.append(dict(seed=seed,comparison="V-"+ref,**compare(v,rr)))

    # Independently reconstruct the saved eligibility matrix from public stamps.
    base_trace = load(ROOT / next(s["path"] for s in sources if s["path"].endswith("/validation/recent/0.json")))
    ops=[r["context"] for r in base_trace["public_rule_audit"]]
    packets=sorted(base_trace["packet_outcomes"],key=lambda p:(p["flow"],p["generation"],p["packet_id"]))
    cycle, phase=ms("cqf_cycle_ms"), ms("cqf_phase_ms")
    prep, decode, forwarding, ack=ms("ue_preparation_ms"),ms("decode_delay_ms"),ms("forwarding_delay_ms"),ms("ack_delay_ms")
    def delivery(end):
        arrival=end+decode+forwarding
        return phase+((arrival-phase)//cycle+1)*cycle+cycle
    derived=np.array([[p["generation"]+prep<=o["tick"] and delivery(o["end_tick"])<=p["deadline"] for o in ops] for p in packets],dtype=np.int8)
    with np.load(MATRIX,allow_pickle=False) as z:
        assert np.array_equal(derived,z["eligibility"])
    assert all(o["budget_bits"]==350 for o in ops) and 256<=350<512
    assert all(o["tick"]//ticks==j//2 for j,o in enumerate(ops))
    assert params['cqf_hops']==1 and params['background_arrivals']=='none' and params['error_correlation']=='iid_attempts'
    assert (params['packet_size_bytes']+params['tsn_wire_overhead_bytes'])*8 <= F(str(params['tsn_link_rate_mbps']))*1000*F(cycle,ticks)
    assert all(a["end_tick"]+decode+ack+prep<=b["tick"] for a,b in zip(ops,ops[1:]))
    assert all(a["end_tick"]+decode+forwarding+2*cycle < b["end_tick"] for a,b in zip(ops,ops[1:]))
    blocks=defaultdict(list)
    for p,row in zip(packets,derived):
        js=np.flatnonzero(row).tolist()
        assert len({j//2 for j in js})==1
        block=js[0]//2
        blocks[block].append((p,tuple(j%2 for j in js)))
    patterns=Counter(tuple(sorted(eligible for _,eligible in rows)) for rows in blocks.values())
    assert set(blocks)==set(range(64))
    assert patterns=={((0,1),):24,((0,1),(0,1)):32,((0,1),(1,)):8}
    assert params["max_attempts"]==2 and F(str(params["tb_error_probability"]))==F(1,10)
    upper=24*(1-F(1,10)**2)+40*2*F(9,10)
    assert upper==F(2394,25) and upper/104==F(1197,1300)
    variance=80*F(9,10)*F(1,10)+24*F(99,100)*F(1,100)
    # Single-packet blocks have fixed packet identity; infer first failure only
    # from actual busy-slot counts, without opening private outcome tapes.
    h_rows=[r for r in traces.values() if r["H_violations"]==0]
    assert all(104<=r["attempts"]<=128 for r in h_rows)
    eligible_ids={p['packet_id']:set(np.flatnonzero(row).tolist()) for p,row in zip(packets,derived)}
    assert all(a=='idle' or j in eligible_ids[a] for r in traces.values() for j,a in enumerate(r['executed_actions']))
    for r in h_rows:
        for block,pp in blocks.items():
            used=tuple(a!='idle' for a in r['executed_actions'][2*block:2*block+2])
            assert all(used) if len(pp)==2 else used[0]
    structure=dict(matrix_reconstruction_equal=True,block_patterns={str(k):v for k,v in patterns.items()},
                   expected_timely_upper=str(upper),expected_Ps_upper=str(upper/104),
                   expected_Ps_upper_pct=float(100*upper/104),expected_attempts_for_H_policy=str(upper/F(9,10)),
                   H_policy_total_good_law='Binomial(80,9/10) + Binomial(24,99/100), independent summands under nominal iid law',
                   total_good_variance=str(variance),
                   H_following_paths=len(h_rows),H_following_paths_equal_recent_attempt_count=len(h_rows),
                   all_H_following_paths_obey_block_activity=True,
                   all_1216_paths_zero_late_and_overflow=True,
                   scope="Exact expectation under fixed 104 arrivals, two per-ms opportunities, no background, common iid p=.1, causal actions; not a samplewise or all-SLA optimum certificate")
    source_files=[SETTINGS,PROFILE,RECORDS,MATRIX,Path(__file__),BASE/'research/g8_three_arm_mvp_v2/run.py',BASE/'research/stage8c4n/structure.py',BASE/'model/event_engine.py',BASE/'adapters/scheduler_adapter.py',BASE/'model/cqf_service.py']
    summary=dict(new_environment_executions=0,new_training_updates=0,new_policy_inferences=0,new_value_propagations=0,
                 scope="Post-hoc saved-result analysis, no new confirmation",structure=structure,
                 groups=result_groups,greedy_arm_pairs=arm_pairs,
                 per_path=[{k:v for k,v in r.items() if k not in ('packets','executed_actions')} for r in traces.values()],
                 trace_sources=sources,source_files=[dict(path=p.relative_to(ROOT).as_posix(),sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in source_files])
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/'timely_control.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(structure,ensure_ascii=False,indent=2))
    for r in result_groups:
        if r['mode']=='greedy':
            print(r['method'],r['seed'], 'Ps',round(r['mean_Ps_pct'],6),'attempts',r['mean_attempts'],
                  'Hbad',r['H_violation_paths'],'all-contract-paths',r['all_flow_contracts_satisfied_paths'],
                  'vs-recent',r['vs_recent'])


if __name__=='__main__':
    main()
