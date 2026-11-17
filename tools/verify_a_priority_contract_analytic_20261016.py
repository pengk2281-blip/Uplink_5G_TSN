"""Two closed finite-horizon expectation sums; no paths, simulator or policy."""
import hashlib
import json
from fractions import Fraction as F
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "r20_6g_tsn"
OUT = BASE / "artifacts/thesis_business_gap_readonly_20261016/a_priority_contract_analytic.json"
INPUTS = [BASE / "configs/study_profile.json", BASE / "configs/stage8c3c.json",
          BASE / "configs/g8_thesis_representation_p1_frozen_20261016.json",
          BASE / "artifacts/g8_thesis_representation_p1_v1/runs/validation/recent/0.json"]


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def rational(value):
    return dict(exact=str(value), decimal=float(value))


def main():
    profile, settings, config, reference = map(read, INPUTS)
    params = {k: v["value"] for k, v in profile["parameters"].items()}
    rate = params["timebase_ticks_per_ms"]

    def tick(key):
        v = params[key]
        nearest = round((F.from_float(v) if isinstance(v, float) else F(str(v))) * rate)
        assert (float(F(nearest, rate)) == v) if isinstance(v, float) else F(str(v)) * rate == nearest
        return nearest

    horizon = config["physical_and_actions"]["horizon_ticks"]
    assert horizon == 64 * rate and params["max_attempts"] == 2
    assert params["background_arrivals"] == "none" and params["error_correlation"] == "iid_attempts"
    p = F(str(params["tb_error_probability"]))
    q, fail, retry = 1-p, p*p, p*(1-p)
    assert p == F(1, 10)
    survival = settings["contracts"]["A"]["survival_ticks"]
    eta = F(settings["contracts"]["A"]["eta_time"])
    assert survival == 2*rate and eta == F(1, 10000)
    contexts = [r["context"] for r in reference["public_rule_audit"]]
    assert len(contexts) == 128
    cycle, phase = tick("cqf_cycle_ms"), tick("cqf_phase_ms")

    def delivery(op):
        arrival = op["end_tick"] + tick("decode_delay_ms") + tick("forwarding_delay_ms")
        return phase + ((arrival-phase)//cycle+1)*cycle + cycle

    # Fixed denominator: latest A1 epoch is a single-main epoch at 63 ms.
    # H forces its first attempt; a retry, if any, is attempt two. The earlier
    # two-packet epochs may leave first-attempt retry-preparation events, but
    # their latest such event precedes 64 ms. All deadlines are <= 64 ms.
    first_offsets = {delivery(contexts[2*k])-k*rate for k in range(64)}
    second_offsets = {delivery(contexts[2*k+1])-k*rate for k in range(64)}
    assert first_offsets == {19200} and second_offsets == {rate}
    assert all(a["end_tick"]+tick("decode_delay_ms")+tick("ack_delay_ms")+tick("ue_preparation_ms")<=b["tick"]
               for a,b in zip(contexts,contexts[1:]))
    all_packets = reference["packet_outcomes"]
    assert max(p["deadline"] for p in all_packets) == horizon
    last_main = max(p["generation"] for p in all_packets if p["flow"] == "A1" and p["packet_id"].endswith("/main"))
    last_peer = max(p["generation"] for p in all_packets if p["flow"] == "A1" and p["packet_id"].endswith("/peer"))
    assert last_main == 63*rate and last_peer == 57*rate+7688
    possible_late_prep = contexts[2*62+1]["end_tick"]+tick("decode_delay_ms")+tick("ack_delay_ms")+tick("ue_preparation_ms")
    assert possible_late_prep < horizon
    assert contexts[-1]["end_tick"]+tick("decode_delay_ms")+tick("ack_delay_ms") < horizon
    assert horizon % settings["receiver_cycle_ticks"] == 0

    results = {}
    for fid, offset in (("A0",0),("A1",1)):
        pp = [v for v in all_packets if v["flow"] == fid]
        main_packets = sorted((v for v in pp if v["packet_id"].endswith("/main")),key=lambda v:v["generation"])
        assert len(main_packets)==32
        generations=[(offset+2*n)*rate for n in range(32)]
        assert [v["generation"] for v in main_packets]==generations
        peer_epochs=set()
        for v in pp:
            if v["packet_id"].endswith("/peer"):
                n=(v["generation"]-offset*rate-7688)//(2*rate)
                assert v["generation"]==generations[n]+7688
                peer_epochs.add(n)
        assert peer_epochs==(set(range(0,32,4)) if fid=="A1" else set())
        starts=[]
        for n,g in enumerate(generations):
            clean = F(1) if n==0 else (q*q if n-1 in peer_epochs else 1-fail)
            starts.append(("main",n,g+rate,clean*fail))
            if n in peer_epochs:
                starts.append(("peer",n,g+rate+7688,2*p*q))

        # Method I: first-miss episodes, ending at the next successful main.
        by_kind={"main":F(0),"peer":F(0)}
        terms=0
        for kind,n,d,w in starts:
            expected=F(0)
            boundary=d+survival+1
            for k in range(n+1,32):
                expected += fail**(k-n-1)*(q*max(0,generations[k]+19200-boundary)
                           + retry*max(0,generations[k]+rate-boundary))
                terms+=2
            expected += fail**(31-n)*max(0,horizon-boundary)
            terms+=1
            by_kind[kind]+=w*expected
        episode_sum=sum(by_kind.values(),F(0))

        # Method II: integrate P(DOWN at t) over a deterministic breakpoint grid.
        # Survival of one first-miss episode means every later epoch has had
        # no successful main by t: probability 1, p or p^2 at the three phases.
        cuts={0,horizon}
        cuts.update(g+19200 for g in generations if g+19200<horizon)
        cuts.update(g+rate for g in generations if g+rate<horizon)
        cuts.update(d+survival+1 for _,_,d,_ in starts if 0<d+survival+1<horizon)
        cuts=sorted(cuts)
        integrated=F(0)
        for left,right in zip(cuts,cuts[1:]):
            down=F(0)
            for _,n,d,w in starts:
                if d+survival+1>left:
                    continue
                no_restore=F(1)
                for g in generations[n+1:]:
                    if left>=g+rate:
                        no_restore*=fail
                    elif left>=g+19200:
                        no_restore*=p
                down+=w*no_restore
            assert 0<=down<=1
            integrated+=(right-left)*down
        assert integrated==episode_sum
        # Third identity: within one two-ms epoch DOWN depends on at most two
        # preceding epochs. A peer miss created after a reset has probability
        # 2pq; a no-restore epoch has probability p^2. The final A1 epoch has
        # only its first one-ms half inside the accounting window.
        def outstanding(j):
            return fail + (2*p*q if j in peer_epochs else 0)
        local=F(0)
        for n,g in enumerate(generations):
            old=fail*outstanding(n-2) if n>=2 else F(0)
            local+=old*(19200+(rate-19200)*p)
            full_epoch=g+2*rate<=horizon
            if full_epoch:
                local+=old*fail
                if n>=1:
                    local+=7688*fail*fail+(rate-7688-1)*fail*outstanding(n-1)
        assert local==episode_sum
        ratio=episode_sum/horizon
        results[fid]=dict(epochs=32,peer_epochs=sorted(peer_epochs),first_miss_origins=len(starts),
                         episode_formula_terms=terms,integration_intervals=len(cuts)-1,
                         expected_U_ticks=rational(episode_sum),expected_U_ms=rational(episode_sum/rate),
                         expected_U_over_T=rational(ratio),expected_unavailability_pct=float(100*ratio),
                         eta=str(eta),time_contract_pass=ratio<=eta,
                         contributions_ticks={k:rational(v) for k,v in by_kind.items()},
                         independent_integral_exactly_equal=True,
                         local_two_epoch_identity_exactly_equal=True)

    mean_miss={"A0":p*p,"A1":(40-(24*(1-p*p)+8*2*q))/40,"B0":1-q*q,"B1":1-q*q}
    for fid,x in results.items():
        assert x["expected_U_over_T"]["decimal"]>=0
    assert results['A0']['time_contract_pass'] is True and results['A1']['time_contract_pass'] is False
    source_files=INPUTS+[Path(__file__),BASE/'structured_rl/receiver.py',BASE/'structured_rl/adapter.py',
                         BASE/'research/stage8c4h/runtime.py',BASE/'research/g8_three_arm_mvp_v2/run.py',
                         BASE/'research/stage8c4n/structure.py',BASE/'model/event_engine.py',BASE/'model/config.py']
    output=dict(scope="One fixed A-priority + H + EDF policy; original finite 64ms plus full tail; nominal common iid p=.1",
                new_environment_paths=0,new_training_updates=0,new_policy_inferences=0,new_Q_graphs=0,
                sampled_outcome_sequences=0,policy_candidates=1,
                accounting_tick=horizon,accounting_denominator_deterministic=True,
                final_report_release_tick=horizon+settings['receiver_delay_ticks'],
                same_tick_order="delivery priority15 before deadline check50; DOWN begins first_miss+survival+1 tick",
                flows=results,mean_miss_rates={k:rational(v) for k,v in mean_miss.items()},
                all_mean_ratio_contracts_pass=all(v<=F(settings['contracts']['A' if k.startswith('A') else 'B']['epsilon']) for k,v in mean_miss.items()),
                expected_Ps_upper=str(F(1197,1300)),all_finite_mean_contracts_pass=False,
                A1_time_lower_bound_over_H=results['A1']['expected_U_over_T'],
                A1_H_expected_time_contract_infeasible=True,
                A1_dominance_argument="First slot forces main; after a failed first attempt, second-slot success restores at the same tick for either choice. EDF leaves the unserved peer deadline7688ticks later; failure leaves identical main/peer misses. Under a slot-Bernoulli distributional coupling, EDF never starts the next missed episode earlier and minimizes expected U for every prior public history.",
                sources=[dict(path=p.relative_to(ROOT).as_posix(),sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in source_files])
    OUT.parent.mkdir(parents=True,exist_ok=True)
    OUT.write_text(json.dumps(output,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in output.items() if k!='sources'},ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
