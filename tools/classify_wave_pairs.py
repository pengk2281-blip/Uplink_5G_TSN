"""Classify each matched collision using endpoint witnesses and independent bounds."""
import csv
import json
from collections import Counter

from tools.bound_wave_pair import pair_bounds
from tools.compare_wave_pair_forks import OUT, load


def satisfies(bound, existing):
    if bound["two_waves_physically_excluded"]:
        return True
    unavoidable = bound["min_car_updates_lost_if_two"]
    return any(a["target_timely_after"] == 2 and len(a["lost"]) == unavoidable
               for a in existing.values())


def extra_candidates(bound, existing, seed, second, stage):
    if satisfies(bound,existing):
        return []
    # Start both handshakes while calendars and positive requests are public;
    # assigning some of the car grants in the next batch avoids idle monitoring time.
    first={(10,0):0,(10,1):1}
    if stage=="handshake":
        return [(name,mode,opts) for name,mode,opts in (
            ("concentrate","protected",{"concentrate":True}),
            ("early_protect","protected",{"script":first}),
            ("early_wave","wave",{"script":first, "concentrate":True}),
            ("early_concentrate","protected",{"script":first,"concentrate":True}),
        ) if name not in existing]
    if stage=="finish":
        if not bound["two_with_all_original_excluded"] and bound["paired_monitor_min_grants"]==28:
            # 28 monitor grants + five cars leave one opportunity. Move that
            # opportunity among other publicly requesting mixed gateways; their
            # ensuing backlog can affect the service given after the deadline.
            return [(f"spare_{gw}","wave",
                     {"script":{**first,(15,0):gw,(15,1):9,(20,0):10,(20,1):11,
                                (25,0):12,(25,1):13}})
                    for gw in (2,4,6,8)]
        # Rotate two alternative public orders of the five simultaneous cars.
        # For the saturated windows the required number of vehicle grants is
        # capped by the necessary monitor count. In all cases these scripts
        # are only witnesses; do not rank cases using later arrivals online.
        keep=min(5,34-bound["paired_monitor_min_grants"])
        return [(f"ring_{rotation}_{starting}","wave",
                 {"script":{**{(10,0):starting,(10,1):1-starting},
                            **{(15+5*(i//2),i%2):9+(i+rotation)%5 for i in range(keep)}},
                  "concentrate":bool(starting)})
                for rotation in (0,2) for starting in (0,1)]
    raise ValueError(stage)


def summarize():
    bounds=pair_bounds()
    path=OUT/"bounds.json"
    if path.exists():
        assert json.loads(path.read_text())==json.loads(json.dumps(bounds))
    path.write_text(json.dumps(bounds,indent=2)+"\n",encoding="utf-8")
    ledger=[]
    details={}
    public_by_cut={}
    for seed in (1811,1812):
        ref=load(OUT/str(seed)/"reference.json.gz")
        public_by_cut[seed]={(r["cut_ns"],r["gateway"]):r for r in ref["public"] if r["order"]==-1}
    for b in bounds:
        seed, sec=b["seed"], b["second"]
        cut=sec*1_000_000_000+10_000_000
        snapshot=public_by_cut[seed]
        assert all(snapshot[cut,gw]["estimate"]==-1 for gw in (0,1,9,10,11,12,13))
        assert [snapshot[cut,gw]["public_mcs"] for gw in (0,1)]==b["public_mcs_at_first_cut"]
        assert all(snapshot[cut,gw]["sr_public_ns"]<cut for gw in (0,1,9,10,11,12,13))
        entries={}
        for p in sorted((OUT/str(seed)).glob(f"{sec}_*.json.gz")):
            r=load(p)
            entries[r["mode"]]=r["audit"]
        assert {"wave","protected"}<=entries.keys()
        assert len(entries)<=10
        both={name:a for name,a in entries.items() if a["target_timely_after"]==2}
        clean={name:a for name,a in both.items() if not a["lost"]}
        if b["two_waves_physically_excluded"]:
            assert not both
            category="at_most_one_even_without_control"
        elif b["two_with_all_original_excluded"]:
            assert not clean
            assert all(sum(x["kind"]=="AGVStatusReport" for x in a["lost"]) >= b["min_car_updates_lost_if_two"]
                       for a in both.values())
            category="two_only_with_loss" if both else "cannot_protect_raw_unknown"
        elif clean:
            category="two_without_loss"
        else:
            category="double_with_loss_clean_unknown" if both else "unresolved"
        # Prefer non-scripted public rules at equal loss; keep all attempts.
        order=["protected","wave","concentrate","early_protect","early_wave","early_concentrate"]
        if both:
            mode=min(both,key=lambda name:(len(both[name]["lost"]),order.index(name) if name in order else 100,name))
            result=entries[mode]
        else:
            mode="global_feedback_reference"
            result=None
        base=entries["protected"]
        cost=result["cost_delta"] if result else {}
        saved=[r["id"] for r in result["gained"]] if result else []
        lost=result["lost"] if result else []
        ledger.append({
            "seed":seed,"collision_s":sec,"classification":category,"monitor_grants_at_least":b["paired_monitor_min_grants"],
            "mcs_public_at_first_grant":" ".join(map(str,b["public_mcs_at_first_cut"])),
            "monitor_min_grants_at_first_grant":" ".join(map(str,b["first_cut_and_hindsight_min_grants"])),
            "result_mode":mode,"minimum_car_losses_if_double":b["min_car_updates_lost_if_two"],
            "gained_ids":" ".join(map(str,saved)),"lost_ids":" ".join(str(x["id"]) for x in lost),
            "lost_gateway_and_kind":" ".join(f"{x['gateway']}/{x['kind']}" for x in lost),
            "reference_delays_ms":" ".join(f"{x['before_delay_ns']/1e6:.6f}" for x in base["target_waves"]),
            "result_delays_ms":" ".join(f"{x['after_delay_ns' if result else 'before_delay_ns']/1e6:.6f}"
                                        for x in (result or base)["target_waves"]),
            "grant_delta":cost.get("grants",0),"data_area_delta":cost.get("PUSCH_PRB_symbols_granted",0),
            "reference_prefix_sha256":base["prefix"]["grant_prefix_sha256"],"forks":len(entries),
        })
        details[f"{seed}_{sec}"]={n:{"target_timely":a["target_timely_after"],"gained":a["gained"],
                                     "lost":a["lost"],"grant_delta":a["cost_delta"]["grants"]}
                                 for n,a in entries.items()}
    with (OUT/"collision_ledger.csv").open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=ledger[0].keys())
        w.writeheader()
        w.writerows(ledger)
    (OUT/"fork_index.json").write_text(json.dumps(details,indent=2)+"\n",encoding="utf-8")
    print(Counter(r["classification"] for r in ledger))


if __name__=="__main__":
    summarize()
