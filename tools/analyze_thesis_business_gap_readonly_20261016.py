"""Aggregate saved P1 recent decisions; never import or run a simulator/model."""
import hashlib
import json
from collections import Counter
from fractions import Fraction as F
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "r20_6g_tsn"
OUT = BASE / "artifacts/thesis_business_gap_readonly_20261016/summary.json"


def main():
    paths = {}
    for version in ("g8_thesis_representation_p1_v1", "g8_thesis_representation_p1_eval_complete_v1"):
        for path in (BASE / "artifacts" / version / "runs/validation/recent").glob("*.json"):
            index = int(path.stem)
            assert index not in paths
            paths[index] = path
    assert set(paths) == set(range(32))
    totals = Counter()
    records, sources = [], []
    for index, path in sorted(paths.items()):
        raw = path.read_bytes()
        trace = json.loads(raw)
        rows = trace["public_rule_audit"]
        assert len(rows) == 128 and trace["full_FLUSH"]
        counts = Counter()
        for row in rows:
            counts["decisions"] += 1
            obs = row["observation"]
            flows = {v["contract"]["flow_id"]: v for v in obs["flows"]}
            packets = {p["packet_id"]: p for p in obs["packets"]}
            allowed = [j for j, legal in enumerate(row["legal"]) if legal]
            if len(allowed) > 1:
                counts["H_multiple_choices"] += 1
            if any(p["feedback_pending"] for p in packets.values()):
                counts["pending_packet_at_decision"] += 1
            if row["vectors"] is None:
                continue
            counts["forecast_queries"] += 1
            candidates = [flows[packets[row["actions"][j]]["flow_id"]]
                          for j in allowed if row["actions"][j] != "idle"]
            if {v["contract"]["traffic_class"] for v in candidates} != {"A", "B"}:
                continue
            counts["AB_H_multiple_choices"] += 1
            aa = [v for v in candidates if v["contract"]["traffic_class"] == "A"]
            if any(not v["time_opportunity_safe"] for v in aa):
                counts["AB_competing_A_time_unsafe"] += 1
            if any(v["first_missed_deadline"] is not None for v in aa):
                counts["AB_competing_A_has_reported_miss_run"] += 1
            if any(F(v["Y"]) > 0 for v in aa):
                counts["AB_competing_A_positive_Y"] += 1
            if any(v["first_missed_deadline"] is not None and
                   v["first_missed_deadline"] + v["contract"]["survival"] + 1 > row["end"] for v in aa):
                counts["AB_competing_A_reported_survival_boundary_beyond_window"] += 1
            vectors = [[F(v) for v in values] for values in row["vectors"]]
            if any((vectors[a][0] - vectors[b][0]) * (vectors[a][1] - vectors[b][1]) < 0
                   for offset, a in enumerate(allowed) for b in allowed[offset + 1:]):
                counts["AB_local_average_time_tradeoff"] += 1
            selected = row["actions"].index(row["action"])
            if any(vectors[selected][0] < vectors[j][0] and vectors[selected][1] > vectors[j][1]
                   for j in allowed):
                counts["AB_selected_lower_average_higher_time"] += 1
        totals.update(counts)
        values = trace["values"]
        records.append(dict(realization=index, counts=dict(counts),
                            J=values["J"], time_excess=values["time_excess"],
                            controller_mean_ms=values["controller_mean_ms"],
                            controller_p95_ms=values["controller_p95_ms"]))
        sources.append(dict(path=path.relative_to(ROOT).as_posix(),
                            sha256=hashlib.sha256(raw).hexdigest()))
    expected = ["pending_packet_at_decision", "AB_competing_A_time_unsafe",
                "AB_competing_A_has_reported_miss_run", "AB_competing_A_positive_Y",
                "AB_competing_A_reported_survival_boundary_beyond_window"]
    for key in expected:
        totals.setdefault(key, 0)
    summary = dict(
        scope="Post-hoc descriptive counts on all 32 already evaluated P1 recent traces; not an experiment or new confirmation",
        new_environment_executions=0, new_training_updates=0, new_model_inferences=0,
        new_model_propagations=0, totals=dict(totals),
        realizations_with_positive_time_excess=sum(r["time_excess"] > 0 for r in records),
        recent_mean_controller_ms=sum(r["controller_mean_ms"] for r in records) / 32,
        per_realization=records, sources=sources,
        limitations=["Decisions overlap and are not independent samples",
                     "Stored vectors are predictions under fixed EDF continuation, not actual counterfactual returns",
                     "Tradeoff is not proof of suboptimality or an RL advantage",
                     "No pending packets at these decision epochs does not remove delayed receiver-report uncertainty",
                     "Timings describe this implementation and do not certify a hardware latency limit"])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k not in ("sources", "per_realization")},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
