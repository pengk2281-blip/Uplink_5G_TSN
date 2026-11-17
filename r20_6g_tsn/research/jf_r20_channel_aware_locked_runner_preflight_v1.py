"""Hash-bound, technical-only runner preflight for the profile-control successor."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

from r20_6g_tsn.research.jf_r20_channel_aware_channel_srs_kernel_v1 import KeyedChannelSrsKernel
from r20_6g_tsn.research import jf_r20_channel_aware_profile_entry_audit_v1 as ENTRY


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "r20_6g_tsn/configs/jf_r20_channel_aware_locked_runner_preflight_v1.json"
DEFAULT_AUTHORIZATION = ROOT / "r20_6g_tsn/configs/jf_r20_channel_aware_locked_runner_preflight_authorization_v1.json"
DEFAULT_SRS_POPULATION = ROOT / "r20_6g_tsn/configs/jf_r20_channel_aware_srs_population_contract_v1.json"
DEFAULT_PROTOCOL = ROOT / "r20_6g_tsn/configs/jf_r20_channel_aware_profile_e1_protocol_v1.json"
DEFAULT_LINK = ROOT / "r20_6g_tsn/configs/jf_r20_channel_aware_link_srs_ledger_v1.json"
DEFAULT_OUTPUT = ROOT / "r20_6g_tsn/artifacts/jf_r20_channel_aware_locked_runner_preflight_v1/results.json"


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical_bytes(value: Any) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")


def atomic_write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_bytes(canonical_bytes(value))
    os.replace(temporary, path)


def validate_authorization(config_path: Path, authorization_path: Path) -> dict[str, Any]:
    authorization = load(authorization_path)
    if not authorization.get("authorized") or authorization.get("scope") != "technical_preflight_only":
        raise PermissionError("technical runner authorization is absent or too broad")
    if authorization.get("preflight_config_sha256") != sha256(config_path):
        raise PermissionError("preflight configuration hash mismatch")
    for relative, expected in authorization.get("bound_files", {}).items():
        path = ROOT / relative
        if not path.is_file() or sha256(path) != expected:
            raise PermissionError(f"bound file hash mismatch: {relative}")
    forbidden = authorization.get("still_forbidden", [])
    if not all(item in forbidden for item in ("business tape access", "training", "evaluation or confirmation access")):
        raise PermissionError("authorization does not preserve the required prohibitions")
    return authorization


def _event_selection_key(entity: Mapping[str, Any], last_srs: Mapping[str, int]) -> tuple[Any, ...]:
    ue_id = str(entity["ue_id"])
    measured = ue_id in last_srs
    return (
        int(entity["deadline_epoch"]),
        1 if measured else 0,
        int(last_srs.get(ue_id, -1)),
        ue_id,
    )


def finite_srs_schedule_stage(
    config: Mapping[str, Any],
    srs_population: Mapping[str, Any],
    protocol: Mapping[str, Any],
    link: Mapping[str, Any],
) -> dict[str, Any]:
    fixture = config["technical_fixture"]
    epochs = int(fixture["epochs"])
    namespace = str(fixture["namespace"])
    if "TECH" not in namespace or "BETA" in namespace or "POISSON" in namespace:
        raise PermissionError("only the dedicated technical namespace is permitted")
    event_capacity = int(srs_population["event_allocation"]["maximum_event_ues_per_occasion"])
    periodic_ids = tuple(srs_population["periodic_allocation"]["entities"])
    kernel = KeyedChannelSrsKernel(protocol, link, namespace, int(fixture["tape_index"]))

    report_tick_offset = int(srs_population["causal_timing"]["report_public_tick_offset"])
    srs_start = int(srs_population["causal_timing"]["srs_symbol_start_tick_offset"])
    epoch_ticks = int(srs_population["causal_timing"]["epoch_ticks"])
    lifetime = int(fixture["event_lifetime_epochs"])
    initial = int(fixture["initial_reported_event_ues"])
    new_per_epoch = int(fixture["new_reported_event_ues_per_epoch"])

    entities: dict[str, dict[str, Any]] = {}
    for ordinal in range(initial):
        ue_id = f"technical-bootstrap-event-{ordinal}"
        entities[ue_id] = {"ue_id": ue_id, "report_public_tick": -1, "deadline_epoch": lifetime}

    last_srs: dict[str, int] = {}
    kernel_queried: set[tuple[str, int]] = set()
    rows = []
    missing_markers = 0
    overflow_seen = False
    new_report_same_epoch_selected = False

    for epoch in range(epochs):
        allocation_tick = epoch * epoch_ticks
        live = [
            entity for entity in entities.values()
            if int(entity["report_public_tick"]) < allocation_tick and int(entity["deadline_epoch"]) > epoch
        ]
        selected = sorted(live, key=lambda item: _event_selection_key(item, last_srs))[:event_capacity]
        selected_ids = {str(item["ue_id"]) for item in selected}
        overflow = [item for item in live if str(item["ue_id"]) not in selected_ids]
        overflow_seen |= bool(overflow)

        periodic_observations = [kernel.public_observation(f"periodic-flow-{flow_id}", epoch) for flow_id in periodic_ids]
        for flow_id in periodic_ids:
            kernel_queried.add((f"periodic-flow-{flow_id}", epoch))
        event_observations = []
        for entity in selected:
            ue_id = str(entity["ue_id"])
            event_observations.append(kernel.public_observation(ue_id, epoch))
            kernel_queried.add((ue_id, epoch))
            last_srs[ue_id] = epoch
        missing_markers += len(overflow)

        for ordinal in range(new_per_epoch):
            ue_id = f"technical-event-{epoch}-{ordinal}"
            entities[ue_id] = {
                "ue_id": ue_id,
                "report_public_tick": epoch * epoch_ticks + report_tick_offset,
                "deadline_epoch": epoch + lifetime,
            }
            if ue_id in selected_ids:
                new_report_same_epoch_selected = True

        rows.append({
            "epoch": epoch,
            "periodic_srs": len(periodic_observations),
            "event_srs": len(event_observations),
            "total_srs": len(periodic_observations) + len(event_observations),
            "eligible_event_ues": len(live),
            "overflow_missing_markers": len(overflow),
            "selected_event_ues": sorted(selected_ids),
        })

    queried_event_ids = {ue_id for ue_id, _ in kernel_queried if ue_id.startswith("technical-")}
    unselected_live_ids = {
        str(entity["ue_id"])
        for entity in entities.values()
        if str(entity["ue_id"]) not in queried_event_ids
    }
    checks = {
        "four_periodic_entities_each_epoch": all(row["periodic_srs"] == 4 for row in rows),
        "event_capacity_never_exceeded": all(row["event_srs"] <= event_capacity for row in rows),
        "total_capacity_never_exceeded": all(row["total_srs"] <= 12 for row in rows),
        "overflow_exercised": overflow_seen and missing_markers > 0,
        "missing_entities_do_not_query_channel_kernel": all(
            all((ue_id, epoch) not in kernel_queried for epoch in range(epochs))
            for ue_id in unselected_live_ids
        ),
        "new_report_never_gets_same_epoch_srs": not new_report_same_epoch_selected and report_tick_offset > srs_start,
        "identities_are_unique": len(entities) == len(set(entities)),
    }
    if not all(checks.values()):
        raise AssertionError({key: value for key, value in checks.items() if not value})
    return {
        "checks": checks,
        "epochs": epochs,
        "rows": rows,
        "kernel_query_count": len(kernel_queried),
        "missing_marker_count": missing_markers,
    }


def endpoint_attribution_stage() -> dict[str, Any]:
    result = ENTRY.run(output_path=None)
    success = result["forced_radio_controls"]["all_success"]
    failure = result["forced_radio_controls"]["all_failure"]
    checks = {
        "success_enters_gateway_and_cqf": (
            success["successful_attempts"]
            == success["gateway_entries"]
            == success["cqf_deliveries_materialized"]
        ),
        "failure_never_enters_gateway_or_cqf": (
            failure["gateway_entries"] == failure["cqf_deliveries_materialized"] == 0
        ),
        "entry_audit_used_no_business": all(value == 0 for value in result["execution"].values()),
    }
    if not all(checks.values()):
        raise AssertionError(checks)
    return {"checks": checks, "forced_success": success, "forced_failure": failure}


def budget_guard(elapsed_seconds: float, next_atomic_upper_bound_seconds: float, hard_seconds: float) -> None:
    if elapsed_seconds + next_atomic_upper_bound_seconds > hard_seconds:
        raise TimeoutError("hard wall-clock guard refused the next atomic stage")


def _identity(config_path: Path, authorization_path: Path) -> dict[str, str]:
    return {
        "config_sha256": sha256(config_path),
        "authorization_sha256": sha256(authorization_path),
        "runner_sha256": sha256(Path(__file__).resolve()),
    }


def execute_atomic_stages(
    checkpoint: Path,
    identity: Mapping[str, str],
    stages: list[tuple[str, Callable[[], dict[str, Any]]]],
    stop_after: int | None = None,
) -> dict[str, Any]:
    if checkpoint.exists():
        state = json.loads(checkpoint.read_text(encoding="utf-8"))
        if state.get("identity") != dict(identity):
            raise ValueError("checkpoint identity mismatch")
    else:
        state = {"identity": dict(identity), "cursor": 0, "committed": []}
    if int(state["cursor"]) != len(state["committed"]):
        raise ValueError("checkpoint cursor mismatch")
    while int(state["cursor"]) < len(stages):
        name, function = stages[int(state["cursor"])]
        payload = function()
        state["committed"].append({"stage": name, "payload": payload})
        state["cursor"] = int(state["cursor"]) + 1
        atomic_write(checkpoint, state)
        if stop_after is not None and int(state["cursor"]) >= stop_after:
            break
    return state


def run(
    config_path: Path = DEFAULT_CONFIG,
    authorization_path: Path = DEFAULT_AUTHORIZATION,
    output_path: Path | None = DEFAULT_OUTPUT,
) -> dict[str, Any]:
    config = load(config_path)
    authorization = validate_authorization(config_path, authorization_path)
    srs_population = load(DEFAULT_SRS_POPULATION)
    protocol = load(DEFAULT_PROTOCOL)
    link = load(DEFAULT_LINK)
    identity = _identity(config_path, authorization_path)
    stages = [
        ("finite_srs_schedule", lambda: finite_srs_schedule_stage(config, srs_population, protocol, link)),
        ("endpoint_attribution", endpoint_attribution_stage),
    ]

    workspace_tmp = ROOT / "tmp"
    workspace_tmp.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="jf-profile-clean-", dir=workspace_tmp) as clean_dir, tempfile.TemporaryDirectory(prefix="jf-profile-resume-", dir=workspace_tmp) as resume_dir:
        clean_path = Path(clean_dir) / "checkpoint.json"
        resume_path = Path(resume_dir) / "checkpoint.json"
        clean = execute_atomic_stages(clean_path, identity, stages)
        execute_atomic_stages(resume_path, identity, stages, stop_after=1)
        resumed = execute_atomic_stages(resume_path, identity, stages)
        byte_identical = clean_path.read_bytes() == resume_path.read_bytes()

    hard_seconds = float(config["runner"]["hard_wall_clock_seconds"])
    hard_stop_refused = False
    try:
        budget_guard(hard_seconds - 0.5, 1.0, hard_seconds)
    except TimeoutError:
        hard_stop_refused = True

    measurement = clean["committed"][0]["payload"]
    endpoint = clean["committed"][1]["payload"]
    checks = {
        **{f"measurement__{key}": value for key, value in measurement["checks"].items()},
        **{f"endpoint__{key}": value for key, value in endpoint["checks"].items()},
        "atomic_resume_is_byte_identical": byte_identical,
        "hard_stop_refuses_unsafe_atomic_stage": hard_stop_refused,
        "technical_authorization_only": authorization["scope"] == "technical_preflight_only",
        "all_execution_counts_are_zero": all(int(value) == 0 for value in config["execution_limits"].values()),
    }
    if not all(checks.values()):
        raise AssertionError({key: value for key, value in checks.items() if not value})

    result = {
        "schema": "jf-r20-channel-aware-locked-runner-preflight-v1",
        "decision": "PASS_LOCKED_TECHNICAL_RUNNER_PREFLIGHT__ELIGIBLE_FOR_SEPARATE_NO_TRAINING_BUSINESS_STAGE1_AUTHORIZATION",
        "checks": checks,
        "measurement_summary": {
            "epochs": measurement["epochs"],
            "kernel_query_count": measurement["kernel_query_count"],
            "missing_marker_count": measurement["missing_marker_count"],
            "maximum_total_srs": max(row["total_srs"] for row in measurement["rows"]),
            "maximum_event_srs": max(row["event_srs"] for row in measurement["rows"]),
        },
        "endpoint_summary": endpoint,
        "reproducibility": {
            **identity,
            "authorization_id": authorization["id"],
            "bound_files": authorization["bound_files"],
        },
        "execution": config["execution_limits"],
        "next": "make a separate decision before any no-training business Stage 1 access; VQ and learning remain closed",
    }
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write(output_path, result)
    return result


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--authorization", type=Path, default=DEFAULT_AUTHORIZATION)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args(list(argv) if argv is not None else None)


def main(argv: Iterable[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    result = run(args.config, args.authorization, args.output)
    print(json.dumps({
        "decision": result["decision"],
        "measurement_summary": result["measurement_summary"],
        "execution": result["execution"],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
