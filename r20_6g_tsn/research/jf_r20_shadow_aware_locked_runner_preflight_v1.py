"""Hash-bound technical-only preflight for the virtual-shadow Stage 1 runner."""

from __future__ import annotations

import argparse
import json
import sys
from copy import deepcopy
from pathlib import Path
from typing import Any, Iterable, Mapping

from r20_6g_tsn.research import jf_r20_channel_aware_profile_formal_stage1_v1 as PARENT
from r20_6g_tsn.research import jf_r20_recurrent_multi_cg_e1_formal_v1 as ENDPOINT
from r20_6g_tsn.research import jf_r20_shadow_aware_formal_stage1_v1 as FORMAL


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "r20_6g_tsn/configs/jf_r20_shadow_aware_locked_runner_preflight_v1.json"
DEFAULT_AUTHORIZATION = ROOT / "r20_6g_tsn/configs/jf_r20_shadow_aware_locked_runner_preflight_authorization_v1.json"
DEFAULT_OUTPUT = ROOT / "r20_6g_tsn/artifacts/jf_r20_shadow_aware_locked_runner_preflight_v1/results.json"


load = PARENT.load
sha256 = PARENT.sha256
atomic_write = PARENT.atomic_write


class ImmediateExecutor:
    """Exercise the executor interface without opening a business-scale worker pool."""

    def map(self, function, values):
        return tuple(function(value) for value in values)


def validate_authorization(config_path: Path, authorization_path: Path) -> dict[str, Any]:
    authorization = load(authorization_path)
    if not authorization.get("authorized") or authorization.get("scope") != "technical_preflight_only":
        raise PermissionError("shadow runner technical authorization is absent or too broad")
    if authorization.get("preflight_config_sha256") != sha256(config_path):
        raise PermissionError("shadow preflight configuration hash mismatch")
    for relative, expected in authorization.get("bound_files", {}).items():
        path = ROOT / relative
        if not path.is_file() or sha256(path) != expected:
            raise PermissionError(f"bound file hash mismatch: {relative}")
    forbidden = authorization.get("still_forbidden", ())
    required = (
        "business tape access",
        "coverage-stress access",
        "training",
        "evaluation or confirmation access",
    )
    if not all(item in forbidden for item in required):
        raise PermissionError("authorization does not preserve required prohibitions")
    return authorization


def _dependencies():
    protocol = load(PARENT.DEFAULT_PROTOCOL)
    amendment = load(PARENT.DEFAULT_AMENDMENT)
    srs_population = load(PARENT.DEFAULT_SRS_POPULATION)
    link = load(PARENT.DEFAULT_LINK)
    recurrent = load(PARENT.DEFAULT_RECURRENT)
    deployment = load(FORMAL.DEFAULT_SUCCESSOR)
    separability = load(PARENT.DEFAULT_SEPARABILITY)
    metadata = FORMAL.profile_metadata(separability, protocol)
    curves = FORMAL.load_floor_curves(metadata)
    prior_sinr, prior_probabilities = PARENT.fixed_population_prior(
        amendment, protocol, link, metadata, curves
    )
    return (
        protocol,
        amendment,
        srs_population,
        link,
        recurrent,
        deployment,
        metadata,
        curves,
        prior_sinr,
        prior_probabilities,
    )


def technical_formal(config: Mapping[str, Any]) -> dict[str, Any]:
    formal = deepcopy(load(FORMAL.DEFAULT_FORMAL))
    fixture = config["technical_fixture"]
    formal["execution"]["arrival_periods"] = int(fixture["arrival_periods"])
    formal["execution"]["drain_periods"] = int(fixture["drain_periods"])
    formal["business_matrix"]["poisson_control"]["mechanism_epoch"] = int(
        fixture["mechanism_epoch"]
    )
    return formal


def run_replay(config: Mapping[str, Any], method_name: str):
    fixture = config["technical_fixture"]
    namespace = str(fixture["namespace"])
    if "TECH" not in namespace or "BETA_PROBE" in namespace or "POISSON_CONTROL" in namespace:
        raise PermissionError("only the dedicated technical namespace is permitted")
    formal = technical_formal(config)
    dependencies = _dependencies()
    method = FORMAL.method_spec(method_name, 0 if method_name == "fixed" else None)
    result, diagnostics = FORMAL.simulate_replay(
        namespace,
        int(fixture["tape_index"]),
        method,
        str(fixture["arrival_family"]),
        formal,
        dependencies[0],
        dependencies[1],
        dependencies[2],
        dependencies[3],
        dependencies[4],
        dependencies[6],
        dependencies[7],
        dependencies[8],
        dependencies[9],
        dependencies[5],
        executor=ImmediateExecutor() if method_name == "shadow_h2" else None,
    )
    contributions = ENDPOINT.generation_epoch_contributions(
        result, 30720, int(fixture["arrival_periods"])
    )
    return {
        "summary": ENDPOINT.endpoint_summary(contributions),
        "denominators": {
            name: sum(item[1] for item in rows) for name, rows in contributions.items()
        },
        "diagnostics": diagnostics,
    }


def run(
    config_path: Path = DEFAULT_CONFIG,
    authorization_path: Path = DEFAULT_AUTHORIZATION,
    output_path: Path | None = DEFAULT_OUTPUT,
) -> dict[str, Any]:
    config = load(config_path)
    authorization = validate_authorization(config_path, authorization_path)
    fixed = run_replay(config, "fixed")
    shadow = run_replay(config, "shadow_h2")
    absent_authorization = ROOT / "r20_6g_tsn/configs/__absent_shadow_business_authorization_tech__.json"
    if absent_authorization.exists():
        raise AssertionError("reserved absent-authorization path unexpectedly exists")
    authorization_guard_refused = False
    try:
        FORMAL.validate_authorization(FORMAL.DEFAULT_FORMAL, absent_authorization)
    except PermissionError:
        authorization_guard_refused = True
    checks = {
        "technical_namespace_only": "TECH" in config["technical_fixture"]["namespace"],
        "paired_generated_denominators": fixed["denominators"] == shadow["denominators"],
        "shadow_decisions_exercised": shadow["diagnostics"]["decision_count"] > 0,
        "mechanism_diagnostic_exercised_once": len(shadow["diagnostics"]["mechanism"]) == 1,
        "actual_cqf_state_reads_zero": shadow["diagnostics"]["actual_cqf_state_reads"] == 0,
        "business_authorization_guard_rejects_absent": authorization_guard_refused,
        "all_execution_counts_are_zero": all(
            int(value) == 0 for value in config["execution_limits"].values()
        ),
    }
    if not all(checks.values()):
        raise AssertionError({name: value for name, value in checks.items() if not value})
    result = {
        "schema": "jf-r20-shadow-aware-locked-runner-preflight-v1",
        "decision": "PASS_LOCKED_SHADOW_TECHNICAL_RUNNER_PREFLIGHT__SEPARATE_BUSINESS_AUTHORIZATION_REQUIRED",
        "checks": checks,
        "fixed": fixed,
        "shadow_h2": shadow,
        "observed_default_business_authorization_present": FORMAL.DEFAULT_AUTHORIZATION.exists(),
        "reproducibility": {
            "config_sha256": sha256(config_path),
            "authorization_sha256": sha256(authorization_path),
            "preflight_runner_sha256": sha256(Path(__file__).resolve()),
            "formal_runner_sha256": sha256(Path(FORMAL.__file__).resolve()),
            "authorization_id": authorization["id"],
            "bound_files": authorization["bound_files"],
        },
        "execution": config["execution_limits"],
        "next": "make a separate decision before any no-training business Stage 1; VQ and learning remain closed",
    }
    if output_path is not None:
        atomic_write(output_path, result)
    return result


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--authorization", type=Path, default=DEFAULT_AUTHORIZATION)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(list(argv) if argv is not None else None)
    result = run(args.config, args.authorization, args.output)
    print(json.dumps({"decision": result["decision"], "checks": result["checks"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
