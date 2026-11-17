"""Candidate T E0 resource-profile contract.

This module validates and exposes the configuration grammar only. It does
not alter the frozen L1 environment, execute E1, construct a learner, or
claim that adaptive configuration has scientific value.
"""
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

from ..thesis_message_service_v1 import engine as E


ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "configs" / "thesis_r20_cg_resource_profiles_v1.json"
PARENT_PATH = ROOT / "configs" / "thesis_message_service_v1.json"
SOURCE_REGISTRY_PATH = ROOT / "configs" / "source_registry.json"
CONFIG = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))


def file_sha256(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def window_quotas(lanes=4):
    """All ordered three-pool integer partitions of one fixed window."""
    return tuple((periodic, event, lanes - periodic - event)
                 for periodic in range(lanes + 1)
                 for event in range(lanes - periodic + 1))


def profiles():
    """All two-window profiles; each preserves the parent's total resource."""
    rows = window_quotas(CONFIG["fixed_system"]["lanes_per_window"])
    return tuple(product(rows, repeat=CONFIG["fixed_system"]["windows_per_period"]))


def command_pool(obs, command):
    """Classify a command using only public messages and released outcomes."""
    prior = {tb.tbid: tb for tb in obs.tbs}.get(command.tbid)
    if prior is not None:
        if not prior.outcomes or prior.outcomes[-1] is not False:
            raise ValueError("existing TB is not a feedback-eligible retry")
        return "feedback_eligible_retry_TB"
    messages = {message.mid: message for message in obs.messages}
    if not command.parts or any(part.mid not in messages for part in command.parts):
        raise ValueError("command does not map to public messages")
    if any(messages[part.mid].flow.endswith("/E1") for part in command.parts):
        return "event_bearing_fresh_TB"
    return "periodic_only_fresh_TB"


def validate():
    """Return an auditable E0 validation summary or raise on contract drift."""
    parent_hash = file_sha256(PARENT_PATH)
    if parent_hash != CONFIG["lineage"]["parent_sha256"]:
        raise ValueError("frozen parent configuration hash drift")
    parent = json.loads(PARENT_PATH.read_text(encoding="utf-8"))
    fixed = CONFIG["fixed_system"]
    expected = {
        "ticks_per_ms": parent["clock"]["ticks_per_ms"],
        "windows_per_period": len(parent["clock"]["windows"]),
        "lanes_per_window": parent["radio"]["lanes"],
        "RB_per_lane": parent["radio"]["RB_per_lane"],
        "symbols_per_lane": parent["radio"]["symbols"],
        "capacity_bytes_per_TB": parent["radio"]["capacity_bytes"],
        "fragment_header_bytes": parent["radio"]["fragment_header_bytes"],
        "max_TB_attempts": parent["radio"]["max_TB_attempts"],
        "success_probability": parent["radio"]["success_probability"],
    }
    for key, value in expected.items():
        if fixed[key] != value:
            raise ValueError(f"successor silently changed parent field {key}")
    if fixed["total_lane_credits_per_period"] != (fixed["windows_per_period"]
                                                    * fixed["lanes_per_window"]):
        raise ValueError("resource conservation mismatch")

    registry = json.loads(SOURCE_REGISTRY_PATH.read_text(encoding="utf-8"))
    sources = registry if isinstance(registry, list) else registry.get("sources", [])
    source = next((row for row in sources
                   if row.get("source_id") == CONFIG["standards_position"]["source_id"]), None)
    if source is None or source.get("document_status") != "Draft":
        raise ValueError("RAN2 draft provenance is missing or overstated")

    rows = window_quotas(fixed["lanes_per_window"])
    ps = profiles()
    definition = CONFIG["slow_control"]["profile_definition"]
    if len(rows) != 15 or len(ps) != definition["generated_profile_count"]:
        raise ValueError("profile grammar/count mismatch")
    for profile in ps:
        if len(profile) != fixed["windows_per_period"]:
            raise ValueError("profile window count")
        if any(sum(row) != fixed["lanes_per_window"] or min(row) < 0
               for row in profile):
            raise ValueError("profile creates or loses wireless lanes")
    control = CONFIG["slow_control"]
    initial_profile = tuple(tuple(row) for row in control["initial_profile"])
    if initial_profile not in ps:
        raise ValueError("initial profile is outside the closed action grammar")
    if control["activation_lead_periods"] < 1:
        raise ValueError("configuration must not take effect without causal lead time")
    if CONFIG["vq_guided_rl_contract"]["contract_targets"]["values"] is not None:
        raise ValueError("E0 must not invent numerical contract targets")
    if CONFIG["next_gate"]["training_authorized"]:
        raise ValueError("E0 configuration cannot authorize training")
    return {
        "parent_sha256": parent_hash,
        "ran2_status": source["document_status"],
        "window_quota_count": len(rows),
        "profile_count": len(ps),
        "total_lane_credits_per_period": fixed["total_lane_credits_per_period"],
        "mixed_flow_ids": E.flow_ids(),
        "training_authorized": False,
    }
