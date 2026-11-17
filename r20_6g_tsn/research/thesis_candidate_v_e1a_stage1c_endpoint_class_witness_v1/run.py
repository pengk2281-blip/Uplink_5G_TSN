"""Execute candidate V Stage 1C endpoint-equivalence witness.

This is an all-success structural upper-bound run.  It does not assign root
weights, a physical CB cost, a response-delay default, or any learning claim.
"""
from __future__ import annotations

from fractions import Fraction as F
from hashlib import sha256
from pathlib import Path
import json
import time

from r20_6g_tsn.research import thesis_m0_l1_contract_v1 as M0
from r20_6g_tsn.research.thesis_message_service_v1 import controls as Ctl
from r20_6g_tsn.research.thesis_message_service_v1 import engine as E


ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "r20_6g_tsn" / "artifacts" / "thesis_candidate_v_e1a_stage1c_endpoint_class_witness_v1"
PROTOCOL = ROOT / "r20_6g_tsn" / "docs" / "THESIS_CANDIDATE_V_E1A_STAGE1C_ENDPOINT_CLASS_WITNESS_PROTOCOL_20261021.md"
CONFIG = ROOT / "r20_6g_tsn" / "configs" / "thesis_candidate_v_e1a_stage1c_endpoint_class_witness_v1.json"
SCRIPT = Path(__file__).resolve()
SPEC = json.loads(CONFIG.read_text(encoding="utf-8"))
MS = E.MS
EVENT_MIDS = ("g0/E1:event", "g1/E1:event")
EVENT_UES = ("g0/E_access", "g1/E_access")
PERIODIC_MIDS = ("g0/A0:root", "g0/B1:root", "g1/A0:root", "g1/B1:root")


def tick(ms: float) -> int:
    value = F(str(ms)) * MS
    if value.denominator != 1:
        raise ValueError(f"non-integral tick: {ms}")
    return value.numerator


def sha(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def messages(event_size: int | None):
    rows = [
        E.Message("g0/A0:root", "g0/A0", "g0/A0", tick(10), tick(11), 20),
        E.Message("g0/B1:root", "g0/B1", "g0/B1", tick(10), tick(11), 20),
        E.Message("g1/A0:root", "g1/A0", "g1/A0", tick(10), tick(11), 20),
        E.Message("g1/B1:root", "g1/B1", "g1/B1", tick(10), tick(11), 20),
    ]
    if event_size is not None:
        rows.extend([
            E.Message(EVENT_MIDS[0], "g0/E1", EVENT_UES[0], tick(10.5), tick(16.5), event_size),
            E.Message(EVENT_MIDS[1], "g1/E1", EVENT_UES[1], tick(10.5), tick(16.5), event_size),
        ])
    return tuple(rows)


def action_repr(action):
    return repr(tuple((command.ue, command.tbid,
                       tuple((part.mid, part.offset, part.size) for part in command.parts))
                      for command in action))


def advance_to(env, index):
    while not env.done and env.observation.index < index:
        env.step(())
    if env.done or env.observation.index != index:
        raise AssertionError(f"failed to reach index {index}")


def force_success(env, action):
    index = env.observation.index
    for command in action:
        env.forced[(index, command.ue)] = True
    env.step(action)


def root_prefix_action(obs, capacity):
    if not 0 <= capacity <= 4:
        raise ValueError("root capacity")
    target = frozenset(PERIODIC_MIDS[:capacity])
    candidates = []
    for action in E.legal_actions(obs):
        served = frozenset(part.mid for command in action for part in command.parts)
        if served == target:
            candidates.append(action)
    if not candidates:
        raise AssertionError(f"no nested root action for capacity {capacity}")
    return min(candidates, key=action_repr)


def continuation_action(obs, admitted, ready_index):
    allowed = []
    for action in E.legal_actions(obs):
        valid = True
        for command in action:
            mids = {part.mid for part in command.parts}
            if mids & set(EVENT_MIDS):
                if command.ue not in admitted or obs.index < ready_index:
                    valid = False
                    break
        if valid:
            allowed.append(action)
    if not allowed:
        raise AssertionError("empty filtered action set")
    return Ctl.simple_control(obs, tuple(allowed), "window_work")


def terminal_vector(env):
    while not env.done:
        env.step(())
    mids = PERIODIC_MIDS + EVENT_MIDS
    return tuple(int(mid in env.completed) for mid in mids)


def evaluate(capacity, event_size=None, admitted=(), ready_index=22):
    env = M0.environment(messages(event_size), key=f"candidate-v-stage1c/{capacity}/{event_size}/{ready_index}/{admitted}")
    advance_to(env, SPEC["cb_index"])
    obs = env.observation
    if obs.tick != E.decision(SPEC["cb_index"]):
        raise AssertionError("CB root tick")
    if tuple(message.mid for message in obs.messages) != PERIODIC_MIDS:
        raise AssertionError("root must expose exactly the four registered periodic messages")
    force_success(env, root_prefix_action(obs, capacity))
    while not env.done:
        obs = env.observation
        action = continuation_action(obs, frozenset(admitted), ready_index)
        force_success(env, action)
    return terminal_vector(env)


def sub(a, b):
    return tuple(x - y for x, y in zip(a, b))


def main():
    started = time.monotonic()
    if OUT.exists():
        raise RuntimeError(f"artifact directory already exists: {OUT}")
    OUT.mkdir(parents=True)
    rows = []
    witnesses = []
    for d_low, d_high in SPEC["data_capacity_classes"]:
        low_q1 = evaluate(d_low)
        low_q2 = evaluate(d_high)
        low_delta = sub(low_q1, low_q2)
        low_protected = all(value >= 0 for value in low_delta)
        B = sum(low_delta)
        for size in SPEC["event_sizes_bytes"]:
            for ready in SPEC["ready_indices"]:
                high_q1 = evaluate(d_low, size, (), ready)
                high_q2 = evaluate(d_high, size, EVENT_UES, ready)
                high_delta = sub(high_q2, high_q1)
                A = sum(high_delta)
                both_events = high_q2[-2:] == (1, 1)
                witness = low_protected and B > 0 and A > 0 and both_events
                threshold = [B, A + B] if witness else None
                row = {
                    "data_capacity_class": [d_low, d_high],
                    "event_size_bytes": size,
                    "ready_index": ready,
                    "low_q1": list(low_q1),
                    "low_q2": list(low_q2),
                    "low_delta_q1_minus_q2": list(low_delta),
                    "high_q1_collision": list(high_q1),
                    "high_q2_distinct_detected": list(high_q2),
                    "high_delta_q2_minus_q1": list(high_delta),
                    "A": A,
                    "B": B,
                    "static_q2_threshold_p_gt": threshold,
                    "structural_witness": witness,
                }
                rows.append(row)
                if witness:
                    witnesses.append(row)
                if time.monotonic() - started > SPEC["hard_budget_seconds"]:
                    raise TimeoutError("hard wall-clock budget")
    decision = ("PASS_ENDPOINT_STRUCTURAL_REGION__THEORY_ONLY_PHYSICAL_SCALE_UNCLOSED"
                if witnesses else "STOP_ENDPOINT_ABSORBS_ACCESS_VALUE")
    result = {
        "decision": decision,
        "scope": SPEC["scope"],
        "endpoint_order": list(PERIODIC_MIDS + EVENT_MIDS),
        "cells": len(rows),
        "witness_cells": len(witnesses),
        "witness_classes": sorted({tuple(row["data_capacity_class"]) for row in witnesses}),
        "witness_size_ready": sorted({(row["event_size_bytes"], row["ready_index"]) for row in witnesses}),
        "rows": rows,
        "elapsed_seconds": time.monotonic() - started,
        "bindings": {
            "protocol_sha256": sha(PROTOCOL),
            "config_sha256": sha(CONFIG),
            "script_sha256": sha(SCRIPT),
            "canonical_config_sha256": sha(ROOT / "r20_6g_tsn" / "configs" / "thesis_message_service_v1.json"),
            "engine_sha256": sha(Path(E.__file__)),
            "controls_sha256": sha(Path(Ctl.__file__)),
        },
        "not_claimed": [
            "deployment-representative CB cost or response delay",
            "expected gain or reliability",
            "causal observability",
            "VQ usefulness",
            "RL incremental value or necessity",
        ],
    }
    (OUT / "results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    decision_record = {key: result[key] for key in ("decision", "cells", "witness_cells", "witness_classes", "witness_size_ready", "elapsed_seconds")}
    (OUT / "decision.json").write_text(json.dumps(decision_record, ensure_ascii=False, indent=2), encoding="utf-8")
    report = f"""# 候选V E1-A第一阶段C结果

判定：**`{decision}`**

- 完整等价类单元：{len(rows)}
- 结构见证单元：{len(witnesses)}
- 见证资源类：{result['witness_classes']}
- 见证尺寸—首窗组合：{result['witness_size_ready']}
- 用时：{result['elapsed_seconds']:.6f}秒

本运行只在CB资源断点、响应窗口和全成功正分支上检验完整TB—ACK—严格CQF—应用完成是否可达。它没有为资源成本、根权重、检测率或响应时延选择部署默认值，不是期望收益、VQ或RL证据。
"""
    (OUT / "REPORT.md").write_text(report, encoding="utf-8")
    print(json.dumps(decision_record, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
