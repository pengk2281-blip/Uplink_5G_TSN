# -*- coding: utf-8 -*-
"""R224 — sigma 扫描：跨工况增益曲线 + 归一化捕获率。

复用 R222 的虚拟网关重放与注入机制，增加：
  (1) sigma 旋钮：重放只喂入「受控设备」的到达；其余到达照常占用桥容量但不进重放。
      这是 R223 §2 的 a_t（可核算）/ x_t（不可核算）分解；sigma := x 占到达总量的份额。
      ⚠️ 受控设备集**按到达量校准**（不是按设备数）：先跑一次 sigma=1 的 pilot 得到
      device -> 到达数 直方图，再按「到达量降序」取到 (1-sigma) 的累计份额。
      理由：R223 的 sigma 定义在**到达**上，而到达量在设备间不均匀；
      用 device_id % 100 会让实测 sig_hat 系统性低于名义 sigma（R224 首轮验证实测：
      0.25->0.116、0.50->0.337、0.75->0.708，V-K2 不通过）。
  (2) sigma x arm x seed 扫描，逐条落盘、可断点续跑。
  (3) --validate-sigma：smoke 级验证旋钮（约 12 s/点）。

本文件 PREREG 在任何训练运行之前冻结。算力要点：A0（lam=0）奖励与 sigma 无关
（lam=0 时奖励恒等于原始 e2e 奖励），故 A0 每种子只训一次、跨全部 sigma 复用。
"""
from __future__ import annotations

import sys as _repo_sys
from pathlib import Path as _RepoPath
_REPO_ROOT = _RepoPath(__file__).resolve().parents[3]
for _path in (_REPO_ROOT, _REPO_ROOT / "extensions/legacy_5g/tools", _REPO_ROOT / "archive/legacy_5g/tools"):
    if str(_path) not in _repo_sys.path:
        _repo_sys.path.insert(0, str(_path))
from extensions.legacy_5g.paths import tool_path

import argparse
import importlib.util
import json
import math
import os
import random
import sys
import time
import types
from datetime import datetime
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", os.path.join(os.getcwd(), ".mplconfig"))
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from reproduction.core.cmappo_v3 import CMAPPOAgent, PPOConfig, train_cmappo  # noqa: E402


def _load_tool(name, filename):
    path = tool_path(filename)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


r222 = _load_tool("r222_gateway_vq_shaping_probe", "r222_gateway_vq_shaping_probe.py")
r175 = r222.r175
r174 = r222.r174
d6 = r222.d6
_VirtualGateway = r222._VirtualGateway
T_CRIT = r222.T_CRIT

SCENARIO = "heavy_beta"
DISTRIBUTION = "beta"
TRAIN_PHI = 0.75

SIGMA_POINTS = [0.0, 0.25, 0.5, 0.75, 1.0]
SEEDS = [42, 43, 44, 45, 46]
ARM_LAM = 0.5
EVAL_CELLS = r222.EVAL_CELLS
EVAL_SEED = 42
E2E_KEY = "aos_cqf"          # = r222.MAIN；端到端成功数主口径
RUNS_FULL, EVAL_SF_FULL = 5, 300
EPISODES_FULL, TRAIN_SF_FULL = 150, 500
RUNS_SMOKE, EVAL_SF_SMOKE = 1, 60
EPISODES_SMOKE, TRAIN_SF_SMOKE = 15, 100

PREREG = {
    "frozen_at": "2026-09-17 (before any training run of this probe)",
    "line": "R224",
    "purpose": ("跨工况增益曲线 + 归一化捕获率；检验 R223 推论 V.2（优点随不可核算份额 sigma "
                "单调不增、sigma 趋于 1 时归零）与 R223 §8（分层交互项 I <= 0 的符号预测）"),
    "sigma_knob": {
        "definition": ("按流确定性抽稀：flow_id 经固定乘子散列后对 10000 取模，"
                       "模值 < round((1-sigma)*10000) 的流**进重放**，其余流**不进重放**"
                       "（但仍照常占用桥容量）。无 RNG，同种子完全可复现"),
        "operational_meaning": ("sigma = 决策点无法核算的那部分到达占比。物理读法：这些到达的时刻"
                                "不由本决策点自身的分配决定；对应 R223 §2 的 x_t 分量"),
        "why_not_device_based": ("前两轮验证（V-K2 未过）弃用两种设备级闸门："
                                 "(i) device_id % 100 —— 只保证设备数占比，实测 sig_hat 系统性偏低"
                                 "（0.25->0.116、0.50->0.337、0.75->0.708）；"
                                 "(ii) 按到达量校准的设备集 —— 被解码流的设备构成**随策略变化**"
                                 "（pilot 策略与实验不同），且粒度粗（5,828 台设备、周期设备每台约百条，"
                                 "贪心累加过冲），实测 0.25->0.433。按流抽稀则与策略无关，"
                                 "由大数定律 sig_hat 逼近名义 sigma"),
        "realized_sigma": "逐次训练记录 total / excluded，实测 sig_hat = excluded/total 一并落盘",
        "device_histogram": "逐次训练仍记录 device -> 到达数 直方图（描述性输出，不参与闸门）",
    },
    "sigma_points": SIGMA_POINTS,
    "seeds": SEEDS,
    "arms": {
        "A0": "lam=0（无推演；奖励与 sigma 无关，故每种子只训一次并跨 sigma 复用）",
        "A1": "lam=%.1f（推演注入）" % ARM_LAM,
    },
    "train": {"episodes_full": EPISODES_FULL, "train_sf_full": TRAIN_SF_FULL,
              "phi": TRAIN_PHI, "phase_mode": "stagger",
              "load_mode": "budget_constant", "threads": "OMP/MKL=1（串行过夜，单进程单线程）"},
    "eval": {"cells": [c[0] for c in EVAL_CELLS], "runs": RUNS_FULL,
             "eval_sf": EVAL_SF_FULL, "policy": "deterministic", "eval_seed": EVAL_SEED},
    "capture_ratio": {
        "definition": "capture := (e2e_arm - e2e_A0) / (e2e_phi0_anchor - e2e_A0)，逐 (sigma, 种子) 配对后取均值与 CI",
        "why": "论文自身的坍缩口径就是「对齐态相对纯事件锚点」；以事件锚点作可达上界当分母，与论文口径一致，不引入新基线",
    },
    "verdicts": {
        "V-K1": "sigma=0 时被排除流数 == 0（喂入与 R222 完全一致）",
        "V-K2": "逐点 |sig_hat - sigma| <= 0.02（按到达量校准后应成立）",
        "V-K3": "sigma=1 时重放喂入 == 0，waste_sum == 0",
        "V-K4": "sigma=0 时 waste_sum > 0（信号非零，否则探针作废而非负结果）",
        "V-C1": "增益随 sigma 单调不增（Spearman rho <= -0.8）",
        "V-C2": "sigma=1 时有/无推演的配对差 CI 含 0（优点归零）——R223 推论 V.2(iii)",
        "V-C3": "归一化捕获率在 sigma=0 最高、随 sigma 单调不增",
        "V-I": "分层交互项 I <= 0（R223 §8 符号预测；须直接报 I 的区间）",
        "读法": "V-C1 / V-C3 / V-I 为主判词；任一被证伪即按 R223 §5 退路改写为「工况域内的适用声明」",
    },
}


# --------------------------------------------------------------------------
# sigma 旋钮：按到达量校准的受控设备集
# --------------------------------------------------------------------------
GATE_MOD = 10000


def _flow_key(fid):
    """确定性散列（与 Python 的 hash() 无关，跨进程稳定）。"""
    return (int(fid) * 2654435761) % GATE_MOD


def make_gate(sigma):
    """返回闸门阈值 thr：key < thr 的流进重放。None = 全部受控；0 = 全不受控。"""
    if sigma <= 0.0:
        return None
    thr = int(round((1.0 - float(sigma)) * GATE_MOD))
    return max(0, min(GATE_MOD, thr))


def penalty_norm_of(sigma, mode):
    """惩罚归一化系数。mode=\"rate\" 时把惩罚从「计数」改成「比率估计」：
    waste_sf 只统计**可核算流**的丢弃 ⇒ 除以可核算份额 (1-sigma) 后
    它成为「可核算流中的丢弃率」的无偏估计（重要性加权）。
    ⚠️ 动机：实测 waste_sum 随 sigma 从 81958 塌到 3.4（σ=0.75），
    若不归一化，sigma 会**同时**改变信息量与惩罚尺度 ⇒ 双变量混淆。
    σ=0 时 1/(1-0)=1 ⇒ **与原设计逐位相同**（旧 σ=0 数据可复用）。"""
    if mode == "raw":
        return 1.0
    sg = float(sigma)
    return (1.0 / (1.0 - sg)) if sg < 1.0 else 1.0


def _install_shaping(env, lam, counter, gate, pen_norm=1.0, gate_mode="hash"):
    params = env.params
    vq = _VirtualGateway(params)
    state = {"steps": 0}
    orig_reward = env._reward_from_results
    orig_reset = env.reset
    slot_dur = float(params.slot_duration_ms)

    def _shaped(self, flows, results_5g, stats_5g=None,
                _orig=orig_reward, _lam=lam, _ctr=counter, _gate=gate,
                _pn=float(pen_norm), _mode=gate_mode):
        raw = _orig(flows, results_5g, stats_5g)
        gen_time = {f.flow_id: f.generation_time for f in flows}
        dev_of = {f.flow_id: int(getattr(f, "device_id", 0)) for f in flows}
        best = {}
        for r in results_5g:
            if not getattr(r, "success", False):
                continue
            cur = best.get(r.flow_id)
            lat = int(getattr(r, "latency_slots", 0) or 0)
            if cur is None or lat < cur:
                best[r.flow_id] = lat
        arrivals = []
        for fid, lat in best.items():
            gt = gen_time.get(fid)
            if gt is None:
                continue
            dev = dev_of.get(fid, 0)
            _ctr["total"] += 1
            _ctr["hist"][dev] = _ctr["hist"].get(dev, 0) + 1
            if _mode == "periodic":
                # A 设计：只喂**周期设备**的到达（其时刻由设备周期表决定 ⇒ 决策点可重构）；
                # 事件设备的到达是外生的 ⇒ 属 R223 的 x_t，不进重放。
                if _gate is not None and int(dev) not in _gate:
                    _ctr["excluded"] += 1
                    continue
            elif _gate is not None and _flow_key(fid) >= _gate:
                _ctr["excluded"] += 1
                continue                      # x_t：不可核算，不进重放
            _ctr["seen"] += 1
            arrivals.append((int(round(gt / slot_dur)) + lat, fid))
        vq.future.extend(arrivals)
        state["steps"] += 1
        waste = vq.advance(state["steps"] * vq.t_frame)
        _ctr["calls"] += 1
        _ctr["waste_sum"] += waste
        return raw - _lam * waste * _pn

    def _reset(self, _orig=orig_reset):
        vq.reset()
        state["steps"] = 0
        return _orig()

    env._reward_from_results = types.MethodType(_shaped, env)
    env.reset = types.MethodType(_reset, env)


def train_run(lam, sigma, seed, episodes, train_sf, gate="auto", pen_mode="raw",
              gate_mode="hash", phi=None):
    if gate == "auto":
        gate = make_gate(sigma) if gate_mode == "hash" else None
    pen_norm = penalty_norm_of(sigma, pen_mode)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    sim = d6.build_sim(SCENARIO, DISTRIBUTION, train_sf)
    env = r175.build_train_env(sim, DISTRIBUTION, train_sf,
                               TRAIN_PHI if phi is None else float(phi), seed)
    counter = {"calls": 0, "waste_sum": 0.0, "total": 0, "excluded": 0,
               "seen": 0, "hist": {}}
    if gate_mode == "periodic":
        pset = set(int(x) for x in getattr(env.flow_generator, "_periodic_set", set()))
        counter["periodic_n"] = len(pset)
        gate = pset
    _install_shaping(env, lam, counter, gate, pen_norm, gate_mode)
    counter["pen_norm"] = pen_norm
    config = PPOConfig()
    config.state_dim = r175.STATE_DIM_D6
    agent = CMAPPOAgent(config)
    t0 = time.time()
    rewards = train_cmappo(agent, env, num_episodes=episodes, verbose=False,
                           update_interval=50, early_stop_patience=0, eval_window=50)
    wall = time.time() - t0
    return agent, rewards, wall, counter


def eval_agent(agent, runs, eval_sf, cells):
    out = {}
    for col, phi, phase_mode in cells:
        out[col] = r174.eval_cell(agent, SCENARIO, DISTRIBUTION, phi,
                                  phase_mode, True, True, EVAL_SEED, runs, eval_sf)
    return out


def _paired_ci(xs, ys):
    d = [float(a) - float(b) for a, b in zip(xs, ys)]
    n = len(d)
    if n == 0:
        return 0.0, 0.0
    m = float(np.mean(d))
    if n < 2:
        return m, 0.0
    return m, T_CRIT * float(np.std(d, ddof=1)) / math.sqrt(n)


# --------------------------------------------------------------------------
# 校验模式：验证 sigma 旋钮
# --------------------------------------------------------------------------
PHI_POINTS = [0.0, 0.25, 0.5, 0.75, 1.0]


def validate_phi():
    """A 设计的旋钮自检（smoke 级）：φ = 周期设备占比 ⇒ σ ≡ 事件流占比。
    判词：φ=1 时 excluded=0（全喂）｜φ=0 时 seen=0 且 waste=0（机制关闭，恒等）｜
          σ̂ 随 1-φ 单调不降｜φ=1 时信号非零。"""
    rows = []
    for ph in PHI_POINTS:
        _a, _r, wall, c = train_run(ARM_LAM, ph, 42, EPISODES_SMOKE, TRAIN_SF_SMOKE,
                                    gate_mode="periodic", phi=ph)
        tot, exc = c["total"], c["excluded"]
        shat = (exc / tot) if tot else float("nan")
        eff = ARM_LAM * c["waste_sum"] / max(1, c["calls"])
        rows.append({"phi": ph, "n_periodic": c.get("periodic_n"), "total": tot,
                     "excluded": exc, "sigma_hat": round(shat, 4),
                     "seen": c["seen"], "waste_sum": round(c["waste_sum"], 1),
                     "eff_pen": round(eff, 5), "wall_s": round(wall, 1)})
        print("[R224-validate-phi] phi=%.2f n_periodic=%s sig_hat=%.4f "
              "excluded=%d seen=%d waste=%.1f 有效惩罚/步=%.5f wall=%.0fs"
              % (ph, c.get("periodic_n"), shat, exc, c["seen"], c["waste_sum"],
                 eff, wall), flush=True)
    sh = [r["sigma_hat"] for r in rows]
    v = {"V-P1_all_fed_at_phi1": bool(rows[-1]["excluded"] == 0),
         "V-P2_mechanism_off_at_phi0": bool(rows[0]["seen"] == 0 and rows[0]["waste_sum"] == 0),
         "V-P3_sigma_hat_monotone_nonincreasing_in_phi": bool(
             all(sh[i] >= sh[i + 1] - 0.03 for i in range(len(sh) - 1))),
         "V-P4_signal_at_phi1": bool(rows[-1]["waste_sum"] > 0)}
    out = {"probe": "R224 phi knob validation (design A: periodic accounting)",
           "pre_registered": {"definition": "phi = periodic DEVICE share; "
                              "sigma := share of EVENT (exogenous) arrivals = x_t"},
           "rows": rows, "verdicts": v,
           "generated_at": datetime.now().isoformat(timespec="seconds")}
    p2 = ROOT / "artifacts/legacy_5g/logs" / "r224_phi_validation.json"
    p2.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print("[R224-validate-phi] verdicts: %s" % json.dumps(v, ensure_ascii=False), flush=True)
    print("[R224-validate-phi] log -> %s" % p2, flush=True)
    return out


def validate_sigma():
    rows = []
    for sg in SIGMA_POINTS:
        _a, _r, wall, c = train_run(ARM_LAM, sg, 42, EPISODES_SMOKE, TRAIN_SF_SMOKE)
        tot, exc = c["total"], c["excluded"]
        shat = (exc / tot) if tot else float("nan")
        # 关键诊断：惩罚的**有效尺度**随 sigma 如何变（raw vs rate 归一化）
        pn = penalty_norm_of(sg, "rate")
        eff_raw = ARM_LAM * c["waste_sum"] / max(1, c["calls"])
        eff_rate = eff_raw * pn
        rows.append({"sigma": sg, "realized_sigma": round(shat, 4), "total": tot,
                     "excluded": exc, "seen": c["seen"],
                     "waste_sum": round(c["waste_sum"], 1), "wall_s": round(wall, 1),
                     "pen_norm_rate": round(pn, 3),
                     "eff_pen_raw": round(eff_raw, 5),
                     "eff_pen_rate": round(eff_rate, 5)})
        print("[R224-validate] sigma=%.2f  sig_hat=%.4f  waste_sum=%.1f  "
              "有效惩罚/步 raw=%.5f rate=%.5f (×%.2f) wall=%.0fs"
              % (sg, shat, c["waste_sum"], eff_raw, eff_rate, pn, wall), flush=True)
    v = {
        "V-K1_zero_at_sigma0": bool(rows[0]["excluded"] == 0),
        "V-K2_realized_close": bool(all(
            (not np.isnan(r["realized_sigma"])) and abs(r["realized_sigma"] - r["sigma"]) <= 0.02
            for r in rows)),
        "V-K3_empty_at_sigma1": bool(rows[-1]["seen"] == 0 and rows[-1]["waste_sum"] == 0),
        "V-K4_signal_at_sigma0": bool(rows[0]["waste_sum"] > 0),
    }
    out = {"probe": "R224 sigma knob validation",
           "pre_registered": PREREG["verdicts"], "rows": rows, "verdicts": v,
           "generated_at": datetime.now().isoformat(timespec="seconds")}
    p = ROOT / "artifacts/legacy_5g/logs" / "r224_sigma_validation.json"
    p.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print("[R224-validate] verdicts: %s" % json.dumps(v, ensure_ascii=False), flush=True)
    print("[R224-validate] log -> %s" % p, flush=True)
    return out


# --------------------------------------------------------------------------
# 主扫描：逐条落盘、可断点续跑
# --------------------------------------------------------------------------
RUN_DIR = ROOT / "artifacts/legacy_5g/logs" / "r224_runs"
RUN_TAG = ""
TAG_KEY = "s"


def run_dir():
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    return RUN_DIR


def _tag(kind, sigma, seed):
    return "%s%s_%s%03d_seed%d" % (kind, RUN_TAG, TAG_KEY,
                                   int(round(sigma * 100)), seed)


def eval_cells_of(phi):
    """按训练工况生成评测格。**训练与评测必须同 φ**，否则比较的不是同一场景。"""
    return [("phiMAIN", float(phi), "stagger"),
            ("phiRAND", float(phi), "random_per_device")]


def run_one(kind, sigma, seed, episodes, train_sf, runs, eval_sf, pen_mode="raw",
            gate_mode="hash", phi=None):
    fp = run_dir() / (_tag(kind, sigma, seed) + ".json")
    if fp.exists():
        print("  [skip] %s" % _tag(kind, sigma, seed), flush=True)
        return json.loads(fp.read_text(encoding="utf-8"))
    lam = 0.0 if kind == "A0" else ARM_LAM
    phi_v = float(phi) if phi is not None else TRAIN_PHI
    gate = make_gate(sigma) if gate_mode == "hash" else None
    print("  [run ] %s  train %dep x %dsf  gate_mode=%s phi=%s gate=%s"
          % (_tag(kind, sigma, seed), episodes, train_sf, gate_mode,
             ("%.2f" % phi_v) if gate_mode == "periodic" else "n/a",
             "all" if gate is None else "device-set"), flush=True)
    agent, rewards, wall, c = train_run(lam, sigma, seed, episodes, train_sf,
                                        pen_mode=pen_mode, gate_mode=gate_mode,
                                        phi=phi_v)
    cells = eval_cells_of(phi_v) if gate_mode == "periodic" else EVAL_CELLS
    ev = eval_agent(agent, runs, eval_sf, cells)
    tot, exc = c["total"], c["excluded"]
    rec = {"kind": kind, "lam": lam, "sigma_nominal": sigma, "seed": seed,
           "design": ("periodic_accounting" if gate_mode == "periodic"
                      else "hash_thinning"),
           "gate_mode": gate_mode, "phi": phi_v,
           "periodic_devices": c.get("periodic_n"),
           "eval_cols": [x[0] for x in cells],
           "pen_mode": pen_mode, "penalty_norm": c.get("pen_norm", 1.0),
           "run_dir": run_dir().name,
           "realized_sigma": round(exc / tot, 4) if tot else None,
           "gate": ("device-set(%s)" % c.get("periodic_n") if gate_mode == "periodic"
                    else ("all" if make_gate(sigma) is None else make_gate(sigma))),
           "devices_seen": len(c["hist"]),
           "shaping": {"calls": c["calls"], "waste_sum": round(c["waste_sum"], 1),
                       "total": tot, "seen": c["seen"], "excluded": exc},
           "train_wall_s": round(wall, 1),
           "reward_first50": float(np.mean(rewards[:50])) if rewards else None,
           "reward_last50": float(np.mean(rewards[-50:])) if rewards else None,
           "eval": ev,
           "generated_at": datetime.now().isoformat(timespec="seconds")}
    fp.write_text(json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8")
    print("  [done] %s wall=%.0fs waste=%.1f" % (_tag(kind, sigma, seed), wall,
                                                 c["waste_sum"]), flush=True)
    return rec


def _e2e_of(rec, col):
    """容错取数：eval[col] 既可能是 r174.eval_cell 的**原始 list[dict]**，
    也可能是 r222 那样包装过的 dict（带 e2e_runs）。"""
    cell = rec.get("eval", {}).get(col)
    if isinstance(cell, dict):
        return cell.get("e2e_runs", [])
    if isinstance(cell, list):
        return [r["e2e_success"][E2E_KEY] for r in cell if isinstance(r, dict)]
    return []


def spearman(xs, ys):
    def rank(a):
        order = sorted(range(len(a)), key=lambda i: a[i])
        r = [0.0] * len(a)
        for pos, i in enumerate(order):
            r[i] = float(pos)
        return r
    rx, ry = rank(xs), rank(ys)
    mx, my = float(np.mean(rx)), float(np.mean(ry))
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
    return (num / den) if den else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--validate-sigma", action="store_true",
                    help="只验证 sigma 旋钮（smoke 级，约 12 s/点）")
    ap.add_argument("--sweep", action="store_true", help="跑主扫描（可断点续跑）")
    ap.add_argument("--smoke", action="store_true", help="极小规模演练（2 个 sigma x 1 种子）")
    ap.add_argument("--sigma-points", type=str, default="")
    ap.add_argument("--seeds", type=str, default="")
    ap.add_argument("--penalty-norm", type=str, default="raw",
                    choices=["raw", "rate"],
                    help="raw=原设计（惩罚=可核算流的丢弃计数）；"
                         "rate=修正设计（除以可核算份额 ⇒ 丢弃率的估计）")
    ap.add_argument("--run-dir", type=str, default="",
                    help="逐条产物目录（默认 artifacts/legacy_5g/logs/r224_runs；修正设计建议单独目录）")
    ap.add_argument("--skip-a0", action="store_true",
                    help="跳过 A0 训练（仅 hash 设计适用：A0 的 lam=0 ⇒ 奖励恒为 raw）")
    ap.add_argument("--gate-mode", type=str, default="hash",
                    choices=["hash", "periodic"],
                    help="hash=首轮设计（按流散列抽稀，σ 为名义份额，**已判定双变量混淆**）；"
                         "periodic=A 设计（只喂周期设备的到达，σ ≡ 事件流占比，φ=周期设备占比）")
    ap.add_argument("--phi-points", type=str, default="",
                    help="A 设计的 φ 工况点（周期设备占比），逗号分隔；默认 PHI_POINTS")
    ap.add_argument("--validate-phi", action="store_true",
                    help="只验证 A 设计的 φ 旋钮（smoke 级，约 12 s/点）")
    args = ap.parse_args()

    if args.validate_sigma:
        validate_sigma()
        return
    if args.validate_phi:
        validate_phi()
        return

    global RUN_DIR, RUN_TAG, TAG_KEY
    if args.run_dir:
        RUN_DIR = ROOT / args.run_dir if not os.path.isabs(args.run_dir) else Path(args.run_dir)
    if args.gate_mode == "periodic":
        RUN_TAG, TAG_KEY = "pa", "phi"
        if not args.run_dir:
            RUN_DIR = ROOT / "artifacts/legacy_5g/logs" / "r224pa_runs"
    else:
        RUN_TAG = "pn" if args.penalty_norm == "rate" else ""
    sg_pts = [float(x) for x in args.sigma_points.split(",") if x.strip()] or SIGMA_POINTS
    phi_pts = [float(x) for x in args.phi_points.split(",") if x.strip()] or PHI_POINTS
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()] or SEEDS
    pts = phi_pts if args.gate_mode == "periodic" else sg_pts
    if args.smoke:
        sg_pts, seeds = [0.0, 1.0], [42]
        episodes, train_sf, runs, eval_sf = (EPISODES_SMOKE, TRAIN_SF_SMOKE,
                                             RUNS_SMOKE, EVAL_SF_SMOKE)
    else:
        episodes, train_sf, runs, eval_sf = (EPISODES_FULL, TRAIN_SF_FULL,
                                             RUNS_FULL, EVAL_SF_FULL)

    if args.gate_mode == "periodic":
        n_runs = len(pts) * len(seeds) * 2      # 每个 φ 的 A0 与 A1 都要重训（A0 依赖 φ）
    else:
        n_runs = len(seeds) * (1 + len(pts))
    if not args.sweep:
        print("\n  设计：gate_mode=%s penalty_norm=%s（tag=%r，目录 %s，skip_a0=%s）"
              % (args.gate_mode, args.penalty_norm, RUN_TAG, RUN_DIR.name, args.skip_a0))
        if args.gate_mode == "periodic":
            print("  A 设计：φ＝周期设备占比 ⇒ σ ≡ 事件流占比；只喂周期设备到达（x_t 被排除）")
            print("  计划：%d 个 φ 点 x %d 个种子 x 2 臂（A0 依赖 φ，不可复用）"
                  % (len(pts), len(seeds)))
        else:
            print("  计划：%d 个 sigma 点 x %d 个种子" % (len(pts), len(seeds)))
        print("  预计墙钟 ≈ %d x 9.4 min = %.1f h（串行，单进程单线程，实测 7.19 ms/步）"
              % (n_runs, n_runs * 9.4 / 60))
        print("\n  加 --sweep 开始；中断后重跑同一条命令即断点续跑。")
        return

    t0 = time.time()
    if args.gate_mode == "periodic":
        for ph in pts:
            print("  --- phi=%.2f 开始 ---" % ph, flush=True)
            if not args.skip_a0:
                for sd in seeds:
                    run_one("A0", ph, sd, episodes, train_sf, runs, eval_sf,
                            gate_mode="periodic", phi=ph)
            for sd in seeds:
                run_one("A1", ph, sd, episodes, train_sf, runs, eval_sf,
                        pen_mode="raw", gate_mode="periodic", phi=ph)
            print("  --- phi=%.2f 完成 ---" % ph, flush=True)
        print("\n[A] A 设计扫描完成；判词请走 extensions/legacy_5g/tools/r224_aggregate.py"
              "（本文件的汇总段只支持 hash 设计）。", flush=True)
        return
    if args.skip_a0:
        print("  [skip] A0 训练已跳过（按 --skip-a0：A0 与设计无关，从对照目录读取）",
              flush=True)
    else:
        for sd in seeds:
            run_one("A0", 0.0, sd, episodes, train_sf, runs, eval_sf)
    for sg in pts:
        for sd in seeds:
            run_one("A1", sg, sd, episodes, train_sf, runs, eval_sf,
                    pen_mode=args.penalty_norm)
        print("  --- sigma=%.2f 完成 ---" % sg, flush=True)

    recs = {}
    for kind in ("A0", "A1"):
        for sg in (([0.0] if kind == "A0" else sg_pts)):
            for sd in seeds:
                fp = run_dir() / (_tag(kind, sg, sd) + ".json")
                if fp.exists():
                    recs[_tag(kind, sg, sd)] = json.loads(fp.read_text(encoding="utf-8"))

    def e2e(rec, col):
        return _e2e_of(rec, col)

    summary = {"probe": "R224 regime sweep — cross-regime gain curve",
               "pre_registered": PREREG, "sigma_points": sg_pts, "seeds": seeds,
               "arms": {"A0": "lam=0", "A1": "lam=%.1f" % ARM_LAM},
               "per_sigma": {}}
    g_curve, c_curve, s_hat = [], [], []
    n_degen = 0
    for sg in sg_pts:
        gains, caps, diffs = [], [], []
        for sd in seeds:
            r1 = recs.get(_tag("A1", sg, sd))
            r0 = recs.get(_tag("A0", 0.0, sd))
            if not r1 or not r0:
                continue
            e1, e0 = e2e(r1, "phi0.75_aligned"), e2e(r0, "phi0.75_aligned")
            ep = e2e(r0, "phi0_anchor")
            m, hw = _paired_ci(e1, e0)
            diffs.append((m, hw))
            gains.append(m)
            den = float(np.mean(ep)) - float(np.mean(e0))
            # ⚠️ 预注册的归一化分母实测为负（anchor 格是更差的配置，不是可达上界）：
            #    R222 旧数据 A0@0.75=3573.2 vs anchor=3258.6 => den=-314.6
            #    => capture 在该定义下退化。此处只留档并计数，判词一律走 r224_aggregate.py。
            if den <= 0:
                n_degen += 1
            caps.append((m / den) if den else float("nan"))
            if r1.get("realized_sigma") is not None:
                s_hat.append(r1["realized_sigma"])
        gm = float(np.mean(gains)) if gains else float("nan")
        hl = float(np.mean([d[1] for d in diffs])) if diffs else 0.0
        summary["per_sigma"]["%.2f" % sg] = {
            "realized_sigma_mean": round(float(np.mean(s_hat)), 4) if s_hat else None,
            "gain_mean": round(gm, 2),
            "gain_ci": [round(gm - hl, 2), round(gm + hl, 2)],
            "gain_ci_contains_zero": bool((gm - hl) <= 0.0 <= (gm + hl)),
            "gain_ci_excludes_zero_above": bool(gm - hl > 0),
            "capture_mean": round(float(np.nanmean(caps)), 4) if caps else None,
        }
        g_curve.append(gm)
        c_curve.append(float(np.nanmean(caps)) if caps else float("nan"))
    gp = [g for g in g_curve if not np.isnan(g)]
    cp = [c for c in c_curve if not np.isnan(c)]
    xs = sg_pts[:len(gp)]
    rho_g = spearman(xs, gp) if len(xs) > 1 else float("nan")
    rho_c = spearman(xs, cp) if len(xs) > 1 else float("nan")
    summary["capture_prereg_denominator_negative_count"] = n_degen
    summary["verdicts"] = {
        "V-C1_rho_gain": round(rho_g, 3) if not np.isnan(rho_g) else None,
        "V-C1_pass": bool(not np.isnan(rho_g) and rho_g <= -0.8),
        "V-C3_rho_capture": round(rho_c, 3) if not np.isnan(rho_c) else None,
        "V-C3_pass": bool(not np.isnan(rho_c) and rho_c <= -0.8),
        "capture_prereg_degenerate": bool(n_degen > 0),
        "note": ("本文件只做粗汇总；**判词一律以 extensions/legacy_5g/tools/r224_aggregate.py 为准**"
                 "（它从逐条文件重算，含 seed-level 主口径与三套归一化）。"
                 "V-C2（sigma=1 差异归零）与 V-I（交互项 I<=0）另行核："
                 "V-I **不在本数据内**（缺网关排序维与到达轨迹）。"),
    }
    summary["wall_total_s"] = round(time.time() - t0, 1)
    out = ROOT / "artifacts/legacy_5g/logs" / "r224_regime_sweep_probe.json"
    out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("[R224] verdicts: %s" % json.dumps(summary["verdicts"], ensure_ascii=False), flush=True)
    print("[R224] log -> %s" % out, flush=True)


if __name__ == "__main__":
    main()
