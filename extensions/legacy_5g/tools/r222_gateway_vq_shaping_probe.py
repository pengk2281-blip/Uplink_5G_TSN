"""R222: gateway virtual-queue shaping probe (pre-registered, small budget).

Context: R221 showed reward shaping computed from TRAINING-LOOP e2e semantics
is a structurally null signal (shaping term identically 0 over 75000 calls),
because the training reward's e2e check is theoretical feasibility
(require_actual_delivery=False) and never sees the actual gateway queue.
R222 injects the mechanism through a channel that IS training-visible:
a deterministic slot-level VIRTUAL REPLAY of the paper-literal CQF gateway,
fed only with quantities observable in the training loop.

Injection form (pre-registered):
    reward' = N_suc - lam * waste_sf
where waste_sf = stale + cap discards produced by advancing a virtual gateway
queue over the T_frame=8 TSN slots of the current subframe.  The virtual
gateway mirrors the eval replay (r142/fig910 instrumented_tsn_scheduler):
  - service C = params.tsn_queue_size (=3) flows per 125us slot;
  - freshness window W = 2 slots (gw_wait > 2 -> stale discard);
  - holding cap = C * T_frame (=24) flows (overflow -> cap discard);
  - arrivals: for every decoded flow (result.success), arrival_slot =
    round(generation_time / slot_duration_ms) + latency_slots
    (identical to eval-path _gateway_arrival_slot: generation_slot + aos).
  - service order: EXACT replication of the eval replay's hash-unbiased
    selection (fig910._select_batch_unbiased: score = ((flow_id*2654435761 +
    slot*40503) >> 16) & 0xFFFF ascending, stable) -- deterministic, consumes
    no RNG.  Smoke iteration showed a FIFO service proxy underestimates the
    real waste family by ~70x (0.077 vs ~5.4 flows/sf) because unbiased
    selection lets flows wait past the 2-slot freshness window far more
    often; the shaping signal must mirror the EVALUATED failure family.
  - virtual pending/carried state persists across subframes within an
    episode and is cleared on env.reset().

Why this escapes the R221 double blockade:
  G-obs: arrivals are computed from (generation_time, latency_slots) of
    decoded flows -- both visible in _reward_from_results inputs, so the
    signal is non-zero whenever slot-level inflow bursts exceed C.
  G-act: RL actions {N_CTU, N_r, N_GB} shift decode success counts AND
    latency_slots distribution, hence the slot-level arrival histogram.

Arms: A0 = REUSED R221 A0 checkpoint (identical 150ep x 500sf seed-42
      recipe -- bit-paired baseline, no retrain),
      A1 = lam 0.5, A2 = lam 1.0 (fresh training under the same recipe).

PRE-REGISTERED VERDICTS (frozen before any run; recorded in the log):
  V0  (training health): mean(last-50 ep rewards) > mean(first-50) for A1,A2.
  V0b (signal density, R221 lesson): shaping waste_sum > 0 for A1,A2;
      if waste_sum == 0 the probe is void (proxy broken), not a negative.
  V1  (no-harm): paired diff (arm - A0) 95% CI (t=2.776, df=4) lower bound
      >= -1% of A0 mean on phi0.75_aligned e2e, for A1 and A2.
  V2  (gain): >=1 injection arm paired diff CI entirely > 0 on
      phi0.75_aligned e2e.
  V3  (decision): mechanism-injected RL justified iff V0 & V0b & V1 & V2;
      otherwise register an honest negative.

Outputs: artifacts/legacy_5g/logs/r222_gateway_vq_shaping_probe.json (full) / _smoke.json
(--smoke).  Checkpoints in artifacts/legacy_5g/models_budget_p1b/r222/ (gitignored).
Read-only w.r.t. production code and production artifacts/legacy_5g/models/.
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

os.environ.setdefault(
    "MPLCONFIGDIR",
    str(Path(os.environ.get("TEMP", "/tmp")) / "mplcache_r222"),
)

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from reproduction.core.cmappo_v3 import CMAPPOAgent, PPOConfig, train_cmappo  # noqa: E402


def _load_tool(name: str, filename: str):
    path = tool_path(filename)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


r175 = _load_tool("perturb_p1b_retrain_budget", "perturb_p1b_retrain_budget.py")
r174 = r175.r174
d6 = r175.d6

MAIN = "aos_cqf"
SEED = 42
SCENARIO = "heavy_beta"
DISTRIBUTION = "beta"
TRAIN_PHI = 0.75
T_CRIT = 2.776  # t_{0.975, df=4} for runs=5
FRESHNESS_W = 2  # TSN slots (fig910._is_stale_by_deadline: gw_wait > 2)

ARMS = [
    {"id": "A0", "lam": 0.0, "desc": "reused R221 A0 baseline checkpoint"},
    {"id": "A1", "lam": 0.5, "desc": "virtual-queue waste shaping lam=0.5"},
    {"id": "A2", "lam": 1.0, "desc": "virtual-queue waste shaping lam=1.0"},
]

PREREG = {
    "frozen_at": "2026-09-17 (before any training run of this probe)",
    "injection_form": "reward' = N_suc - lam * waste_sf; waste_sf = stale+cap "
                      "discards of a deterministic slot-level virtual gateway "
                      "replay fed by (generation_time, latency_slots) of "
                      "decoded flows; C=tsn_queue_size=3/slot, W=2 slots, "
                      "cap=C*T_frame=24, exact hash-unbiased service "
                      "(fig910._select_batch_unbiased replication)",
    "arms": [a["id"] + " lam=" + str(a["lam"]) for a in ARMS],
    "train": {"episodes_full": 150, "train_sf_full": 500, "phi": TRAIN_PHI,
              "phase_mode": "stagger", "load_mode": "budget_constant",
              "seed": SEED,
              "note": "R175 budget recipe halved (same as R221); A0 reuses "
                      "the R221 A0 checkpoint (bit-paired baseline)"},
    "eval": {"cells": ["phi0_anchor", "phi0.75_aligned", "phi1_aligned"],
             "runs": 5, "eval_sf": 300, "policy": "deterministic"},
    "verdicts": {
        "V0": "rising gate: mean(last50) > mean(first50) per trained arm",
        "V0b": "signal density: shaping waste_sum > 0 per injection arm "
               "(waste_sum == 0 => probe void, not a negative)",
        "V1": "no-harm: paired diff CI lower bound >= -1% of A0 mean "
              "on phi0.75_aligned e2e, for A1 and A2",
        "V2": "gain: >=1 injection arm paired diff CI entirely > 0 "
              "on phi0.75_aligned e2e",
        "V3": "decision: injected RL justified iff V0&V0b&V1&V2; "
              "else honest negative",
    },
}

EVAL_CELLS = [
    ("phi0_anchor", 0.0, "stagger"),
    ("phi0.75_aligned", 0.75, "stagger"),
    ("phi1_aligned", 1.0, "stagger"),
]

R221_A0_CKPT = Path("artifacts/legacy_5g/models_budget_p1b") / "r221" / (
    f"cmappo_r221_{SCENARIO}_A0.pt")


class _VirtualGateway:
    """Deterministic slot-level virtual replay of the paper-literal CQF gateway.

    Mirrors r142/fig910 instrumented_tsn_scheduler exactly: per slot,
    arrivals -> cap truncate (keep oldest C*T_frame) -> stale discard
    (gw_wait > W) -> hash-unbiased serve of up to C flows.
    Pending entries are (arrival_slot, flow_id); fed with training-visible
    decoded-flow arrivals only.  No RNG consumption.
    """

    def __init__(self, params):
        self.c_slot = int(params.tsn_queue_size)
        self.t_frame = int(params.T_frame)
        self.cap = self.c_slot * self.t_frame
        self.slot_dur = float(params.slot_duration_ms)
        self.clock = 0
        self.future = []
        self.pending = []
        self.waste_total = 0

    def reset(self):
        self.clock = 0
        self.future = []
        self.pending = []

    def advance(self, end_slot_exclusive: int) -> int:
        waste = 0
        while self.clock < end_slot_exclusive:
            s = self.clock
            if self.future:
                self.future.sort()
                while self.future and self.future[0][0] <= s:
                    self.pending.append(self.future.pop(0))
            if len(self.pending) > self.cap:
                waste += len(self.pending) - self.cap
                self.pending = self.pending[:self.cap]
            if self.pending:
                keep = [e for e in self.pending if s - e[0] <= FRESHNESS_W]
                waste += len(self.pending) - len(keep)
                self.pending = keep
            if len(self.pending) > self.c_slot:
                order = sorted(
                    range(len(self.pending)),
                    key=lambda i: (((self.pending[i][1] * 2654435761
                                     + s * 40503) >> 16) & 0xFFFF))
                served = set(order[:self.c_slot])
                self.pending = [e for i, e in enumerate(self.pending)
                                if i not in served]
            else:
                self.pending = []
            self.clock += 1
        self.waste_total += waste
        return waste


def _install_shaping(env, lam: float, counter: dict):
    """Wrap env._reward_from_results: r' = r - lam * virtual-gateway waste."""
    params = env.params
    vq = _VirtualGateway(params)
    state = {"steps": 0}
    orig_reward = env._reward_from_results
    orig_reset = env.reset
    slot_dur = float(params.slot_duration_ms)

    def _shaped(self, flows, results_5g, stats_5g=None,
                _orig=orig_reward, _lam=lam, _ctr=counter):
        raw = _orig(flows, results_5g, stats_5g)
        gen_time = {f.flow_id: f.generation_time for f in flows}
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
            arrivals.append((int(round(gt / slot_dur)) + lat, fid))
        vq.future.extend(arrivals)
        state["steps"] += 1
        waste = vq.advance(state["steps"] * vq.t_frame)
        _ctr["calls"] += 1
        _ctr["waste_sum"] += waste
        return raw - _lam * waste

    def _reset(self, _orig=orig_reset):
        vq.reset()
        state["steps"] = 0
        return _orig()

    env._reward_from_results = types.MethodType(_shaped, env)
    env.reset = types.MethodType(_reset, env)


def train_arm(arm: dict, episodes: int, train_sf: int, models_dir: Path):
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    sim = d6.build_sim(SCENARIO, DISTRIBUTION, train_sf)
    env = r175.build_train_env(sim, DISTRIBUTION, train_sf, TRAIN_PHI, SEED)
    counter = {"calls": 0, "waste_sum": 0.0}
    _install_shaping(env, arm["lam"], counter)
    config = PPOConfig()
    config.state_dim = r175.STATE_DIM_D6
    agent = CMAPPOAgent(config)
    t0 = time.time()
    rewards = train_cmappo(agent, env, num_episodes=episodes, verbose=False,
                           update_interval=50, early_stop_patience=0,
                           eval_window=50)
    wall = time.time() - t0
    models_dir.mkdir(parents=True, exist_ok=True)
    save_path = str(models_dir / f"cmappo_r222_{SCENARIO}_{arm['id']}.pt")
    agent.save(save_path)
    meta = {
        "schema_version": 1,
        "model_path": save_path,
        "probe": "R222 gateway virtual-queue shaping",
        "arm": arm["id"], "lam": arm["lam"],
        "scenario": SCENARIO, "distribution": DISTRIBUTION,
        "training_episodes": episodes, "subframes": train_sf,
        "reward_mode": "paper_e2e_deadline + vq-waste shaping",
        "seed": SEED, "wall_s": round(wall, 1),
        "shaping_calls": counter["calls"],
        "shaping_waste_sum": round(counter["waste_sum"], 1),
        "generated_at": datetime.now().isoformat(timespec="seconds"),
    }
    Path(save_path + ".metadata.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8")
    return agent, rewards, wall, counter


def load_agent(path: Path):
    config = PPOConfig()
    config.state_dim = r175.STATE_DIM_D6
    agent = CMAPPOAgent(config)
    agent.load(str(path))
    return agent


def eval_arm(agent, runs: int, eval_sf: int, cells) -> dict:
    out = {}
    for col, phi, phase_mode in cells:
        runs_out = r174.eval_cell(agent, SCENARIO, DISTRIBUTION, phi,
                                  phase_mode, True, True, SEED, runs, eval_sf)
        out[col] = {
            "e2e_runs": [r["e2e_success"][MAIN] for r in runs_out],
            "gb_runs": [r["gb_total_5g"] for r in runs_out],
        }
        out[col]["e2e_mean"] = float(np.mean(out[col]["e2e_runs"]))
        out[col]["gb_mean"] = float(np.mean(out[col]["gb_runs"]))
        print("  %-16s e2e=%8.1f gb=%8.1f" % (
            col, out[col]["e2e_mean"], out[col]["gb_mean"]), flush=True)
    return out


def _paired_ci(a: list, b: list):
    """paired diff a-b over runs: mean, halfwidth (t=2.776, df=4)."""
    diffs = [x - y for x, y in zip(a, b)]
    n = len(diffs)
    m = float(np.mean(diffs))
    if n < 2:
        return m, 0.0
    sd = float(np.std(diffs, ddof=1))
    return m, T_CRIT * sd / math.sqrt(n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--skip-train", action="store_true")
    args = ap.parse_args()

    if args.smoke:
        episodes, train_sf, runs, eval_sf = 15, 100, 1, 60
        cells = [EVAL_CELLS[1]]
        log_path = ROOT / "artifacts/legacy_5g/logs" / "r222_gateway_vq_shaping_probe_smoke.json"
    else:
        episodes, train_sf, runs, eval_sf = 150, 500, 5, 300
        cells = EVAL_CELLS
        log_path = ROOT / "artifacts/legacy_5g/logs" / "r222_gateway_vq_shaping_probe.json"

    models_dir = Path("artifacts/legacy_5g/models_budget_p1b") / "r222"
    log = {"probe": "R222 gateway virtual-queue shaping",
           "pre_registered": PREREG, "mode": "smoke" if args.smoke else "full",
           "scenario": SCENARIO, "arms": {}, "started_at":
           datetime.now().isoformat(timespec="seconds")}

    t_all = time.time()
    for arm in ARMS:
        print("[R222] arm %s (lam=%.2f)" % (arm["id"], arm["lam"]), flush=True)
        ckpt = models_dir / f"cmappo_r222_{SCENARIO}_{arm['id']}.pt"
        if arm["id"] == "A0":
            agent = load_agent(R221_A0_CKPT)
            rewards, wall = [], None
            counter = {"calls": -1, "waste_sum": -1}
            print("  reused R221 A0 checkpoint %s" % R221_A0_CKPT, flush=True)
        elif args.skip_train and ckpt.exists():
            agent = load_agent(ckpt)
            rewards, wall = [], None
            counter = {"calls": -1, "waste_sum": -1}
            print("  loaded checkpoint %s" % ckpt, flush=True)
        else:
            agent, rewards, wall, counter = train_arm(
                arm, episodes, train_sf, models_dir)
            print("  trained %d ep wall=%.0fs calls=%d waste_sum=%.1f" % (
                episodes, wall, counter["calls"], counter["waste_sum"]),
                flush=True)
        ev = eval_arm(agent, runs, eval_sf, cells)
        entry = {"lam": arm["lam"], "desc": arm["desc"], "eval": ev,
                 "train_wall_s": wall, "shaping": counter}
        if rewards:
            r50_first = float(np.mean(rewards[:50]))
            r50_last = float(np.mean(rewards[-50:]))
            entry["reward_first50"] = r50_first
            entry["reward_last50"] = r50_last
            entry["V0_rising"] = bool(r50_last > r50_first)
        log["arms"][arm["id"]] = entry

    verdicts = {}
    if not args.smoke:
        a0 = log["arms"]["A0"]["eval"]["phi0.75_aligned"]
        base = a0["e2e_mean"]
        v1 = True
        v2 = False
        diffs = {}
        for aid in ("A1", "A2"):
            arm_e2e = log["arms"][aid]["eval"]["phi0.75_aligned"]["e2e_runs"]
            m, hw = _paired_ci(arm_e2e, a0["e2e_runs"])
            diffs[aid] = {"mean": round(m, 2), "hw": round(hw, 2),
                          "lo": round(m - hw, 2), "hi": round(m + hw, 2)}
            if m - hw < -0.01 * base:
                v1 = False
            if m - hw > 0:
                v2 = True
        v0 = all(log["arms"][aid].get("V0_rising", False)
                 for aid in ("A1", "A2"))
        v0b = all(log["arms"][aid]["shaping"]["waste_sum"] > 0
                  for aid in ("A1", "A2"))
        verdicts = {
            "V0_rising_trained_arms": v0,
            "V0b_signal_nonzero": v0b,
            "V1_no_harm": v1,
            "V2_gain": v2,
            "V3_injection_justified": bool(v0 and v0b and v1 and v2),
            "paired_diffs_phi075_aligned": diffs,
            "a0_phi075_aligned_mean": base,
        }
    log["verdicts"] = verdicts
    log["wall_total_s"] = round(time.time() - t_all, 1)
    log_path.write_text(json.dumps(log, indent=2, ensure_ascii=False),
                        encoding="utf-8")
    print("[R222] verdicts: %s" % json.dumps(verdicts), flush=True)
    print("[R222] log -> %s" % log_path, flush=True)


if __name__ == "__main__":
    main()
