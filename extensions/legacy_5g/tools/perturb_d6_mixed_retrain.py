"""D6 (roadmap §5.2 D5-D8 first level / §4.4): structure-aware retraining on
mixed periodic + event traffic — "周期特征入观测 + 混合流重训".

Pre-registered expectations (roadmap §4.0 discipline - written BEFORE
running; reconcile after):

QUESTION:
  D5 (R157) showed a STATIC structure-aware MCG configuration
  (stagger+realloc) recovers 80.7% (heavy_beta) / 49.9% (heavy_poisson)
  of the R155 heavy phi=0.75 loss at fixed budget.  D6 asks: can the
  POLICY layer capture that mechanism headroom by (a) training on the
  mixed traffic distribution and (b) seeing an explicit per-CG
  PERIODIC-SCHEDULE feature in the observation?

MECHANISM (expected):
  R156 attribution: CMA-PPO fails on mixed traffic because its obs are
  per-CG COUNT statistics only — a periodic burst concentrated on the
  slot-0 CG is indistinguishable from an event burst at high load, and
  the training distribution (event-only) never contained the pattern.
  Adding one appended scalar per agent = "expected periodic arrivals on
  this agent's CG at the subframe about to be acted on" (the schedule is
  deterministic and known, exactly like TSN-side gating knows its
  periodic streams) makes the burst predictable; retraining on mixed
  traffic should let the policy shift its per-CG N_CTU budget toward the
  burst CG on burst subframes instead of spreading it uniformly.

OBSERVATION CHANGE (isolated):
  per-agent obs 20 = 5-dim counts (cc,sc,ic,suc,fail, paper order
  R110/R114) x 4-step history, + 1 appended schedule feature = 21.
  Feature append consumes NO RNG -> paired-by-construction with the
  no-feature control under the same seed/traffic.

ADOPTION THRESHOLDS (pre-registered; recovery defined exactly as D5:
  rec = (gb - gb_base) / (gb_phi0 - gb_base) * 100, where gb_base/phi0
  are the R155 static bs_decoded totals 2958/5409 (beta) and
  3053/7231 (poisson)):
  - "training story confirmed": D6-agent rec >= 0.5 x D5-mechanism rec
    on BOTH heavy scenarios (mechanism rec: beta 80.7%, poisson 49.9%
    => thresholds ~40.4% / ~25.0%, i.e. gb >= ~3947 / ~4096 at 300sf);
  - "partial": >= 0.25 x mechanism rec on both;
  - "weak (policy adds nothing over mechanism)": < 0.25 x on either.
  Control: production event-trained agent (R136) evaluated on the same
  mixed traffic/seed must stay near R156 levels (rec ~0-10%) — validates
  the env-level harness before trusting D6-agent gains.

RNG / CONFIRMATION DISCIPLINE:
  seed_all(seed+run) per cell; torch.manual_seed at training start;
  calibration-track recipe (same make_sim_from_profile + _set_calibration_
  params + paper_dynamic_repetition as reproduction/entrypoints/train_cmappo_aligned.py).
  Models saved as artifacts/legacy_5g/models/cmappo_*_d6phi<NN>[ _stg].pt (+ .metadata.json
  sidecar, gitignored) — production models never touched.
  bs_decoded eval via deterministic env roll-out (reward mode = unique
  decoded flows per subframe; feature append & no-feature control share
  identical traffic per seed).

Outputs: artifacts/legacy_5g/logs/perturb_D6_mixed_retrain.json + printed table.
Read-only probe of production code (subclass + local env only).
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
import os
import random
import sys
import time
from datetime import datetime
from pathlib import Path

os.environ.setdefault(
    "MPLCONFIGDIR",
    str(Path(os.environ.get("TEMP", "/tmp")) / "mplcache_d6"),
)

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from reproduction.entrypoints import generate_paper_figures_v2 as gp  # noqa: E402
from reproduction.core.cmappo_v3 import CMAPPOAgent, PPOConfig, train_cmappo  # noqa: E402
from reproduction import fig67  # noqa: E402
from reproduction.core.simulation_v4 import CMAEnvironment  # noqa: E402

# ---- reuse the D5 mixed generator (extensions/legacy_5g/tools/ is not a package) ----
_d5_path = tool_path("perturb_d5_period_reservation.py")
_d5_spec = importlib.util.spec_from_file_location("perturb_d5_probe", _d5_path)
d5 = importlib.util.module_from_spec(_d5_spec)
assert _d5_spec.loader is not None
_d5_spec.loader.exec_module(d5)
D5MixedFlowGenerator = d5.D5MixedFlowGenerator

BASE_OBS_DIM = 20          # 5-dim counts x history_length=4
FEATURE_DIM = 1            # appended per-CG expected periodic arrivals
STATE_DIM_D6 = BASE_OBS_DIM + FEATURE_DIM
EVAL_SUBFRAMES = 300
SEED = 42

# R155 static-track bs_decoded totals (artifacts/legacy_5g/logs/perturb_C_mixed.json, phi 0 / 0.75)
R155_GB = {
    "heavy_beta": {"phi0": 5409, "base": 2958},
    "heavy_poisson": {"phi0": 7231, "base": 3053},
}


def _load_d5_srp():
    """Best static mechanism cell (SRp) gb from the D5 evidence log."""
    p = ROOT / "artifacts/legacy_5g/logs" / "perturb_D5_period_reservation.json"
    if not p.exists():
        return {}
    data = json.loads(p.read_text(encoding="utf-8"))
    out = {}
    for key in ("heavy_beta", "heavy_poisson"):
        cell = data.get("cells", {}).get(key, {}).get("SRp", {})
        out[key] = float(cell.get("gb_total", 0.0))
    return out


class PeriodEnv(CMAEnvironment):
    """CMAEnvironment + optional mixed generator + optional schedule feature.

    use_features=True appends one scalar per agent: the expected number of
    periodic arrivals on that agent's CG at the subframe the agent is about
    to act on (period classes {1,2,5} -> ES/CL/LA; class slot = stagger
    mapping or 0; slot -> CG via assign_cg_to_flow).  The append is pure
    vector math (no RNG), so a use_features=False control under the same
    seed sees bit-identical traffic.
    """

    def __init__(self, *args, phi: float = 0.0, stagger: bool = False,
                 flow_generator=None, use_features: bool = True, **kwargs):
        super().__init__(*args, **kwargs)
        self.phi = float(phi)
        self.stagger = bool(stagger)
        self.use_features = bool(use_features)
        if flow_generator is not None:
            self.flow_generator = flow_generator
        self._class_counts = {1: 0, 2: 0, 5: 0}
        for p in getattr(self.flow_generator, "_device_periods", {}).values():
            self._class_counts[int(p)] += 1
        self._slot_by_period = {1: 0, 2: 1, 5: 2} if self.stagger else {1: 0, 2: 0, 5: 0}
        self._cg_of_slot = {0: 1, 1: 2, 2: 3}  # assign_cg_to_flow: else -> 0

    def expected_periodic_on_cg(self, sf: int, cg_id: int) -> float:
        total = 0
        for period, count in self._class_counts.items():
            if count <= 0 or sf % period != 0:
                continue
            slot = self._slot_by_period[period]
            if self._cg_of_slot.get(slot, 0) == cg_id:
                total += count
        return float(total)

    def _decorate(self, obs_list, sf):
        if not self.use_features:
            return list(obs_list)
        out = []
        for cg_id, obs in enumerate(obs_list):
            feat = np.asarray([self.expected_periodic_on_cg(sf, cg_id)],
                              dtype=np.float32)
            out.append(np.concatenate([np.asarray(obs, dtype=np.float32), feat]))
        return out

    def reset(self):
        obs = super().reset()
        return self._decorate(obs, self.current_subframe)

    def step(self, action_dicts):
        obs, reward, done, info = super().step(action_dicts)
        return self._decorate(obs, self.current_subframe), reward, done, info


def build_sim(scenario: str, distribution: str, num_subframes: int):
    sim = fig67.make_sim_from_profile(
        fig67.scenario_devices(scenario), num_subframes, distribution,
        scenario, fig67.paper_t_sub(distribution, scenario), "paper_public")
    gp._set_calibration_params(sim.params, scenario)
    sim.params.cmappo_action_projection_mode = "paper_dynamic_repetition"
    return sim


def build_env(sim, distribution: str, episode_subframes: int, phi: float,
              stagger: bool, use_features: bool, reward_mode: str):
    gen = D5MixedFlowGenerator.from_generator(sim.flow_generator, phi,
                                              stagger=stagger)
    return PeriodEnv(
        sim.params, sim.channel_model, sim.frame_structure, sim.sic_decoder,
        num_devices=sim.num_devices, distribution=distribution,
        total_subframes=episode_subframes, t_sub=sim.t_sub,
        reward_mode=reward_mode, use_gb=True,
        phi=phi, stagger=stagger, flow_generator=gen,
        use_features=use_features,
    )


def model_tag(scenario: str, distribution: str, phi: float,
              stagger: bool) -> str:
    return (f"{scenario}_{distribution}_d6phi{int(round(phi * 100))}"
            f"{'_stg' if stagger else ''}")


def make_d6_config() -> PPOConfig:
    config = PPOConfig()
    config.state_dim = STATE_DIM_D6
    return config


def load_agent(path: str, state_dim: int):
    config = PPOConfig()
    config.state_dim = state_dim
    agent = CMAPPOAgent(config)
    agent.load(path)
    return agent


def train_d6(scenario: str, distribution: str, num_episodes: int,
             train_sf: int, phi: float, stagger: bool, seed: int,
             early_stop: int, eval_window: int, models_dir: str):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    sim = build_sim(scenario, distribution, train_sf)
    env = build_env(sim, distribution, train_sf, phi, stagger,
                    use_features=True, reward_mode="paper_e2e_deadline")
    agent = CMAPPOAgent(make_d6_config())
    t0 = time.time()
    rewards = train_cmappo(agent, env, num_episodes=num_episodes,
                           verbose=True, update_interval=50,
                           early_stop_patience=early_stop,
                           eval_window=eval_window)
    wall = time.time() - t0
    tag = model_tag(scenario, distribution, phi, stagger)
    os.makedirs(models_dir, exist_ok=True)
    save_path = str(Path(models_dir) / f"cmappo_{tag}.pt")
    agent.save(save_path)
    metadata = {
        "schema_version": 1,
        "model_path": save_path,
        "distribution": distribution,
        "scenario": scenario,
        "config_track": "calibration",
        "purpose": "D6 mixed-traffic structure-aware retrain (roadmap A)",
        "phi": phi,
        "stagger": stagger,
        "state_dim": STATE_DIM_D6,
        "feature_dim": FEATURE_DIM,
        "training_episodes": num_episodes,
        "subframes": train_sf,
        "reward_mode": "paper_e2e_deadline",
        "action_projection_mode": "paper_dynamic_repetition",
        "seed": seed,
        "early_stop_patience": early_stop,
        "eval_window": eval_window,
        "wall_s": round(wall, 1),
        "generated_at": datetime.now().isoformat(timespec="seconds"),
    }
    Path(save_path + ".metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8")
    return tag, save_path, rewards


def eval_agent(agent, scenario: str, distribution: str, phi: float,
               stagger: bool, use_features: bool, seed: int,
               num_runs: int, eval_sf: int):
    totals = []
    for run in range(num_runs):
        rs = seed + run
        random.seed(rs)
        np.random.seed(rs)
        torch.manual_seed(rs)
        sim = build_sim(scenario, distribution, eval_sf)
        env = build_env(sim, distribution, eval_sf, phi, stagger,
                        use_features=use_features, reward_mode="bs_decoded")
        obs = env.reset()
        total = 0.0
        for _ in range(eval_sf):
            actions, _, _ = agent.select_actions(obs, deterministic=True)
            obs, reward, done, _ = env.step(agent.decode_actions(actions))
            total += float(reward)
            if done:
                break
        totals.append(total)
    return totals


def main() -> int:
    ap = argparse.ArgumentParser(
        description="D6: structure-aware retraining on mixed traffic")
    ap.add_argument("--scenarios", nargs="+",
                    default=["heavy_beta", "heavy_poisson"])
    ap.add_argument("--episodes", type=int, default=300)
    ap.add_argument("--train-sf", type=int, default=1000)
    ap.add_argument("--eval-sf", type=int, default=EVAL_SUBFRAMES)
    ap.add_argument("--phi", type=float, default=0.75)
    ap.add_argument("--stagger", action="store_true",
                    help="train/eval on class-staggered periodic slots (D5 Srp/SRp lever)")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--early-stop", type=int, default=0)
    ap.add_argument("--eval-window", type=int, default=50)
    ap.add_argument("--eval-runs", type=int, default=3)
    ap.add_argument("--models-dir", default="artifacts/legacy_5g/models")
    ap.add_argument("--skip-train", action="store_true",
                    help="evaluate existing d6 models without retraining")
    ap.add_argument("--skip-eval", action="store_true")
    ap.add_argument("--no-control", action="store_true",
                    help="skip production-agent control eval")
    ap.add_argument("--smoke", action="store_true",
                    help="tiny run: 2 episodes x 120 sf, 1 eval run")
    args = ap.parse_args()

    if args.smoke:
        args.scenarios = ["heavy_beta"]
        args.episodes = 2
        args.train_sf = 120
        args.eval_sf = 120
        args.eval_runs = 1
        args.early_stop = 0

    phi = args.phi
    stagger = args.stagger
    d5_srp = _load_d5_srp()
    out = {
        "protocol": {
            "phi": phi, "stagger": stagger, "seed": args.seed,
            "train_sf": args.train_sf, "eval_sf": args.eval_sf,
            "episodes": args.episodes, "eval_runs": args.eval_runs,
            "state_dim": STATE_DIM_D6, "feature_dim": FEATURE_DIM,
            "r155_phi0": {k: v["phi0"] for k, v in R155_GB.items()},
            "r155_base": {k: v["base"] for k, v in R155_GB.items()},
            "d5_srp_static_gb": d5_srp,
        },
        'models': {},
    }

    for key in args.scenarios:
        scenario, distribution = key.split("_", 1)
        ref = R155_GB[key]
        phi0, base = ref["phi0"], ref["base"]
        loss = phi0 - base
        mech_gb = d5_srp.get(key)
        mech_rec = None
        if mech_gb:
            mech_rec = (mech_gb - base) / loss * 100.0
        tag = model_tag(scenario, distribution, phi, stagger)
        model_path = str(Path(args.models_dir) / f"cmappo_{tag}.pt")
        entry = {"tag": tag, "model_path": model_path}
        rewards = None

        if not args.skip_train:
            print(f"\n=== D6 training: {key} (phi={phi}, stagger={stagger}) ===",
                  flush=True)
            tag2, save_path, rewards = train_d6(
                scenario, distribution, args.episodes, args.train_sf, phi,
                stagger, args.seed, args.early_stop, args.eval_window,
                args.models_dir)
            entry["trained"] = True
            entry["save_path"] = save_path
            if rewards:
                entry["reward_first10_mean"] = float(np.mean(rewards[:10]))
                entry["reward_last10_mean"] = float(np.mean(rewards[-10:]))
                entry["reward_late_vs_early"] = float(
                    np.mean(rewards[-10:]) - np.mean(rewards[:10]))
        else:
            if not Path(model_path).exists():
                print(f"[warn] model not found, skipping {key}: {model_path}")
                continue

        # ---- D6 feature-agent eval ----
        if not args.skip_eval:
            d6_agent = load_agent(model_path, STATE_DIM_D6)
            totals = eval_agent(d6_agent, scenario, distribution, phi,
                                stagger, True, args.seed,
                                args.eval_runs, args.eval_sf)
            mean = float(np.mean(totals))
            rec = (mean - base) / loss * 100.0
            entry["d6_gb_mean"] = mean
            entry["d6_gb_runs"] = totals
            entry["d6_recovery_pct"] = rec
            entry["d6_mech_capture"] = (rec / mech_rec if mech_rec else None)

            # ---- production-agent control (no feature, same traffic) ----
            if not args.no_control:
                ctrl_path = str(Path(args.models_dir) /
                                f"cmappo_{scenario}_{distribution}.pt")
                if Path(ctrl_path).exists():
                    ctrl = load_agent(ctrl_path, BASE_OBS_DIM)
                    ctrl_totals = eval_agent(
                        ctrl, scenario, distribution, phi, stagger,
                        False, args.seed, args.eval_runs,
                        args.eval_sf)
                    ctrl_mean = float(np.mean(ctrl_totals))
                    ctrl_rec = (ctrl_mean - base) / loss * 100.0
                    entry["ctrl_gb_mean"] = ctrl_mean
                    entry["ctrl_gb_runs"] = ctrl_totals
                    entry["ctrl_recovery_pct"] = ctrl_rec
                else:
                    entry["ctrl_note"] = (f"production model missing: "
                                          f"{ctrl_path} (R136 .pt cleaned "
                                          f"2026-09-02; control skipped)")

            out['models'][key] = entry
            print(f"\n{key} (phi={phi}): "
                  f"d6_gb={mean:.0f} recovery={rec:+.1f}% "
                  f"(mech SRp={mech_rec if mech_rec is not None else float('nan'):.1f}% "
                  f"gb={mech_gb if mech_gb is not None else float('nan'):.0f}) "
                  f"runs={[round(t, 1) for t in totals]}", flush=True)
            if "ctrl_gb_mean" in entry:
                print(f"    control prod-agent: gb={entry['ctrl_gb_mean']:.0f} "
                      f"recovery={entry['ctrl_recovery_pct']:+.1f}%", flush=True)

    # ---- verdict vs pre-registered thresholds ----
    verdicts = {}
    for key, e in out['models'].items():
        if "d6_recovery_pct" not in e or e.get("d6_mech_capture") is None:
            verdicts[key] = "no-mech-baseline (eval only)"
            continue
        cap = e["d6_mech_capture"]
        verdicts[key] = ("story-confirmed" if cap >= 0.5 else
                         "partial" if cap >= 0.25 else "weak")
    if args.skip_eval:
        verdicts = {k: "eval skipped" for k in out['models']}
    out["verdicts"] = verdicts
    for k, v in verdicts.items():
        print(f"verdict {k}: {v}", flush=True)

    out_path = ROOT / "artifacts/legacy_5g/logs" / "perturb_D6_mixed_retrain.json"
    out_path.write_text(json.dumps(out, indent=1, default=str),
                        encoding="utf-8")
    print(f"\nevidence -> {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
