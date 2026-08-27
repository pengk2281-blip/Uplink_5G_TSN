"""R105c: Why is MCG (agent-free!) different under cal vs fid tracks?

Hypothesis A: agent.select_actions / decode_actions CONSUMES numpy random
in the SAME subframe before the 3-access-scheme loop restores
rng_state_before_schemes. If it does, schemes that run AFTER
select_actions (which is ALL 3 of them) see DIFFERENT numpy state
because — wait — L756 does save state AFTER select_actions! That's
the bug!

Let's read the order:
  L740 agent.select_actions  <-- if this touches np.random
  ...
  L756 rng_state_before_schemes = np.random.get_state()  <-- saved AFTER
       the agent call
  L758 np.random.set_state(rng_state_before_schemes)

So if cal agent's select_actions consumed, say, 5 np draws and fid agent
consumed 3 draws, then at L756 the numpy state is ALREADY at different
positions depending on config_track, and L758 just restores to that
different position for all access schemes. The three access schemes run
on IDENTICAL numpy state per config_track, yes, but the state itself
is DIFFERENT between tracks (shifted by different agent draw counts).

This is exactly what R105b diagnosed!
=> Fix: MOVE L756 to BEFORE L740, and restore to THAT state before
each access scheme. Agent draw consumption then does not affect the
three schemes.

This probe confirms the ordering hypothesis by measuring the number
of numpy random calls in agent.select_actions (by diff of two states).
"""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import generate_paper_figures_v2 as g  # noqa: E402
from cmappo_v3 import CMAPPOAgent, PPOConfig  # noqa: E402

SEED = 42
N = 100  # one subframe
DISTRIBUTION = "beta"
SCENARIO = "light"
MODELS_DIR = str(ROOT / "models")
OUT = ROOT / "logs" / "r105c_isolation_hypothesis.json"


def state_advance(s1, s2):
    """Roughly count 'advances' by hashing; np random state is complex but
    we at least know if s1 == s2 or diff."""
    # state is tuple ('MT19937', keys, pos, has_gauss, cached_gauss)
    p1, p2 = s1[2], s2[2]
    k1, k2 = s1[1], s2[1]
    return {
        "pos": (int(p1), int(p2)),
        "identical": bool(np.array_equal(k1, k2) and p1 == p2),
        "pos_delta": int(p2) - int(p1),
    }


def main() -> int:
    g.seed_all(SEED)
    # build sim + agent exactly as run_fig8_schemes does for one subframe
    num_devices = g.scenario_devices(SCENARIO)
    params, channel_model, frame_structure, sic_decoder = g.create_system()
    params.gb_eligibility_model = "paper_algorithm"
    g._set_calibration_params(params, SCENARIO)
    config = PPOConfig()
    agent_cal = CMAPPOAgent(config)
    agent_cal.load(str(g.agent_model_path(MODELS_DIR, SCENARIO, DISTRIBUTION, "calibration")))

    # fresh fid
    g.seed_all(SEED)
    params2, cm2, fs2, sd2 = g.create_system()
    params2.gb_eligibility_model = "paper_algorithm"
    g._set_fidelity_params(params2)
    agent_fid = CMAPPOAgent(config)
    agent_fid.load(str(g.agent_model_path(MODELS_DIR, SCENARIO, DISTRIBUTION, "fidelity")))

    # For the same flow data (seeded FlowGenerator), count numpy draws
    # made inside agent.select_actions
    g.seed_all(SEED)
    fg = g.FlowGenerator(params, channel_model, num_devices, DISTRIBUTION,
                         g.paper_t_sub(DISTRIBUTION, SCENARIO))
    # create frameworks once (we won't call process_subframe; just measure
    # the agent step np consumption).
    from collections import deque
    history_length = 4
    params.num_cgs = params2.num_cgs = getattr(params, "num_cgs", 4)
    obs_history = [deque([np.zeros(5, dtype=np.float32)] * history_length,
                          maxlen=history_length)
                   for _ in range(params.num_cgs)]
    zero_obs = [np.zeros(5, dtype=np.float32) for _ in range(params.num_cgs)]
    observations = []
    for cg_id in range(params.num_cgs):
        obs_history[cg_id].append(zero_obs[cg_id])
        observations.append(np.concatenate(list(obs_history[cg_id])))
    # now one sf:
    s_pre_flowgen = np.random.get_state()
    flows_data = fg.generate_flows(0, 1)
    s_after_flowgen = np.random.get_state()

    # Measure CAL agent.select_actions draw consumption
    s_pre_cal = np.random.get_state()
    acts, _, _ = agent_cal.select_actions(observations, deterministic=True)
    _ = agent_cal.decode_actions(acts)
    s_post_cal = np.random.get_state()

    # Reset flowgen state to the same sf: re-seed, re-generate, fid agent
    g.seed_all(SEED)
    fg2 = g.FlowGenerator(params2, cm2, num_devices, DISTRIBUTION,
                          g.paper_t_sub(DISTRIBUTION, SCENARIO))
    obs_history2 = [deque([np.zeros(5, dtype=np.float32)] * history_length,
                           maxlen=history_length)
                    for _ in range(params2.num_cgs)]
    observations2 = []
    for cg_id in range(params2.num_cgs):
        obs_history2[cg_id].append(zero_obs[cg_id])
        observations2.append(np.concatenate(list(obs_history2[cg_id])))
    _f = fg2.generate_flows(0, 1)
    s_pre_fid = np.random.get_state()
    acts2, _, _ = agent_fid.select_actions(observations2, deterministic=True)
    _ = agent_fid.decode_actions(acts2)
    s_post_fid = np.random.get_state()

    out = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "ordering": (
            "In run_fig8_schemes: agent.select_actions @L740 happens "
            "BEFORE rng_state_before_schemes save @L756. If agent consumes "
            "np.random draws, then the 'before-schemes' baseline state is "
            "already shifted by different numbers of draws depending on "
            "the agent (cal vs fid), so SCG/MCG see a different channel."
        ),
        "single_sf_measurements": {
            "flowgen_draws_advance": state_advance(s_pre_flowgen, s_after_flowgen),
            "cal_agent_select+decode_advance": state_advance(s_pre_cal, s_post_cal),
            "fid_agent_select+decode_advance": state_advance(s_pre_fid, s_post_fid),
            "BROKEN_IF": (
                "cal_agent pos_delta != fid_agent pos_delta → MCG offset is "
                "caused by np state shifting unequally per track BEFORE "
                "scheme-level isolation. Fix: save baseline state "
                "rng_state_before_schemes BEFORE agent.select_actions "
                "@L740 and restore to that for each scheme."
            ),
        },
    }
    OUT.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))
    print(f"\nsaved {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
