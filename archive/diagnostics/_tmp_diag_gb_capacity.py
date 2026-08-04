"""Diagnose actual GB capacity and success rate in current Round 31 code."""
import numpy as np
import pickle
import sys
sys.path.insert(0, '.')

from reproduction.assumptions import DEFAULT_FIG67_ASSUMPTION_PROFILE
from reproduction.fig67 import make_sim_from_profile, paper_t_sub, scenario_devices
from simulation_v4 import FullSimulationV4
from mcg_gf_noma_v3 import create_mcg_frameworks, _reserved_ctu_capacity
from system_model_v3 import create_system

# 1. Check actual params
print("=" * 70)
print("1. Current SystemParameters for GB")
print("=" * 70)
sim = make_sim_from_profile(
    scenario_devices("heavy"),
    1000,
    "poisson",
    "heavy",
    paper_t_sub("poisson", "heavy"),
    DEFAULT_FIG67_ASSUMPTION_PROFILE,
)
params = sim.params
print(f"  gb_polling_ctus_per_reserved_slot = {params.gb_polling_ctus_per_reserved_slot}")
print(f"  gb_retransmission_timing = {params.gb_retransmission_timing}")
print(f"  gb_failure_filter = {params.gb_failure_filter}")
print(f"  ctu_allocation_mode = {params.ctu_allocation_mode}")
print(f"  num_rbs = {params.num_rbs}")
print(f"  T_frame = {params.T_frame}, T_CTU = {params.T_CTU}")
print(f"  total_ctus = {params.total_ctus}")
print(f"  cmappo_action_projection_mode = {getattr(params, 'cmappo_action_projection_mode', 'N/A')}")

# 2. Check base CG configs
print(f"\n2. Base CG configurations (from frame_structure):")
fs = sim.frame_structure
configs = fs.get_cg_configurations()
for c in configs:
    print(f"  CG{c['cg_id']}: start_offset={c['start_offset']}, mcg_ctu_slots={c['mcg_ctu_slots']}, "
          f"ctu_count={c['ctu_count']}, reserved={c['reserved_ctu_slots']}, "
          f"total_slot_count={c.get('total_slot_count', 'N/A')}")

# 3. Check GB capacity per CG with polling=1.0
print(f"\n3. GB capacity per CG (polling=1.0):")
total_cap = 0
for c in configs:
    cap = _reserved_ctu_capacity(
        params, c['reserved_ctu_slots'], c['ctu_count'],
        c['mcg_ctu_slots'], c.get('total_slot_count', 0)
    )
    total_cap += cap
    print(f"  CG{c['cg_id']}: reserved={c['reserved_ctu_slots']}, capacity={cap}")
print(f"  TOTAL base GB capacity = {total_cap} flows/subframe")

# 4. Run a short simulation to measure actual GB stats
print(f"\n4. Running 100-subframe simulation to measure actual GB stats...")
np.random.seed(42)

# Heavy Poisson with agent
from cmappo_v3 import CMAPPOAgent, PPOConfig
from pathlib import Path
model_path = Path("models/cmappo_heavy_poisson.pt")
agent = None
if model_path.exists():
    params.cmappo_action_projection_mode = "paper_dynamic_repetition"
    config = PPOConfig()
    agent = CMAPPOAgent(config)
    agent.load(str(model_path))
    print(f"  Loaded agent from {model_path}")

sim2 = make_sim_from_profile(
    scenario_devices("heavy"),
    100,
    "poisson",
    "heavy",
    paper_t_sub("poisson", "heavy"),
    DEFAULT_FIG67_ASSUMPTION_PROFILE,
)
sim2.params.cmappo_action_projection_mode = "paper_dynamic_repetition"

frameworks = create_mcg_frameworks(sim2.params, sim2.channel_model, sim2.frame_structure, sim2.sic_decoder)
fg = sim2.flow_generator

from collections import deque
history_length = 4
obs_history = [deque([np.zeros(5, dtype=np.float32)] * history_length, maxlen=history_length) for _ in range(params.num_cgs)]
observations = []
for cg_id in range(params.num_cgs):
    obs_history[cg_id].append(np.zeros(5, dtype=np.float32))
    observations.append(np.concatenate(list(obs_history[cg_id])))

total_gf_success = 0
total_gf_failed = 0
total_gb_attempted = 0
total_gb_success = 0
total_gb_failed = 0
total_gb_candidate = 0
total_flows = 0

# Track N_GB values
n_gb_values = []

for sf in range(100):
    flows_data = fg.generate_flows(sf, 100)
    if not flows_data:
        continue
    devices, flows = zip(*flows_data)
    devices = list(devices)
    flows = list(flows)
    total_flows += len(flows)

    if agent is not None:
        actions, _, _ = agent.select_actions(observations, deterministic=True)
        action_dicts = agent.decode_actions(actions)
        # Track N_GB
        for ad in action_dicts:
            n_gb_values.append(ad.get('gb', 0))
    else:
        action_dicts = None

    flows_copy = [f.__class__(**f.__dict__) for f in flows]
    results, stats = frameworks['gb_enhanced'].process_subframe(devices, flows_copy, sf, action_dicts)

    total_gf_success += stats.get('gf_success', 0)
    total_gf_failed += stats.get('gf_failed', 0)
    total_gb_attempted += stats.get('gb_attempted', 0)
    total_gb_success += stats.get('gb_success', 0)
    total_gb_failed += stats.get('gb_failed', 0)
    total_gb_candidate += stats.get('gb_candidate_failed', 0)

    # Update observations
    cg_stats = stats.get('cg_stats', {})
    eval_total_ctus = max(1, params.total_ctus)
    eval_total_flows = max(1, len(flows))
    observations = []
    for cg_id in range(params.num_cgs):
        if cg_stats and cg_id in cg_stats:
            cg = cg_stats[cg_id]
            obs = np.array([
                cg.get('collision_ctus', 0) / eval_total_ctus,
                cg.get('idle_ctus', 0) / eval_total_ctus,
                cg.get('singleton_ctus', 0) / eval_total_ctus,
                cg.get('success_flows', 0) / eval_total_flows,
                cg.get('failed_flows', 0) / eval_total_flows
            ], dtype=np.float32)
        else:
            obs = np.zeros(5, dtype=np.float32)
        obs_history[cg_id].append(obs)
        observations.append(np.concatenate(list(obs_history[cg_id])))

print(f"\n5. Actual GB stats over 100 subframes (Heavy Poisson, agent track):")
print(f"  Total flows:             {total_flows}")
print(f"  GF success:              {total_gf_success}")
print(f"  GF failed:               {total_gf_failed}")
print(f"  GB candidate (failed):   {total_gb_candidate}")
print(f"  GB attempted:            {total_gb_attempted}")
print(f"  GB success:              {total_gb_success}")
print(f"  GB failed:               {total_gb_failed}")
if total_gb_attempted > 0:
    print(f"  GB success rate:         {total_gb_success/total_gb_attempted*100:.1f}%")
if total_gf_success > 0:
    print(f"  GB benefit (5G-side):    {total_gb_success/total_gf_success*100:.2f}%")

# N_GB distribution
print(f"\n6. Agent N_GB action distribution:")
from collections import Counter
n_gb_counter = Counter(n_gb_values)
for k in sorted(n_gb_counter.keys()):
    print(f"  N_GB={k}: {n_gb_counter[k]} ({n_gb_counter[k]/len(n_gb_values)*100:.1f}%)")
print(f"  Mean N_GB: {np.mean(n_gb_values):.3f}")
