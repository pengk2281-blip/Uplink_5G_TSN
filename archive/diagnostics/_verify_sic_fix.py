"""Verify SIC fix is actually running — print SINR values from GB retransmission."""
import numpy as np
from collections import deque
from pathlib import Path

from system_model_v3 import create_system
from mcg_gf_noma_v3 import create_mcg_frameworks, GBEnhancedMCGGFNOMA
from cmappo_v3 import CMAPPOAgent, PPOConfig
from simulation_v4 import FlowGenerator
from generate_paper_figures_v2 import scenario_devices, paper_t_sub, _clone_flows
from simulation_v4 import _successful_transmission_count_within_deadline

np.random.seed(42)

params, channel_model, frame_structure, sic_decoder = create_system()
params.gb_eligibility_model = "paper_algorithm"
params.path_loss_model = "paper_eta"
params.cmappo_action_projection_mode = "paper_dynamic_repetition"

# Load agent
config = PPOConfig()
agent = CMAPPOAgent(config)
agent.load("models/cmappo_heavy_poisson.pt")

# Create framework
frameworks = create_mcg_frameworks(params, channel_model, frame_structure, sic_decoder)
gb_framework = frameworks['gb_enhanced']

# Check if the framework's _process_gb_retransmission_shared has been updated
import inspect
source = inspect.getsource(gb_framework._process_gb_retransmission_shared)
has_sic = 'SIC-based GB decoding' in source or 'gb_power_pairs' in source
print(f"SIC fix in _process_gb_retransmission_shared: {'YES' if has_sic else 'NO'}")
print(f"Source length: {len(source)} chars")
print()

# Run 5 subframes and print GB stats
num_devices = scenario_devices("heavy")
fg = FlowGenerator(params, channel_model, num_devices, "poisson", paper_t_sub("poisson", "heavy"))

history_length = 4
obs_history = [
    deque([np.zeros(5, dtype=np.float32)] * history_length, maxlen=history_length)
    for _ in range(params.num_cgs)
]
observations = []
for cg_id in range(params.num_cgs):
    obs_history[cg_id].append(np.zeros(5, dtype=np.float32))
    observations.append(np.concatenate(list(obs_history[cg_id])))

print("Running 5 subframes with GB stats:")
print(f"{'SF':>3} | {'GF_succ':>7} {'GF_fail':>7} | {'GB_att':>6} {'GB_succ':>7} {'GB_fail':>7} | {'N_GB':>5} {'N_r':>4} {'N_CTU':>6}")
print("-" * 75)

for sf in range(5):
    flows_data = fg.generate_flows(sf, 1000)
    if not flows_data:
        continue
    devices, flows = zip(*flows_data)
    devices = list(devices)
    flows = list(flows)

    actions, _, _ = agent.select_actions(observations, deterministic=True)
    action_dicts = agent.decode_actions(actions)

    n_gb_vals = [a['gb'] for a in action_dicts]
    n_r_vals = [a['repetition'] for a in action_dicts]
    n_ctu_vals = [a['ctu'] for a in action_dicts]

    flows_copy = _clone_flows(flows)
    tx_results, stats = gb_framework.process_subframe(devices, flows_copy, sf, action_dicts)

    cg_stats = stats.get('cg_stats', {})
    gf_succ = sum(cg.get('success_flows', 0) for cg in cg_stats.values())
    gf_fail = sum(cg.get('failed_flows', 0) for cg in cg_stats.values())
    gb_att = stats.get('gb_attempted', 0)
    gb_succ = stats.get('gb_success', 0)
    gb_fail = stats.get('gb_failed', 0)

    print(f"{sf:>3} | {gf_succ:>7} {gf_fail:>7} | {gb_att:>6} {gb_succ:>7} {gb_fail:>7} | "
          f"{np.mean(n_gb_vals):>5.1f} {np.mean(n_r_vals):>4.1f} {np.mean(n_ctu_vals):>6.1f}")

    # Update observations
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

# Also check the SCGGFNOMAWithGB class which has interference_powers=[]
print()
print("Checking SCGGFNOMAWithGB for same issue...")
import inspect
from mcg_gf_noma_v3 import SCGGFNOMAWithGB
scg_source = inspect.getsource(SCGGFNOMAWithGB)
if 'interference_powers=[]' in scg_source:
    print("  WARNING: SCGGFNOMAWithGB also has interference_powers=[] (line ~1275)")
