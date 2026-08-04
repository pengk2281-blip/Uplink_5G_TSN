"""Check ACTUAL N_GB values after projection (reserved_ctu_slots ≤ start_offset)."""
import numpy as np
from collections import deque
from pathlib import Path

from system_model_v3 import create_system
from mcg_gf_noma_v3 import project_cg_action_configs
from cmappo_v3 import CMAPPOAgent, PPOConfig
from simulation_v4 import FlowGenerator
from generate_paper_figures_v2 import scenario_devices, paper_t_sub

np.random.seed(42)

params, channel_model, frame_structure, sic_decoder = create_system()
params.gb_eligibility_model = "paper_algorithm"
params.path_loss_model = "paper_eta"
params.cmappo_action_projection_mode = "paper_dynamic_repetition"

config = PPOConfig()
agent = CMAPPOAgent(config)
agent.load("models/cmappo_heavy_poisson.pt")

fg = FlowGenerator(params, channel_model, scenario_devices("heavy"), "poisson",
                    paper_t_sub("poisson", "heavy"))

history_length = 4
obs_history = [
    deque([np.zeros(5, dtype=np.float32)] * history_length, maxlen=history_length)
    for _ in range(params.num_cgs)
]
observations = []
for cg_id in range(params.num_cgs):
    obs_history[cg_id].append(np.zeros(5, dtype=np.float32))
    observations.append(np.concatenate(list(obs_history[cg_id])))

print("Agent actions → Projected configs (Heavy Poisson)")
print(f"{'SF':>4} | {'CG':>3} | {'raw_gb':>6} | {'offset':>6} | {'proj_reserved':>13} | {'proj_ctu':>8} | {'proj_rep':>8}")
print("-" * 70)

total_gb_capacity = 0
for sf in range(5):
    flows_data = fg.generate_flows(sf, 1000)
    if not flows_data:
        continue
    devices, flows = zip(*flows_data)
    devices = list(devices)
    flows = list(flows)

    actions, _, _ = agent.select_actions(observations, deterministic=True)
    action_dicts = agent.decode_actions(actions)

    projected = project_cg_action_configs(
        params, frame_structure, action_dicts, "paper_dynamic_repetition"
    )

    sf_gb = 0
    for cg_id, proj in enumerate(projected):
        raw_gb = action_dicts[cg_id]['gb']
        offset = proj['start_offset']
        reserved = proj['reserved_ctu_slots']
        ctu = proj['ctu_count']
        rep = proj['max_repetitions']
        sf_gb += reserved
        print(f"{sf:>4} | {cg_id:>3} | {raw_gb:>6} | {offset:>6} | {reserved:>13} | {ctu:>8} | {rep:>8}")

    total_gb_capacity += sf_gb
    print(f"      Total reserved (GB capacity): {sf_gb}")

print(f"\nAvg GB capacity per subframe: {total_gb_capacity/5:.1f}")
print(f"Base CG configs (from frame_structure):")
for i, cfg in enumerate(frame_structure.get_cg_configurations()):
    print(f"  CG{i}: start_offset={cfg['start_offset']}, mcg_ctu_slots={cfg['mcg_ctu_slots']}, "
          f"reserved_ctu_slots={cfg['reserved_ctu_slots']}, max_repetitions={cfg['max_repetitions']}")
