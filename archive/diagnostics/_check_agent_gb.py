"""Check what N_GB values the agent actually chooses across CGs."""
import numpy as np
from collections import deque
from pathlib import Path

from system_model_v3 import create_system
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

from collections import Counter
gb_choices = Counter()
ctu_choices = Counter()
rep_choices = Counter()
offset_choices = Counter()

print("Agent N_GB choices across 100 subframes (Heavy Poisson):")
print(f"{'SF':>4} | {'CG0':>4} | {'CG1':>4} | {'CG2':>4} | {'CG3':>4} | Sum")
print("-" * 45)

for sf in range(100):
    flows_data = fg.generate_flows(sf, 1000)
    if not flows_data:
        continue
    devices, flows = zip(*flows_data)
    devices = list(devices)
    flows = list(flows)

    actions, _, _ = agent.select_actions(observations, deterministic=True)
    action_dicts = agent.decode_actions(actions)

    gb_vals = [a['gb'] for a in action_dicts]
    ctu_vals = [a['ctu'] for a in action_dicts]
    rep_vals = [a['repetition'] for a in action_dicts]
    offset_vals = [a['offset'] for a in action_dicts]

    for v in gb_vals: gb_choices[v] += 1
    for v in ctu_vals: ctu_choices[v] += 1
    for v in rep_vals: rep_choices[v] += 1
    for v in offset_vals: offset_choices[v] += 1

    if sf < 20:
        print(f"{sf:>4} | {gb_vals[0]:>4} | {gb_vals[1]:>4} | {gb_vals[2]:>4} | {gb_vals[3]:>4} | {sum(gb_vals)}")

print(f"\n--- N_GB distribution (across all CGs, 100 subframes) ---")
for v in sorted(gb_choices.keys()):
    print(f"  N_GB={v}: {gb_choices[v]} times ({gb_choices[v]/4:.0f} subframes)")

print(f"\n--- N_CTU distribution ---")
for v in sorted(ctu_choices.keys()):
    print(f"  N_CTU={v}: {ctu_choices[v]} times")

print(f"\n--- N_r (repetition) distribution ---")
for v in sorted(rep_choices.keys()):
    print(f"  N_r={v}: {rep_choices[v]} times")

print(f"\n--- N_s (offset) distribution ---")
for v in sorted(offset_choices.keys()):
    print(f"  N_s={v}: {offset_choices[v]} times")
