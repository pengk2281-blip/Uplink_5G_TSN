"""Fix Fig.6/7 default track from 'agent' to 'static'."""
import re

p = 'reproduction/fig67.py'
with open(p, 'r', encoding='utf-8') as f:
    content = f.read()

# Fix run_case: change track default and docstring
old_run_case_sig = '    track: str = "agent",\n    models_dir: str = "models",\n    success_metric: str = "deadline_satisfied",\n) -> Dict[str, float]:'
new_run_case_sig = '    track: str = "static",\n    models_dir: str = "models",\n    success_metric: str = "deadline_satisfied",\n) -> Dict[str, float]:'

if old_run_case_sig in content:
    content = content.replace(old_run_case_sig, new_run_case_sig, 1)
    print("OK: run_case signature updated")
else:
    print("SKIP: run_case signature already static or not found")

# Fix compare_targets: change track default
old_cmp_sig = '    track: str = "agent",\n    models_dir: str = "models",\n    success_metric: str = "deadline_satisfied",\n) -> Dict:'
new_cmp_sig = '    track: str = "static",\n    models_dir: str = "models",\n    success_metric: str = "deadline_satisfied",\n) -> Dict:'

if old_cmp_sig in content:
    content = content.replace(old_cmp_sig, new_cmp_sig, 1)
    print("OK: compare_targets signature updated")
else:
    print("SKIP: compare_targets signature already static or not found")

# Update run_case docstring: replace Round 30 revert block with Round 46 fix
old_doc_start = '    """Run one Fig. 6/7 target case and return improvement metrics.\n\n    Round 30 revert'
new_doc_start = '''    """Run one Fig. 6/7 target case and return improvement metrics.

    Round 46 fix (2026-07-29): default track = "static" based on paper L2068-2077
    three-stage evaluation structure and empirical NormL1 (1000sf, 3 runs):
      - Static: NormL1=0.51, BeH=100.00% (PERFECT)
      - Agent:  NormL1=2.13, BeH=114.94% (overshoots)
    Paper stage 1 (L2068-2070) = framework evaluation = Fig.6/7 (static).
    Paper stage 3 (L2074-2077 "Finally") = CMA-PPO = Fig.11/12 (agent).
    L2079-2105 attributes Fig.6/7 improvement to GB mechanism, not CMA-PPO.
    With polling=4.0 (Round 40) + SIC (Round 42), static has sufficient capacity.

    Round 30 revert'''

if old_doc_start in content:
    content = content.replace(old_doc_start, new_doc_start, 1)
    print("OK: run_case docstring updated")
else:
    print("SKIP: run_case docstring pattern not found")

# Update compare_targets docstring
old_cmp_doc = '    """Run the four public Fig. 6/7 targets for one assumption profile.\n\n    Round 30 revert'
new_cmp_doc = '''    """Run the four public Fig. 6/7 targets for one assumption profile.

    Round 46 fix (2026-07-29): default track = "static" (see run_case docstring
    for paper L2068-2077 three-stage structure evidence and NormL1 comparison).

    Round 30 revert'''

if old_cmp_doc in content:
    content = content.replace(old_cmp_doc, new_cmp_doc, 1)
    print("OK: compare_targets docstring updated")
else:
    print("SKIP: compare_targets docstring pattern not found")

# Update track descriptions in run_case docstring
old_track_desc = '''    track="agent" (default): load trained CMA-PPO agent, use paper_dynamic_repetition
        (3D action space {N_CTU, N_r, N_GB}; P5-1 fix removed offset_head since
        start_offset is fixed to CG index i per Fig.3). Paper-faithful: the
        paper's GB retransmission mechanism requires CMA-PPO-configured N^GB_i
        to provide sufficient GB capacity (PoH 36.67% vs static 16.33%).
    track="static": fixed MCG config, no agent. Diagnostic baseline only.'''
new_track_desc = '''    track="static" (default): fixed MCG config per Fig.3, no agent.
        Paper-faithful for Fig.6/7 (framework evaluation, stage 1).
    track="agent": load trained CMA-PPO agent (3D action {N_CTU, N_r, N_GB}).
        Used for Fig.11/12 (stage 3) and diagnostic comparison.'''

if old_track_desc in content:
    content = content.replace(old_track_desc, new_track_desc, 1)
    print("OK: track description updated")
else:
    print("SKIP: track description pattern not found")

with open(p, 'w', encoding='utf-8') as f:
    f.write(content)
print("File saved.")
