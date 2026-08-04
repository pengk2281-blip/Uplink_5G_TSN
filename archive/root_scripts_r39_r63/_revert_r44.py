"""Revert Round 44 changes to restore R43 state (d^-4 + -132 dBm total noise)."""

import re

# Revert assumptions.py
with open('reproduction/assumptions.py', 'r', encoding='utf-8') as f:
    content = f.read()

# Revert path_loss_exponent
content = content.replace(
    '"path_loss_exponent": 2.0,  # Round 44 fix (2026-07-29): FSPL d^-2 per paper L845-846',
    '"path_loss_exponent": 4.0,  # eta=2 in L_m^eta -> d^-4 (urban macro, ref [31])'
)

# Revert noise_power_dbm in core interpretations
content = content.replace(
    '"noise_power_dbm": -73.43,  # Round 44: derived from N0=-132 dBm/Hz PSD',
    '"noise_power_dbm": -132.0,'
)

# Revert unpublished_assumptions
content = content.replace(
    '"unpublished_assumptions": [],  # Round 44: FSPL implies eta=1 (d^-2), no longer unpublished',
    '"unpublished_assumptions": ["eta"],'
)

with open('reproduction/assumptions.py', 'w', encoding='utf-8') as f:
    f.write(content)
print('assumptions.py reverted')

# Revert simulation_v4.py
with open('simulation_v4.py', 'r', encoding='utf-8') as f:
    content = f.read()

content = content.replace(
    'path_loss_exponent: float = 2.0,  # Round 44: FSPL d^-2 (paper L845-846)',
    'path_loss_exponent: float = 4.0,  # eta=2 in L_m^eta -> d^-4 (urban macro)'
)

# Revert CLI default
content = content.replace(
    "default=2.0,\n                       help='path_loss_exponent'",
    "default=4.0,\n                       help='path_loss_exponent'"
)

with open('simulation_v4.py', 'w', encoding='utf-8') as f:
    f.write(content)
print('simulation_v4.py reverted')

# Also update noise_power_dbm comment in system_model_v3.py
with open('system_model_v3.py', 'r', encoding='utf-8') as f:
    content = f.read()

content = content.replace(
    'noise_power_dbm: float = -132.0        # Round 44: N0 = -132 dBm/Hz (PSD, Table III)',
    'noise_power_dbm: float = -132.0        # N0 = -132 dBm total per-RB noise (Table III)'
)
content = content.replace(
    'noise_psd_dbm_hz: float = -132.0       # Round 44: N0 as PSD per paper L925-927',
    'noise_psd_dbm_hz: float = -132.0       # Kept for reference; N0 treated as total (not PSD)'
)

with open('system_model_v3.py', 'w', encoding='utf-8') as f:
    f.write(content)
print('system_model_v3.py noise comment updated')

print('\nAll Round 44 changes reverted to R43 state (d^-4 + -132 dBm total)')
