"""Copy only independent application definitions and register local evidence."""
import ast
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[3]
new = ROOT / 'r20_6g_tsn'
source = ROOT / 'reproduction/core/system_model_v3.py'
text = source.read_text(encoding='utf-8-sig')
tree = ast.parse(text)
blocks = []
names = []
for node in tree.body:
    keep = isinstance(node, ast.ClassDef) and node.name in {'FlowType', 'FlowConfig'}
    keep |= isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'FLOW_CONFIGS' for t in node.targets)
    if keep:
        start = min([node.lineno] + [x.lineno for x in getattr(node, 'decorator_list', [])])
        blocks.append('\n'.join(text.splitlines()[start-1:node.end_lineno]))
        names.append(getattr(node, 'name', 'FLOW_CONFIGS'))
header = '"""Inherited application profile from the original 5G-TSN reproduction.\nNot a universal Rel-20 requirement. No legacy radio model is imported.\n"""\nfrom dataclasses import dataclass\nfrom enum import Enum\n\n'
dest = new / 'inherited/flow_types.py'
dest.write_text(header + '\n\n'.join(blocks) + '\n', encoding='utf-8')
provenance = {'origin_baseline_commit': '195868f32a257aa4b94c29dd7924e263ce7604ea',
              'copied_from_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT).decode().strip(),
              'source_path': source.relative_to(ROOT).as_posix(),
              'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
              'copied_definitions': names,
              'copied_blocks_sha256': hashlib.sha256('\n\n'.join(blocks).encode()).hexdigest(),
              'destination_sha256': hashlib.sha256(dest.read_bytes()).hexdigest(),
              'scope': 'application classes, deadlines and priorities only; no radio or RL modules'}
(new / 'inherited/provenance.json').write_text(json.dumps(provenance, ensure_ascii=False, indent=2), encoding='utf-8')
standard_dir = ROOT / 'docs/literature/standards/selected_20260929'
files = ['38760-1-050_rm.txt', 'R1-2606929_TR update.txt', 'R2-2606038.txt', '38.760-3-060.txt', '38760-4-001.txt', '38914-k00.txt', '21916-g20.txt', '22870-k00.txt']
sources = [{'path': (standard_dir / f).relative_to(ROOT).as_posix(),
            'sha256': hashlib.sha256((standard_dir / f).read_bytes()).hexdigest()} for f in files]
profile = {'schema_version': 1, 'stage': 'preparation_only', 'checked_on': '2026-09-30',
           'source_files': sources,
           'inherited_application_profile': {'origin': 'original paper Table III/application configuration',
                                            'deadlines_ms': [1.0, 2.0, 5.0], 'is_rel20_requirement': False},
           'candidate_wireless_profiles': [{'name': 'InF_4GHz_TDD_study_candidate', 'carrier_frequency_ghz': 4.0,
                                            'subcarrier_spacing_khz': 30.0,
                                            'status': 'study_configuration_candidate_not_selected',
                                            'source': 'S01: TR38.760-1 working draft §5.2 and evaluation tables'}],
           'wireless': {'access_mechanism': None, 'scheduling_interval_ms': None,
                        'bandwidth_mhz': None, 'available_rb_budget': None, 'mcs_bler_model': None,
                        'ack_delay_ms': None, 'retransmission_policy': None, 'channel_model': None},
           'tsn': {'cqf_cycle_ms': None, 'batch_capacity_packets': None,
                   'phase_alignment_ms': None, 'forwarding_delay_ms': None},
           'traffic_and_observation': {'packet_size_bytes': None, 'periods_ms': None,
                                      'background_arrivals': None, 'timestamp_error_ms': None,
                                      'downstream_observation_policy': None},
           'planned_research': {'packet_local_service_state': 'release and latest-service time with application deadline',
                                'vq_guided_rl': 'reliability-adjusted auxiliary feedback; mathematical update pending',
                                'analysis_role': 'validation and mechanism explanation, not independent claimed innovation'},
           'legacy_reproduction_only': ['MCG-GF-NOMA', 'CTU collision/SIC', 'N_CTU/N_r/N_GB action head',
                                        'fixed -3 dB decoding threshold', 'original 8-tick/GB frame partition'],
           'readiness_rule': 'all required wireless/tsn/traffic_and_observation fields must be defined with evidence before wireless training'}
(new / 'configs').mkdir(exist_ok=True)
(new / 'configs/migration_profile.json').write_text(json.dumps(profile, ensure_ascii=False, indent=2), encoding='utf-8')
print('minimal inherited definitions and source-backed preparation profile created')
