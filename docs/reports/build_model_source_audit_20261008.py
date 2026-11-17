"""Source inventory only: never import or run a simulator or learner."""
import collections
import hashlib
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / 'r20_6g_tsn/artifacts/model_standard_source_audit_20261008'
REPORT = REPO / 'docs/reports/MODEL_STANDARD_SOURCE_AUDIT_20261008.md'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify():
    audit = read(OUT / 'audit.json')
    manifest = read(OUT / 'manifest.json')
    bad = [p for p, h in audit['input_bindings'].items() if sha(REPO / p) != h]
    bad += [p for p, h in manifest['outputs'].items() if sha(REPO / p) != h]
    assert not bad, bad
    assert len(audit['base_parameter_records']) == 81
    assert sum(audit['original_evidence_type_counts'].values()) == 81
    assert len(audit['registered_source_checks']) == 18
    assert all(row['hash_matches_registry'] for row in audit['registered_source_checks'])
    assert len({row['parameter'] for row in audit['base_parameter_records']}) == 81
    assert all(row['runtime_value_changed'] is False for row in audit['base_parameter_records'])
    print(json.dumps(dict(read_only=True, parameter_records=81, registered_sources=18,
                         hash_mismatches=0, new_training_steps=0, model_changed=False),
                     ensure_ascii=False))


def build():
    assert not OUT.exists(), 'Never overwrite an existing audit.'
    root = REPO / 'r20_6g_tsn'
    profile = read(root / 'configs/study_profile.json')
    registry = read(root / 'configs/source_registry.json')
    sources = {s['source_id']: s for s in registry}
    checks = []
    paths = {root / 'configs/study_profile.json', root / 'configs/source_registry.json',
             root / 'configs/migration_profile.json'}
    for source in registry:
        path = REPO / source['path']
        actual = sha(path)
        checks.append(dict(source_id=source['source_id'], path=source['path'],
                           expected_sha256=source['sha256'], actual_sha256=actual,
                           hash_matches_registry=actual == source['sha256']))
        assert actual == source['sha256'], source['source_id']
        paths.add(path)

    refs = {
        'R19_38211': dict(title='TS 38.211', version='19.4.0', release=19,
            url='https://www.etsi.org/deliver/etsi_ts/138200_138299/138211/19.04.00_60/ts_138211v190400p.pdf',
            checked='4.2/4.3/4.4 selected numerology/slot/RB; 5.3.1 OFDM timebase; DMRS component background'),
        'R19_38214': dict(title='TS 38.214', version='19.5.0', release=19,
            url='https://www.etsi.org/deliver/etsi_ts/138200_138299/138214/19.05.00_60/ts_138214v190500p.pdf',
            checked='6.1.2.1 S/L; 5.1.3.1-1 MCS12; 6.4 N2/d2,1/processingType2Enabled'),
        'R19_38212': dict(title='TS 38.212', version='19.4.0', release=19,
            url='https://www.etsi.org/deliver/etsi_ts/138200_138299/138212/19.04.00_60/ts_138212v190400p.pdf',
            checked='6.2.1 A<=3824 -> CRC16'),
        'R19_38213': dict(title='TS 38.213', version='19.5.0', release=19,
            url='https://www.etsi.org/deliver/etsi_ts/138200_138299/138213/19.05.00_60/ts_138213v190500p.pdf',
            checked='11.1 DL/UL/flexible symbol mechanism background; not a full TDD configuration certificate'),
        'R19_22104': dict(title='TS 22.104', version='19.2.0', release=19,
            url='https://www.etsi.org/deliver/etsi_ts/122100_122199/122104/19.02.00_60/ts_122104v190200p.pdf',
            checked='5.2-1 motion control row: 20byte/2ms transfer interval/2ms survival; not research SLA certification'),
        'R19_23501': dict(title='TS 23.501', version='19.8.0', release=19,
            url='https://www.etsi.org/deliver/etsi_ts/123500_123599/123501/19.08.00_60/ts_123501v190800p.pdf',
            checked='5.27/5.28 TSC/TSN architecture background; not implemented full stack'),
        'IEEE_CQF': dict(title='IEEE 802.1Qch project page', version='2017 project', release=None,
            url='https://grouper.ieee.org/groups/802/1/pages/802.1ch.html',
            checked='CQF mechanism origin and standard approval; not clause-by-clause conformance'),
        '3GPP_RELEASES': dict(title='3GPP Release status', version='accessed 2026-10-08', release=None,
            url='https://portal.3gpp.org/Home.aspx?SubTB=825&tbid=825',
            checked='Rel20 Open, Rel19 Frozen; version maintenance still possible'),
        '3GPP_FS6GR': dict(title='FS_6GR specifications', version='accessed 2026-10-08', release=20,
            url='https://portal.3gpp.org/Specifications.aspx?WiUid=1080072&q=1',
            checked='TR38.760-1/-2/-3/-4 and TR38.960 Draft'),
        '3GPP_6G_SCOPE': dict(title='3GPP Highlights Issue 10', version='June 2025', release=None,
            url='https://www.3gpp.org/images/newsletters/3GPP_Highlights_Issue_10_WEB.pdf',
            checked='Rel20 dual 5G-Advanced/6G study track; Rel21 normative 6G start; not latest timetable')}
    for ref in refs.values():
        ref.update(online_source_checked=True, checked_on='2026-10-08',
                   new_local_pdf_archived=False, full_protocol_conformance_verified=False)

    component_refs = {key: 'R19_38211' for key in (
        'subcarrier_spacing_khz', 'cyclic_prefix', 'frame_duration_ms', 'subframe_duration_ms',
        'symbols_per_slot', 'subcarriers_per_rb', 'physical_slot_ms',
        'rb_occupied_bandwidth_mhz', 'timebase_ticks_per_ms', 'symbol_lengths_ticks',
        'overhead_re_per_rb', 'dmrs_configuration_type', 'dmrs_symbols_per_transmission',
        'dmrs_cdm_groups_without_data', 'first_pusch_symbol_mode')}
    component_refs.update({key: 'R19_38214' for key in (
        'modulation_order', 'target_code_rate', 'nr_preparation_bound_ms',
        'ue_preparation_ms', 'ue_processing_capability', 'pusch_mapping_type',
        'transmission_symbols', 'ul_resource_calendar', 'preparation_application_model')})
    component_refs.update(tb_crc_bits='R19_38212', duplex='R19_38213',
                          tdd_symbol_directions='R19_38213', architecture='R19_23501',
                          cqf_cycle_ms='IEEE_CQF')
    records = []
    for name, original in profile['parameters'].items():
        source = sources.get(original['source_id'])
        kind = original['evidence_type']
        if kind == 'unknown':
            category = 'historical_placeholder_or_unimplemented_branch'
        elif kind in ('standard_explicit', 'standard_derived'):
            category = ('rel20_study_report_or_draft_not_normative_air_interface'
                        if original['source_id'] in ('STD_RAN1_050', 'STD_SCENARIO_38914_20000')
                        else 'rel16_NR_component_with_applicability_conditions')
        else:
            category = {'research_assumption': 'declared_research_choice',
                        'legacy_reused': 'inherited_paper_or_reproduction_configuration',
                        'literature_value': 'published_paper_configuration'}[kind]
        records.append(dict(parameter=name, original_record=original,
            source_title=source['title'] if source else None,
            source_status=source['document_status'] if source else None,
            audited_category=category, supplemental_component_reference=component_refs.get(name),
            source_reference_does_not_standardize_selected_value=kind not in ('standard_explicit', 'standard_derived'),
            rel20_frozen_6g_parameter_claim=False, runtime_value_changed=False,
            historical_null_superseded_by_later_interface=name in ('long_term_virtual_queue', 'rl_interface')))

    inspected = [
        'parameters.py', 'g2_models.py', 'env.py', 'model/config.py', 'model/timebase.py',
        'model/event_engine.py', 'model/radio_service.py', 'model/cqf_service.py',
        'configs/stage8c3c.json', 'configs/stage8c4n.json',
        'configs/STAGE8C4F_PROSPECTIVE_DEV_V2_FINAL.json',
        'structured_rl/contracts.py', 'structured_rl/adapter.py',
        'research/stage8c4n/runtime.py', 'research/stage8c4n/common.py',
        'docs/EVENT_CONTRACT.md', 'docs/STAGE4_EVENT_KERNEL.md',
        'docs/STAGE8C3_MIXED_FLOW_VQ_CONTRACT.md', 'docs/STAGE8C3C_TIMING_CONTRACT.md',
        'docs/STAGE8_FINAL_RL_METHOD_FREEZE.md', 'docs/G8_FORMAL_ADJUDICATION.md',
        'artifacts/mainline_post_trial_readiness_v1/decision.json']
    paths.update(root / p for p in inspected)
    paths.add(REPO / 'rl_training/stage8c4n_learning.py')
    bindings = {p.relative_to(REPO).as_posix(): sha(p) for p in sorted(paths)}
    audit = dict(id='MODEL-STANDARD-SOURCE-AUDIT-20261008', checked_on='2026-10-08',
        scope='source and selected component review; no simulator, training, held-out or full-stack certification',
        input_bindings=bindings, registered_source_checks=checks,
        original_evidence_type_counts=dict(collections.Counter(v['evidence_type'] for v in profile['parameters'].values())),
        base_parameter_records=records, supplemental_official_references=refs,
        inspected_active_configs={p: read(root / p) for p in (
            'configs/stage8c3c.json', 'configs/stage8c4n.json',
            'configs/STAGE8C4F_PROSPECTIVE_DEV_V2_FINAL.json')},
        supplementation=dict(class_A_business_row_reference='R19_22104',
            Class_A_deadline_1ms_research_choice=True, epsilon_A='1/10', epsilon_B='1/5',
            eta_A='1/10000', SLA_thresholds_are_research_choices=True,
            receiver_reporting_is_research_extension=True, O_H_VQ_and_PPO_are_research_methods=True),
        fallback_policy='Unfrozen 6G components: use verified mature R19 NR/TSC components, or explicitly versioned earlier Releases; preserve original source/numerics and label research choices.',
        limitations=['R19 comparison covers selected components only',
            'No calibrated channel or SINR-to-BLER mapping', 'RE budget is not exact NR TBS',
            'No full HARQ/CG/RRC/DCI/TSN translator protocol implementation',
            'No normative latency/SLA guarantee for research values',
            'Known historical 4N N2_tests.json exception not repaired or covered by source consistency claim'],
        accounting=dict(new_training_steps=0, simulator_runs=0, new_seeds=0,
            raw_certification_reads=0, frozen_files_modified=0, policy_updates=0),
        states=dict(G1_G7=True, G8_original=False, G8_claims_closure=True,
            training_permission=False, V3_created=False, Stage8C5_allowed=False))
    assert len(records) == 81
    assert sum(1 for row in records if row['audited_category'] == 'rel16_NR_component_with_applicability_conditions') == 8
    assert sum(1 for row in records if row['audited_category'] == 'rel20_study_report_or_draft_not_normative_air_interface') == 12
    OUT.mkdir(parents=True)
    with (OUT / 'audit.json').open('x', encoding='utf-8') as f:
        json.dump(audit, f, ensure_ascii=False, indent=2); f.write('\n')
    outputs = {p.relative_to(REPO).as_posix(): sha(p) for p in (REPORT, Path(__file__), OUT / 'audit.json')}
    with (OUT / 'manifest.json').open('x', encoding='utf-8') as f:
        json.dump(dict(outputs=outputs, role='audit integrity; not original G8 acceptance'),
                  f, ensure_ascii=False, indent=2); f.write('\n')
    verify()


if __name__ == '__main__':
    verify() if '--verify' in sys.argv else build()
