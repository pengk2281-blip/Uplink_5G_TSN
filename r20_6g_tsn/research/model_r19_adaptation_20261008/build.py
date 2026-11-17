"""Create successor provenance files without rewriting the frozen baseline."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / 'r20_6g_tsn'
OUT = BASE / 'artifacts/model_r19_adaptation_20261008'
PROFILE = BASE / 'configs/study_profile_r19_20261008.json'
REGISTRY = BASE / 'configs/source_registry_r19_20261008.json'
MIXED = BASE / 'configs/mixed_model_basis_r19_20261008.json'

def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def write_new(path, value):
    if path.exists():
        raise FileExistsError(f'preserve existing artifact: {path}')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')

def build():
    original = read(BASE / 'configs/study_profile.json')
    sources = read(BASE / 'configs/source_registry.json')
    retrieval = read(BASE / 'docs/standards_adaptation_20261008/sources/retrieval.json')
    new_sources = {}
    for d in retrieval['documents']:
        number = d['specification'].replace('TS ', '').replace('.', '')
        sid = 'STD_R19_' + number + '_' + d['version'].replace('.', '_')
        source = dict(source_id=sid, title=d['specification'], version=d['version'],
                      kind='3gpp', document_status='Published specification in frozen Release 19; maintenance allowed',
                      path=d['path'], sha256=d['sha256'], url=d['url'], retrieved_on='2026-10-08')
        sources.append(source)
        new_sources[number] = source
    profile = deepcopy(original)
    profile.update(checked_on='2026-10-08', stage='successor_R19_component_provenance',
                   adaptation_id='MODEL-R19-20261008', historical_profile='r20_6g_tsn/configs/study_profile.json')
    profile['r19_applicability'] = dict(
        sbfd_enabled=False, multi_panel_sTx_2Panel=False, transport_blocks_per_pusch=1,
        dmrs_TypeEnh=False, ntn_enabled=False, pusch_repetition_type='A_single_transmission',
        inter_slot_cover_code_enabled=False, mcs_table='5.1.3.1-1',
        other_mcs_table_selectors_enabled=False,
        preparation_origin='research reuse after generation/failed feedback; standard bound originates at PDCCH end',
        capacity_scope='RE budget abstraction; not full NR TBS/encoder',
        configuration_scope='selected compatible components; not full RRC/DCI certification')
    direct = {'STD_NR_38211_1640':'38211','STD_NR_38212_1640':'38212',
              'STD_NR_38213_1640':'38213','STD_NR_38214_1640':'38214'}
    locators = {
        'physical_slot_ms':('38211','§4.2/Table 4.2-1; §4.3.2/Table 4.3.2-1'),
        'subcarrier_spacing_khz':('38211','§4.2/Table 4.2-1; selected mu=1'),
        'cyclic_prefix':('38211','§4.2/Table 4.2-1; selected normal CP'),
        'frame_duration_ms':('38211','§4.3.1'),
        'subframe_duration_ms':('38211','§4.3.1'),
        'symbols_per_slot':('38211','§4.3.2/Table 4.3.2-1'),
        'subcarriers_per_rb':('38211','§4.4.4.1'),
        'rb_occupied_bandwidth_mhz':('38211','§4.2 and §4.4.4.1; 12*30 kHz'),
        'timebase_ticks_per_ms':('38211','§4.1 and §5.3.1; tick=64 Tc'),
        'symbol_lengths_ticks':('38211','§5.3.1; normal CP mu=1; long CP at subframe symbols 0,14'),
        'overhead_re_per_rb':('38211','§6.4.1.1.3; ordinary type-1 DMRS, dmrs-TypeEnh disabled, one CDM group'),
        'modulation_order':('38214','§6.1.4.1; Table 5.1.3.1-1 row 12, selected table-1 conditions'),
        'target_code_rate':('38214','§6.1.4.1; Table 5.1.3.1-1 row 12'),
        'nr_preparation_bound_ms':('38214','§6.4/Table 6.4-2; N2=5.5, d2,1=1, d2=d3=d4=0; switching/extension zero'),
        'tb_crc_bits':('38212','§6.2.1; UL-SCH A<=3824'),
        'duplex':('38213','§11.1; selected ordinary TDD/flexible-symbol study plan, SBFD disabled')}
    changes = []
    for key, record in profile['parameters'].items():
        old = original['parameters'][key]
        if key in locators:
            number, clause = locators[key]
        elif record['source_id'] in direct:
            number, clause = direct[record['source_id']], record['clause']
        else:
            continue
        s = new_sources[number]
        record.update(source_id=s['source_id'], version=s['version'], clause=clause)
        if key == 'duplex':
            record['evidence_type'] = 'research_assumption'
            record['assumption_reason'] = 'TDD is a supported mode selected for this study; the local G/U/D calendar is not a normative universal pattern.'
        if key in ('subcarrier_spacing_khz','cyclic_prefix'):
            record['assumption_reason'] = 'Select the supported mu=1 normal-CP row; not a universal 6G numerology.'
        changes.append(dict(parameter=key, old_source=old['source_id'], old_version=old['version'],
                            new_source=s['source_id'], new_version=s['version'], clause=clause,
                            numerical_value_changed=old['value'] != record['value']))
    mixed = dict(id='MIXED-MODEL-R19-20261008', settings=read(BASE/'configs/stage8c3c.json'),
                 historical_settings='r20_6g_tsn/configs/stage8c3c.json',
                 provenance={
                     'A.payload_period_survival':dict(source_id=new_sources['22104']['source_id'],
                         version='19.2.0', clause='Table 5.2-1 motion-control row: 20 bytes, transfer interval 2 ms, survival time 2 ms'),
                     'A.deadline_epsilon_eta':'research contract: 1 ms, 1/10, 1/10000; not the stricter industrial availability target',
                     'B_and_B_legacy':'existing research/literature contracts; no normative claim',
                     'receiver_reports':'research reliable management reports; 3840-tick measurement plus 3840-tick release delay, no data-UL cost',
                     'tsn_integration':dict(source_id=new_sources['23501']['source_id'],version='19.9.0',
                         clause='§5.27/§5.28; reference architecture, not implemented DS-TT/NW-TT/TSN AF/5QI stack'),
                     'CQF':dict(reference='IEEE 802.1Qch-2017 CQF; consolidated 802.1Q-2022 context',
                         url='https://1.ieee802.org/tsn/',
                         enhancement_review='P802.1Qdv remains draft; not enabled',
                         local_configuration='125 us from literature; single-hop/one-packet gate and cycle-end accounting are study assumptions'),
                     'Z_Y_H_O_RL':'research method; no protocol mandates the controller or the learning objective'},
                 permissions={
                     'shared':'same public calendar/model probability and local packet/deadline/attempt/feedback state; same delayed receiver reports and exogenous packet-attempt outcomes',
                     'forbidden':'unreleased receiver reports, future arrivals, private future TB outcomes, counterfactual realized future',
                     'B0':'public-state exact O computed online; not future ground truth',
                     'B1':'physical features only; deliberately no H/VQ guidance, physical action admission remains shared',
                     'B2':'same physical state, hard H mask',
                     'B3':'same causal state, H and VQ guidance; no O teacher target',
                     'B4':'same causal deployment state, H/VQ; O teacher target only during training/post-trajectory audit',
                     'B5':'same teacher data and deployment privileges as B4; supervised BC',
                     'B6':'same causal deployment privileges; reward-free on-policy supervised comparator',
                     'interpretation':'information privilege equality does not mean identical feature vectors in deliberate ablations; no training is authorized'})
    clauses = [
        dict(spec='38211',clause='§4.1–4.4, §5.3.1',pdf_pages=[13,15,16,28,29],decision='same selected numerology, resource block, frame, CP and integer clock'),
        dict(spec='38211',clause='§6.4.1.1.3',pdf_pages=[101,102,103],decision='ordinary type-1 DMRS retained; newer dmrs-TypeEnh explicitly disabled'),
        dict(spec='38214',clause='§6.1.2.1/Table 6.1.2.1-1',pdf_pages=[235],decision='mapping B S=7/L=2 and S=5/L=2 remain legal; not repetition type B'),
        dict(spec='38214',clause='§6.1.4.1/Table 5.1.3.1-1',pdf_pages=[40,263,264],decision='selected non-transform table-1 row 12 remains Qm=4, R=434/1024'),
        dict(spec='38214',clause='§6.4/Table 6.4-2',pdf_pages=[310,311],decision='same 7124-tick conditional bound; explicitly exclude two-panel and two-TB extra terms'),
        dict(spec='38212',clause='§6.2.1',pdf_pages=[34],decision='CRC16 for A<=3824 unchanged; no full codec claim'),
        dict(spec='38213',clause='§11.1',pdf_pages=[222,223],decision='ordinary flexible-symbol/TDD component; no full RRC or SBFD claim'),
        dict(spec='22104',clause='Table 5.2-1',pdf_pages=[17],decision='A payload/transfer/survival basis updated from R16.5 to R19.2; study SLA not raised to industrial requirement'),
        dict(spec='23501',clause='§5.27/§5.28',pdf_pages=[387,411,412,417],decision='latest architecture reference only; scope still a radio-to-CQF service abstraction')]
    for c in clauses:
        c.update(source_id=new_sources[c['spec']]['source_id'],version=new_sources[c['spec']]['version'])
    old_audit = read(BASE/'artifacts/model_standard_source_audit_20261008/audit.json')
    protected = dict(old_audit['input_bindings'])
    protected.update(read(BASE/'artifacts/model_standard_source_audit_20261008/manifest.json')['outputs'])
    audit_path=BASE/'artifacts/model_standard_source_audit_20261008/manifest.json'
    protected[audit_path.relative_to(ROOT).as_posix()] = sha(audit_path)
    for folder in ('model','structured_rl','baselines','evaluation'):
        for path in (BASE/folder).rglob('*.py'):
            if path.name != 'r19_adapter.py': protected[path.relative_to(ROOT).as_posix()] = sha(path)
    write_new(PROFILE,profile)
    write_new(REGISTRY,sources)
    write_new(MIXED,mixed)
    write_new(OUT/'adaptation_map.json',dict(id='MODEL-R19-20261008',parameter_count=81,
        changes=changes,unchanged_numeric_values=True,source_documents=retrieval['documents'],
        clauses=clauses,protected_bindings=protected,
        governing_criteria='User 2026-10-08: four generic experimental-model requirements; no separate modeling-originality prerequisite',
        release_status=dict(R19='Frozen; maintained published specifications',R20='Open; 6G study TRs/drafts',
            checked_on='2026-10-08',url='https://portal.3gpp.org/Home.aspx?SubTB=825&tbid=825'),
        scope='standards component adaptation; no new scenario, parameter search, learning, held-out or new RL method'))
    print(json.dumps(dict(updated_records=len(changes), numeric_changes=sum(c['numerical_value_changed'] for c in changes), new_sources=6)))

if __name__ == '__main__': build()
