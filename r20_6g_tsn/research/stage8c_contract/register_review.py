"""Versioned source and business contract; never change frozen study profile."""
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
REPO=ROOT.parent
OUT=ROOT/'artifacts/stage8c_contract'


def main():
    old=json.loads((ROOT/'artifacts/stage8c2/source_review.json').read_text(encoding='utf-8'))
    inherited=old['inherited_sources']+old['additional_sources']
    def new(sid,title,name,url,locator,conclusion):
        p=OUT/'sources'/name
        return dict(id=sid,title=title,path=p.relative_to(REPO).as_posix(),url=url,
                    sha256=hashlib.sha256(p.read_bytes()).hexdigest(),retrieved=True,
                    review_scope='full_text',locator=locator,conclusion=conclusion)
    sources=dict(id='STAGE8C-CONTRACT-SOURCES-v1',inherited_sources=inherited,additional_sources=[
        new('N20','SmartDPSS: Cost-Minimizing Multi-source Power Supply for Datacenters with Arbitrary Demand',
            'N18_availability.pdf','https://i.cs.hku.hk/~cwu/papers/wdeng-icdcs13.pdf',
            'III.A Eqs12/13 and III.B Eqs14/15; 10 PDF pages',
            'Availability-aware shifted battery state is not outage-duration virtual debt. Two-timescale virtual control exists.'),
        new('N21','5G Configured Grant Scheduling for 5G-TSN Integration for the Support of Industry 4.0',
            'N19_configured_grant.pdf','https://opendl.ifip-tc6.org/db/conf/wons2023/wons2023/1570866083.pdf',
            'III/IV, Algorithm I/II; 8 PDF pages; Larranaga first author',
            'Cross-domain CG scheduling with TSCAI latency and shared packet blocks exists; not a survival VQ.')],
        newly_closed_full_text=['N20','N21'],nearest_full_text_still_unclosed=['S09 Choi TWC2023','S16 Yang enhanced Multi-CQF2023'],
        original_recurrence_certified=False,control_novelty_certified=False,
        corrections=['Hou/Kumar includes DATA+ACK slot and failed-attempt retransmissions.',
                     'SmartDPSS availability queue is shifted energy, not accumulated outage time.',
                     'N20/N21 are new identifiers; inherited N18 remains the CQF repository.'],
        retrieval_log='r20_6g_tsn/artifacts/stage8c_contract/retrieval.json')
    def field(value,unit,source_type,locator,reason):
        return dict(value=value,unit=unit,source_type=source_type,locator=locator,reason=reason)
    a=dict(name='periodic_motion_control',
        payload=field(20,'byte','standard_explicit','S04 Table5.2-1, 20byte/2ms row','Business source, not radio parameter'),
        interval=field(2,'ms','standard_explicit','S04 same row','Ideal fixed interval is a study abstraction'),
        deadline=field(1,'ms','research_assumption','study_profile + S04 D<T','Selected 1ms instance, not standard fixed latency'),
        survival=field(2,'ms','standard_explicit','S04 same row','Timer begins first missed expected deadline'),
        availability_percent=field(['99.9999','99.999999'],'percent','standard_explicit','S04 same row','Standard target range, not a result'),
        eta_time=field('1/1000000','ratio','standard_derived','1-99.9999/100','Explicitly choose wider endpoint of standard target range'),
        epsilon_average=field('1/10','ratio','research_assumption','prior Z contract','Not standard reliability or availability'),
        K_diagnostic=field(1,'updates','standard_derived','S04 AnnexC3 and fixed T=S convention','Conditional diagnostic only; not universal floor(S/T); not accepted as exact time availability'),
        eta_count=field(None,'ratio','unknown','No source count budget','Cannot substitute time budget without mapping'),
        receiver_report_delay=field(None,'ticks','unknown','G1 permission interface not frozen for service status','Offline outcome observer is not automatically actor-visible'),
        restore_rule=field('timely fresh update','rule','research_assumption','receiver business contract','Late old update restoration requires separate contract'),
        standard_target_feasible_with_frozen_radio=False)
    b=dict(name='general_periodic_real_time_study_abstraction',
        payload=field(20,'byte','legacy_reused','frozen study profile','No new load introduced'),
        interval=field(4,'ms','legacy_reused','frozen study profile','Not a complete TS22.104 application'),
        deadline=field(1,'ms','legacy_reused','frozen study profile','Existing strict study constraint'),
        epsilon_average=field('1/10','ratio','research_assumption','prior Z contract','Average miss target only'),
        survival_contract=field(None,'rule','research_assumption','this review scope','No survival SLA asserted for this study class'))
    contract=dict(id='STAGE8C-CONTRACT-BUSINESS-v1',formal_profile_changed=False,
        selected_C2='time_based_communication_service_unavailability',class_A=a,class_B=b,
        count_based_survival='auxiliary diagnostic or separately negotiated update SLA',
        time_queue=dict(unit='ticks',increment='U([t_k,t_k+1)) - eta_time*(t_k+1-t_k)',
                        endpoint='strict exceeded: first representable tick threshold+1; continuous endpoint version recorded separately'),
        application_recovery_modelled=False,actor_status_report_contract_complete=False,
        implementation_admission=False,training_allowed=False)
    for n,obj in (('source_review.json',sources),('business_contract.json',contract)):
        (OUT/n).write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(new_full_text=2,nearest_full_text_unclosed=2,C2='time_based',time_eta_closed=True,count_eta_closed=False)))

if __name__=='__main__':main()
