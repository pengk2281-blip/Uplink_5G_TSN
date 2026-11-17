"""Versioned source/business review; never updates the frozen profile/register."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'artifacts/stage8c2'


def main():
    previous=json.loads((ROOT/'artifacts/stage8c_novelty/source_register.json').read_text(encoding='utf-8'))
    rows=previous['sources']
    def archived(sid,title,filename,url,scope,locator,conclusion):
        p=OUT/'sources'/filename
        return dict(id=sid,title=title,url=url,path=p.relative_to(ROOT.parent).as_posix(),
                    sha256=hashlib.sha256(p.read_bytes()).hexdigest(),review_scope=scope,
                    retrieved=True,locator=locator,conclusion=conclusion)
    new=[
        archived('N11','Dual-mode Ultra Reliable Low Latency Communications for Industrial Wireless Control',
                 'N11_dual_mode.pdf','https://aaltodoc.aalto.fi/server/api/core/bitstreams/0e4cb5a4-e913-425b-9525-ccd21a8d1a23/content',
                 'full_text','PDF 2-8 article; Table I PDF3, II.B PDF4',
                 'Survival-mode multiuser resource allocation exists; not current feedback/retry/CQF joint-control novelty.'),
        archived('N17','Optimized Survival Mode to Guarantee QoS for Time-critical Services',
                 'N17_survival_mode.pdf','https://aaltodoc.aalto.fi/server/api/core/bitstreams/17eccd9d-114b-4c92-be73-943ce75bf002/content',
                 'full_text','PDF3-8 article; II.A PDF4, Eq6 PDF5, Eqs16/17 PDF7',
                 'S=(M-1)T; failed old packet not retransmitted; next fresh update is survival mode; feedback errors matter.'),
        archived('N18','CQF-based_TSN public repository documentation',
                 'cqf_repo_readme.html','https://github.com/zcheng19/CQF-based_TSN',
                 'repository_readme_and_file_tree_only','README; archived recursive tree has 27 entries and no PDF',
                 'Related multi-CQF implementation documentation. Author/paper exact provenance unverified; not a full-paper substitute.'),
        archived('N09a','Choi Adelaide institutional article metadata',
                 'choi_adelaide_metadata.json','https://digital.library.adelaide.edu.au/server/api/core/items/c9086b3c-b4d6-4898-ad9f-899021a27335',
                 'institutional_metadata_only','metadata plus bundles: only LICENSE, no ORIGINAL',
                 'Cannot reconstruct exact burst-VQ recurrence or claim novelty closure from abstract.'),
    ]
    result=dict(id='STAGE8C2-SOURCE-REVIEW-v1',reviewed_utc=datetime.now(timezone.utc).isoformat(),
                inherited_sources=rows,additional_sources=new,
                full_text_newly_closed=['S11 via N11','N17'],
                nearest_full_text_still_unclosed=['S09 Choi TWC2023','S16 Yang enhanced Multi-CQF2023'],
                visual_formula_checks=['N17 PDF5 Eq6','S04 PDF15 Table5.2-1','S04 PDF47 Fig.C3-1'],
                originality_certified=False,
                retrieval_interpretation='PDF signature, content, full reading and locators required; 200-status empty HTML/home redirect is not a retrieved paper.',
                retrieval_log='r20_6g_tsn/artifacts/stage8c2/retrieval_log.json')
    (OUT/'source_review.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    business=dict(id='STAGE8C2-BUSINESS-DRAFT-v1',formal_profile_changed=False,
                  selected_semantics='update-epoch consecutive-miss exceedance frequency; not standard time availability',
                  primary_source='S04 TS22.104 V16.5.0 Table5.2-1 / AnnexC3',
                  class_A=dict(name='motion_control',payload_bytes=dict(value=20,type='standard_explicit',locator='PDF15 row3'),
                               transfer_interval_ms=dict(value=2,type='standard_explicit',locator='PDF15 row3'),
                               survival_time_ms=dict(value=2,type='standard_explicit',locator='PDF15 row3'),
                               deadline_ms=dict(value=1,type='research_assumption',reason='Reuse study strict deadline; permitted by <transfer interval, not a standard fixed latency'),
                               K=dict(value=1,type='literature_value',locator='N17 II S=(M-1)T,M2',formal_accepted=False,
                                      reason='Conditional discrete count convention; not universal floor(S/T) standard conversion'),
                               eta=dict(value=None,type='unknown',reason='Count exceedance budget absent; cannot use 1-availability without a time mapping'),
                               standard_availability_range_percent=['99.9999','99.999999'],
                               standard_availability_met=False),
                  class_B=dict(name='general_periodic_real_time',source_context='S04 process closed-loop20B, period>=10ms, survival0',
                               simplified_miss_only_contract='research_assumption; not the whole standard application requirement'),
                  class_C=dict(name='monitoring_or_aperiodic',source_context='S04 monitoring20-255B, period100ms-60s; aperiodic deterministic in5.3',
                               soft_contract='research_assumption; aperiodic deterministic is not best effort'),
                  illustrative_K_eta=dict(K=[1,2],eta='1/10',status='counterexamples_only_not_profile_not_standard'),
                  information='Only known deadline outcomes; causal report availability required. No true future outcomes/arrivals.',
                  entry_8c3=False)
    (OUT/'business_contract.json').write_text(json.dumps(business,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(new_full_text=2,full_text_unclosed=2,formal_profile_changed=False),ensure_ascii=False))


if __name__=='__main__':main()
