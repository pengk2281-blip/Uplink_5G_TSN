"""Successor protection and a priori bounded research protocol, no training."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil

ROOT=Path(__file__).resolve().parents[2]; REPO=ROOT.parent
OUT=ROOT/'artifacts/stage8c_guidance'
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    if (OUT/'entry.json').exists(): raise SystemExit('entry frozen; refusing overwrite')
    OUT.mkdir(parents=True,exist_ok=True)
    old=json.loads((ROOT/'artifacts/stage8c_contract/entry.json').read_text(encoding='utf-8'))
    review_path=ROOT/'artifacts/stage8c_contract/review.json'
    review=json.loads(review_path.read_text(encoding='utf-8'))
    hashes=dict(old['hashes']); hashes.update(review['input_hashes'])
    hashes[review_path.relative_to(REPO).as_posix()]=sha(review_path)
    changed=[p for p,h in hashes.items() if not (REPO/p).is_file() or sha(REPO/p)!=h]
    if changed: raise RuntimeError('pre-existing changes: '+repr(changed))
    live=ROOT/'docs/STAGE8C_EXECUTION_INDEX.md'
    archive=OUT/'entry_snapshot/docs/STAGE8C_EXECUTION_INDEX.md'
    archive.parent.mkdir(parents=True,exist_ok=True); shutil.copyfile(live,archive)
    hashes.pop(live.relative_to(REPO).as_posix(),None)
    hashes[archive.relative_to(REPO).as_posix()]=sha(archive)
    entry=dict(id='STAGE8C-GUIDANCE-ENTRY-v1',created_utc=datetime.now(timezone.utc).isoformat(),
        protected_files=len(hashes),hashes=hashes,
        authorized_live_doc_updates=[dict(path=live.relative_to(REPO).as_posix(),
            archive=archive.relative_to(REPO).as_posix(),before_sha256=sha(archive),
            reason='Latest user authorizes successor Stage8C-3A/B and structured design; preserve historical bytes')],
        scope='No RL training; contracts, fixed-policy joint lookahead, exact teacher, structured design')
    (OUT/'entry.json').write_text(json.dumps(entry,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    protocol=dict(id='STAGE8C-GUIDANCE-PROTOCOL-v1',training=False,
        fixed_title='面向6G-TSN混合流的虚拟队列引导强化学习调度研究',
        fixed_model='unchanged study_profile; isolated research packet contracts',
        contracts=dict(A=dict(period_ms=2,deadline_ms=1,survival_ms=2,payload_bytes=20,epsilon='1/10',eta_time='1/10000'),
                       B=dict(period_ms=4,deadline_ms=1,payload_bytes=20,epsilon='1/5'),
                       generation_phase='both zero: A priority then retry; B gets second opportunity after known A success',
                       type='research evaluation SLA; not standard compliance'),
        report_delay_ticks=3840,report_delay_source='research_assumption: one frozen CQF cycle, not a standard reporting requirement',
        O_definition='Expected service vector under forced current action and fixed causal EDF continuation, known packets only',
        O_not='not optimal DP Q, not full service region, not independent per-flow maxima',
        O_horizon=4,continuation_tie='deadline then packet ID',
        objective='same E[sum_i Z_i X_i] for all bounded comparisons; exact rational arithmetic',
        H_protection='last nominal success before last retry-preserving start; archived tier convention unchanged',
        teachers=['unrestricted legal-action DP for gap diagnosis','same-H-protected DP for fair rule comparison'],
        rules=['raw_Z','Z_plus_H','Z_plus_H_plus_O'],
        grid=dict(flows=[2,3],opportunities=[3,4],deadline_cut_indices='Cartesian product of delivery indices 1..L (root ready)',
                  weights=['(11/10,1[,1])','(1,11/10[,1])'],
                  attempts='one initial attempt or fresh packet for first flow; other flows fresh'),
        excluded='future arrivals, realized future outcomes, pending feedback not returned, CQF background contention',
        horizon_probe=[1,2,3,4],complexity_flows=[1,2,3,4,5],complexity_ops=[2,4,6],
        selection_rule='single fixed EDF rollout, no coefficient/hyperparameter search or outcome-based scenario filtering',
        novelty_certified=False,G8=False)
    (OUT/'protocol.json').write_text(json.dumps(protocol,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(protected=len(hashes),changes=0,training=False)))

if __name__=='__main__': main()
