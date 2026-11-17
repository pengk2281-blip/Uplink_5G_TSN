import sys
import time
import subprocess
from datetime import datetime,timezone
from .common import *


def verify():
    bindings();m=read(OUT/'evidence_manifest.json')
    assert not [p for p,h in m['files'].items() if sha(REPO/p)!=h]
    assert read(OUT/'completion.json')['sealed'] and read(OUT/'review.json')['passed']
    print(dict(read_only=True,mismatches=0,complete=True,decision=read(OUT/'decision.json')['decision'],training_permission=False,original_G8=False))


def main():
    if '--verify' in sys.argv:verify();return
    assert not OUT.exists(),'One attempt only; no restart/overwrite.'
    e=read(DESIGN/'entry.json');mf=read(DESIGN/'evidence_manifest.json')
    bound={**e['bindings'],**mf['files']};ext=dict(e['external'])
    for p in list(Path(__file__).parent.glob('*.py'))+[CONFIG,PROTOCOL,ROOT/'configs/mainline_static_guidance_trial_v1_preflight.json']:
        bound[p.relative_to(REPO).as_posix()]=sha(p)
    assert not [p for p,h in bound.items() if sha(REPO/p)!=h]
    assert not [p for p,h in ext.items() if sha(Path(p))!=h]
    c=read(CONFIG);assert c['real_candidate_evaluation_authorized'] and c['loss_change_execution_authorized'] and not c['training_permission']
    assert read(ROOT/'configs/mainline_static_guidance_trial_v1_preflight.json')['passed']
    write('entry.json',dict(bindings=bound,external=ext,config=c,user_authorization='批准',
        authorization_interpretation='one static guidance functional change and one bounded 18-boundary scratch check; no training',
        utc=datetime.now(timezone.utc).isoformat(),frozen_before_original_state_execution=True,
        historical_exceptions=e['historical_exceptions'],original_G8=False,G8_claims_closure=True,training_permission=False))
    start=time.monotonic();deadline=start+c['execution_seconds'];done=[]
    try:
        inp,data,pairs,index=bound_inputs();assert len(inp)==7680 and len(pairs)==2996
        rho=normalized(inp);save('normalized_static_input.npz',rho=rho)
        write('input_transform.json',dict(states=7680,pairs=2996,sha=sha(OUT/'normalized_static_input.npz'),
            exact_Fraction_before_float64=True,new_score_queries=0,teacher_data_numeric_binding=True))
        for variant in c['variants']:
            for seed in c['seeds']:
                for cp in c['checkpoints']:
                    cell=f'{variant}_seed{seed}_cp{cp}';now=time.monotonic()
                    assert now<deadline
                    limit=min(deadline,now+c['per_boundary_seconds'])
                    p=subprocess.run([sys.executable,'-m','r20_6g_tsn.research.mainline_static_guidance_trial_v1.worker',cell,str(limit)],
                        cwd=REPO,text=True,encoding='utf-8',stdout=subprocess.PIPE,stderr=subprocess.PIPE,
                        timeout=max(.01,limit-now),creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
                    write(f'logs/{cell}.json',dict(exit_code=p.returncode,stdout=p.stdout,stderr=p.stderr))
                    assert p.returncode==0,(cell,p.stderr)
                    cc=read(OUT/f'cells/{cell}.json');assert cc['complete'] and cc['seconds']<=c['per_boundary_seconds']
                    done.append(cell);print(p.stdout.strip(),flush=True)
                    assert sum(f.stat().st_size for f in OUT.rglob('*') if f.is_file())<=c['output_bytes']
        counts={k:0 for k in c['expected_execution_counts']}
        for cell in done:
            cc=read(OUT/f'cells/{cell}.json');counts['boundaries']+=1
            for k in ('states','pairs','static_sample_occurrences','own_CE_cached_sample_occurrences'):counts[k]+=cc[k]
            for k in cc['counts']:counts[k]+=cc['counts'][k]
            for k in ('optimizer_step_calls','parameter_updates','checkpoint_saves','environment_replays','exact_O_calls','solver_calls','value_forward_calls'):assert cc[k]==0
        assert counts==c['expected_execution_counts'],counts
        bindings();assert time.monotonic()<deadline
        write('execution_complete.json',dict(complete=True,cells=done,counts=counts,seconds=time.monotonic()-start,
            scientific_pass_cells=sum(read(OUT/f'cells/{cell}.json')['scientific_pass'] for cell in done),
            optimizer_step_calls=0,parameter_updates=0,checkpoint_saves=0,certification_semantic_reads=0,
            original_file_hash_mismatches=0,training_permission=False,original_G8=False))
    except Exception as ex:
        write('execution_failure.json',dict(error=repr(ex),completed_cells=done,seconds=time.monotonic()-start,stopped=True,no_retry=True,training_permission=False));raise


if __name__=='__main__':main()
