import json
import hashlib
import sys
from pathlib import Path
import numpy as np

REPO=Path(__file__).resolve().parents[3]
ROOT=REPO/'r20_6g_tsn'
PARENT=ROOT/'artifacts/mainline_boundary_attribution_v1'
OUT=ROOT/'artifacts/mainline_initial_affine_check_v1'


def read(path):return json.loads(path.read_text(encoding='utf-8'))
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def write(name,value):
    with (OUT/name).open('x',encoding='utf-8') as f:
        json.dump(value,f,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False);f.write('\n')


def verify():
    e=read(OUT/'evidence_manifest.json')
    bad=[p for p,h in {**e['files'],**e['source_bindings']}.items() if sha(REPO/p)!=h]
    assert not bad,bad
    print(dict(read_only=True,cells=9,new_policy_forwards=0,new_gradients=0,
               optimizer_step_calls=0,original_G8=False,mismatches=[]))


def main():
    if '--verify' in sys.argv:verify();return
    if OUT.exists():raise FileExistsError('Already sealed')
    assert read(PARENT/'review.json')['passed']
    source=dict(read(PARENT/'evidence_manifest.json')['files'])
    source.update(read(PARENT/'entry.json')['bindings'])
    assert not [p for p,h in source.items() if sha(REPO/p)!=h]
    source[Path(__file__).relative_to(REPO).as_posix()]=sha(Path(__file__))
    source[(PARENT/'entry.json').relative_to(REPO).as_posix()]=sha(PARENT/'entry.json')
    source[(PARENT/'evidence_manifest.json').relative_to(REPO).as_posix()]=sha(PARENT/'evidence_manifest.json')
    rows=[]
    for path in sorted((PARENT/'cells').glob('*cp0.json')):
        r=read(path);offset=0;hidden=[];head=[]
        for name,shape,n in r['layout']:
            assert n==int(np.prod(shape))
            (head if name.startswith('net.4.') else hidden).extend(range(offset,offset+n));offset+=n
        assert len(hidden)==2288 and len(head)==17 and offset==2305
        with np.load(PARENT/f'bundles/{path.stem}.npz',allow_pickle=False) as arrays:
            a={k:arrays[k] for k in ('theta_before','moment_m_before','moment_v_before',
                'g_total','g_ppo','g_own','g_static_a','g_static_b','delta_predicted')}
        fact=dict(cell=path.stem,original_update=r['original_update'],
            moment_before_nonzero=int(np.count_nonzero(a['moment_m_before'])),
            second_moment_before_nonzero=int(np.count_nonzero(a['moment_v_before'])),
            readout_before_nonzero=int(np.count_nonzero(a['theta_before'][head])),
            hidden_delta_nonzero=int(np.count_nonzero(a['delta_predicted'][hidden])),
            hidden_component_gradient_nonzero={k:int(np.count_nonzero(a[k][hidden]))
                for k in ('g_total','g_ppo','g_own','g_static_a','g_static_b')},
            readout_delta_nonzero=int(np.count_nonzero(a['delta_predicted'][head])),
            hidden_parameters=2288,readout_parameters=17,
            delta_is_derived_not_historical_recorded=r['delta_is_derived_not_recorded'])
        assert fact['original_update']==1 and fact['moment_before_nonzero']==0
        assert fact['second_moment_before_nonzero']==fact['readout_before_nonzero']==fact['hidden_delta_nonzero']==0
        assert all(v==0 for v in fact['hidden_component_gradient_nonzero'].values())
        rows.append(fact)
    assert len(rows)==9
    OUT.mkdir()
    write('facts.json',dict(rows=rows,all_initial_steps_only_readout_changed=True,
        initial_carried_moment_explanation_ruled_out=True,
        initial_logit_margin_nonlinear_remainder_explanation_ruled_out_in_exact_arithmetic=True,
        nonlinear_CE_objective_curvature_not_ruled_out=True,
        cause_raw_gradient_vs_preconditioning_not_yet_resolved=True,
        scope='cached9 initial boundaries only; finite delta derived not historically saved',
        new_policy_forwards=0,new_gradients=0,optimizer_step_calls=0,original_G8=False))
    files={p.relative_to(REPO).as_posix():sha(p) for p in OUT.glob('*') if p.is_file()}
    write('evidence_manifest.json',dict(files=files,source_bindings=source,posthoc=True,original_G8=False))
    verify()


if __name__=='__main__':main()
