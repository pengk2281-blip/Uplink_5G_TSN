"""Independent arithmetic on archived buffers; no policy/constraint callbacks."""
import hashlib
import json
import numpy as np
from .common import *

def verify_point(row,arrays,start,previous):
    assert set(arrays)=={'u','represented'}
    x=arrays['u'];v=arrays['represented']
    assert x.dtype==v.dtype==np.float64 and x.shape==(2305,) and v.ndim==1 and v.size>0
    assert np.isfinite(x).all() and np.isfinite(v).all()
    assert hashlib.sha256(x.tobytes()).hexdigest()==row['point_hash']
    assert hashlib.sha256(v.tobytes()).hexdigest()==row['represented_hash']
    # Deliberately different reduction from the producer's dot/norm.
    difference=x-start
    objective=float(np.sum(np.multiply(difference,difference)))*.5
    norm2=float(np.sum(np.multiply(x,x)))
    assert np.isclose(objective,row['objective'],rtol=1e-13,atol=1e-15)
    assert np.isclose(norm2,row['u_norm2'],rtol=1e-13,atol=1e-15)
    assert float(np.min(v))==row['minimum_represented'] and int(np.count_nonzero(v<0))==row['negative_represented']
    if previous is None:assert row['trial_position_change'] is None
    else:
        delta=x-previous;distance=float(np.sqrt(np.sum(delta*delta)))
        assert np.isclose(distance,row['trial_position_change'],rtol=1e-13,atol=1e-15)
    assert row['paired_existing_arrays'] and not row['accepted_iterate'] and row['new_forward_or_J_evaluations']==0
    assert np.isfinite(row['policy_loss'])
    return x.copy()

def review_diagnostics(end):
    ex=read(RUN/'execution.json');out=[];cfg=settings()
    for cell in ex['attempted']:
        deadline(end);s=read(RUN/'supervision'/f'{cell}.json');normal=cell in ex['completed']
        events=[json.loads(v) for v in (RUN/'telemetry'/f'{cell}.jsonl').read_bytes().split(b'\n')[:-1]]
        by_sequence={v['sequence']:v for v in events}
        path=RUN/'observations'/f'{cell}.jsonl'
        raw=path.read_bytes() if path.exists() else b'';chunks=raw.split(b'\n');tail=chunks.pop()
        assert len(tail)<=65536 and (not normal or not tail)
        rows=[json.loads(v) for v in chunks];previous=None;points=set();backend=[]
        if rows:
            with np.load(RUN/'diagnostic_basis'/f'{cell}.npz',allow_pickle=False) as z:
                assert set(z.files)=={'start','radius'};start=z['start'].copy();radius=float(z['radius'])
            assert start.dtype==np.float64 and start.shape==(2305,) and np.isfinite(start).all() and radius>0
        referenced=set()
        for number,row in enumerate(rows,1):
            deadline(end);assert row['index']==number and row['point_hash'] not in points
            assert number<=cfg['max_parameter_evaluations'];points.add(row['point_hash'])
            name=f'diagnostic_arrays/{cell}/point{number:03d}.npz';assert row['array_file']==name
            referenced.add(name)
            with np.load(RUN/name,allow_pickle=False) as z:arrays={k:z[k] for k in z.files}
            previous=verify_point(row,arrays,start,previous)
            event=by_sequence[row['linked_event_sequence']]
            # Counters cannot regress. A constructor callback can increment a counter
            # after its last nested event and before this observational append.
            assert all(event['counts'][k]<=v<=s['journal']['last_state']['counts'][k] for k,v in row['counts'].items())
            assert row['counts']['parameter_evaluations']>=number
            context=row['backend_context']
            if context is not None:
                e=by_sequence[context['event_sequence']]
                assert e['kind']=='exit' and e['stage']=='slsqp_backend' and e['error'] is None
                assert context['major_iteration']==e['after']['major_iteration_after'] and context['mode']==e['after']['mode_after']
                assert context['event_sequence']<row['linked_event_sequence']
                assert context['native_alpha'] is None or np.isfinite(context['native_alpha'])
                backend.append(context)
        existing={p.relative_to(RUN).as_posix() for p in (RUN/'diagnostic_arrays'/cell).glob('*.npz')}
        extras=existing-referenced
        assert referenced<=existing and len(extras)<= (0 if normal else 1)
        if normal and rows:assert len(rows)==s['journal']['last_state']['counts']['parameter_evaluations']
        native=[v for v in events if v['kind']=='exit' and v['stage']=='slsqp_backend' and v['error'] is None]
        modes={str(k):sum(v['after']['mode_after']==k for v in native) for k in sorted({v['after']['mode_after'] for v in native})}
        major=max((v['after']['major_iteration_after'] for v in native),default=0)
        summary=dict(cell=cell,observed_distinct_points=len(rows),last_major_iteration=major,native_modes=modes,
            orphan_or_partial_array_count=len(extras),partial_observation_tail_bytes=len(tail),
            accepted_iterations_not_reconstructed=True,initial_basis_origin='frozen constructor observational copy',
            intermediate_policy_loss_origin='existing callback cache; not independently re-inferred',
            new_forward_or_J_evaluations=0)
        if rows:
            first,last=rows[0],rows[-1]
            summary.update(first_minimum=first['minimum_represented'],last_minimum=last['minimum_represented'],
                best_observed_minimum=max(v['minimum_represented'] for v in rows),
                first_negative=first['negative_represented'],last_negative=last['negative_represented'],
                first_policy_loss=first['policy_loss'],last_policy_loss=last['policy_loss'],
                last_objective=last['objective'],smallest_positive_trial_change=min((v['trial_position_change'] for v in rows[1:] if v['trial_position_change']>0),default=None),
                last_trial_change=last['trial_position_change'],last_backend_context=last['backend_context'],
                observed_feasible_points=sum(v['negative_represented']==0 for v in rows))
        if normal:summary['solver']=read(RUN/'cells'/f'{cell}.json')['solver']
        out.append(summary)
    write_at(RUN,'diagnostic_review.json',dict(passed=True,cells=out,attempted=len(out),
        independent_array_hash_and_scalar_reduction=True,all_original_candidate_reviews_retained=True,
        observation_is_trial_position_not_accepted_step=True,new_solver_calls=0,new_forward_or_J_evaluations=0))
