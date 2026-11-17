"""Pure summary branch, tested before scientific execution."""
import numpy as np

def stages(rows):
    return dict(restoration_iterations=sum(s['iterations'] for s in rows if s['stage']=='restoration'),
                target_iterations=sum(s['iterations'] for s in rows if s['stage']=='target_progress'))

def summarize(rows,certified,registered=3):
    c=rows['counts'];cost=stages(certified)
    if sum(cost.values())!=c['continuous_iterations']:raise ValueError('stage iteration sum mismatch')
    success=len(rows['batches'])==registered and all(b['success'] for b in rows['batches'])
    if rows['window_success']!=success:raise ValueError('window outcome mismatch')
    if c['continuous_iterations']>200:raise ValueError('shared iteration cap exceeded')
    return dict(cell=rows['cell'],completed_batches=len(rows['batches']),window_success=success,
                iterations=c['continuous_iterations'],parameter_evaluations=c['parameter_evaluations'],jacobian_evaluations=c['jacobian_evaluations'],
                steps=sum(len(b['path_adopted']) for b in rows['batches']),stage_costs=cost,
                scientific_success_distinct_from_execution_and_review=True)

def equal_prefix(a,b):
    return bool(np.array_equal(a,b))
