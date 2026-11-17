"""Rebuild from native full constructor; no saved first-boundary map reuse."""
from fractions import Fraction as F
import numpy as np
from ..mainline_behavior_repair_trial_v1.transaction import digest


def rows_for(constructor, meta, old):
    rows = []; witnesses = []; expected = []; high = []
    for k, i in enumerate(constructor.active.tolist()):
        m = meta[i]; legal = [j for j, ok in enumerate(m['mask']) if ok]
        g = {j: F(m['guidance'][j]) for j in legal}; best = max(g.values()); r = {j: best-g[j] for j in legal}
        a = min(legal, key=lambda j: (-old[i, j], m['deadlines'].get(m['actions'][j], 10**30), m['actions'][j]))
        safe = [j for j in legal if r[j] <= r[a]]
        q = min(safe, key=lambda j: (-old[i, j], m['deadlines'].get(m['actions'][j], 10**30), m['actions'][j]))
        pairs = [(k, q, j) for j in legal if r[j] > r[a]]; witnesses.extend(pairs)
        if m['critical']:
            expected.append(k)
            if min(r.values()) <= F(1, 20) < max(r.values()): high.append(k)
        rr = np.array([float(r.get(j, 0)) for j in range(9)])
        hh = np.array([float(r.get(j, 0) > F(1, 20)) for j in range(9)])
        if not np.isfinite(rr).all() or not np.array_equal(rr, constructor.reg[k].numpy()) or not np.array_equal(hh, constructor.bad[k].numpy()):
            raise ValueError('original coefficient mismatch')
        rows.append(dict(global_index=i, active_index=k, config=m['config'], record_index=m['record_index'],
                         input_hash=m['input_hash'], critical=m['critical'], legal_actions=legal,
                         regrets={str(j): str(r[j]) for j in legal}))
    if witnesses != constructor.witness or expected != constructor.expected or high != constructor.high:
        raise ValueError('native full layout mismatch')
    eids = {k: len(witnesses)+j for j, k in enumerate(expected)}
    hids = {k: len(witnesses)+len(expected)+j for j, k in enumerate(high)}
    relations = []
    for row in rows:
        k = row['active_index']; positive = [(int(j), F(r)) for j, r in row['regrets'].items() if F(r) > 0]
        if len(positive) == 1 and k in hids:
            j, regret = positive[0]
            relations.append(dict(global_index=row['global_index'], config=row['config'], record_index=row['record_index'],
                                  input_hash=row['input_hash'], expected_row=eids[k], retained_high_row=hids[k],
                                  bad_action=j, exact_regret=str(regret), rule='single_bad_implication'))
    omitted = {r['expected_row'] for r in relations}
    keep = [j for j in range(constructor.m) if j not in omitted]
    return dict(original_rows=constructor.m, represented_rows=len(keep), retained_row_ids=keep, relations=relations,
                full_states=constructor.total_states, parameters=len(constructor.theta), layout_digest=digest(rows),
                all_witness_high_loss_radius_retained=True, full_original_certificate_required=True,
                numerical_trace_equivalence=False)
