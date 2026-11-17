"""Full frozen numerical oracle, fixed row projection, final full-proxy screen."""
from copy import copy, deepcopy
import numpy as np
from unittest.mock import patch
from ..mainline_behavior_repair_trial_v1 import constructor as original
from ..mainline_behavior_repair_trial_v1.transaction import digest
from ..mainline_behavior_repair_timed_trial_v1.constructor import TimedConstructor
from .common import settings, deadline
from .layout import rows_for


class RepresentationConstructor(TimedConstructor):
    def __init__(self, *a, cell, proxy_source_hash, synthetic_only=False, **k):
        super().__init__(*a, **k)
        if self.cfg != settings(): raise ValueError('original scientific settings changed')
        if len(self.theta) != 2305 or (not synthetic_only and self.total_states != 7680):
            raise ValueError('original full state/parameter scope')
        import torch
        if self.theta.dtype != torch.float64 or a[4].dtype != torch.float64 or np.asarray(a[5]).dtype != np.float64:
            raise ValueError('original binary64 precision required')
        self.cell = cell; self.synthetic_only = synthetic_only; self.meta = a[2]; self.old = a[5]
        self.original_delta = a[4]; self.proxy_source_hash = proxy_source_hash
        if not proxy_source_hash or len(proxy_source_hash) != 64: raise ValueError('frozen source binding missing')
        if synthetic_only and not all(m.get('synthetic_only') is True for m in self.meta):
            raise ValueError('synthetic fixtures must identify origin')
        if not synthetic_only:
            import hashlib, json
            for i, m in enumerate(self.meta):
                if m['global_index'] != i or m.get('synthetic_only'): raise ValueError('original record scope')
                n = len(m['features']); x = np.zeros((9, 27)); x[:n] = m['features']
                if x.tobytes() != self.b['dx'][i].numpy().tobytes(): raise ValueError('full input mismatch')
                if self.b['dp'][i].tolist() != [j < n for j in range(9)] or self.b['dm'][i].tolist() != m['mask']+[False]*(9-n):
                    raise ValueError('original present/mask mismatch')
                if int(self.b['dt'][i]) != m['target'] or float(self.b['dw'][i]) != m['weight']:
                    raise ValueError('original target/weight mismatch')
                canonical = {key: m[key] for key in ('features', 'mask', 'target', 'weight')}
                if hashlib.sha256(json.dumps(canonical,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()).hexdigest() != m['input_hash']:
                    raise ValueError('canonical full record binding mismatch')
        self.plan = rows_for(self, self.meta, self.old); self.plan_hash = digest(self.plan)
        self.source_binding = self.basis_hash()
        self.plan['binding'] = dict(cell=cell, source_basis=self.source_binding, proxy_source=proxy_source_hash)
        self.plan_hash = digest(self.plan)
        self.ids = np.array(self.plan['retained_row_ids'], dtype=np.int64); self.ids.setflags(write=False)
        self.value_projection = self.J_projection = None
        self.screen = None; self.final_x = None; self.final_full = None; self.solve_attempted = False

    def basis_hash(self):
        return digest(dict(cell=self.cell, batch=self.b, metadata=self.meta, theta=self.theta,
                           delta=self.original_delta, old_logits=self.old, old_loss=self.old_loss,
                           active=self.active, reg=self.reg, bad=self.bad, witness=self.witness,
                           expected=self.expected, high=self.high, source=self.proxy_source_hash,
                           scientific_settings=self.cfg, learning_settings=self.l.config, variant=self.l.variant,
                           radius=self.radius, normalized_start=self.start, full_rows=self.m, full_states=self.total_states))

    def bound(self, post_solver=False):
        if post_solver: deadline(self.end)
        else: self.guard()
        if self.basis_hash() != self.source_binding or digest(self.plan) != self.plan_hash:
            raise ValueError('baseline/input/source/row map changed')
        if not np.array_equal(self.ids, self.plan['retained_row_ids']): raise ValueError('row indices changed')

    def describe(self):
        return dict(super().describe(), represented_constraints=self.plan['represented_rows'],
                    represented_static_memory_bytes=original.workspace_bytes(len(self.theta), self.plan['represented_rows']),
                    numerical_path_change=True, full_original_certificate_required=True)

    def represented_values(self, u, original_fun):
        self.bound(); full = original_fun(u)
        self.bound()
        return self.projection(u, full, False)

    def represented_J(self, u, original_jac):
        self.bound(); full = original_jac(u)
        self.bound()
        return self.projection(u, full, True)

    def projection(self, u, full, jacobian):
        a = np.asarray(full); wanted = (self.m, len(self.theta)) if jacobian else (self.m,)
        if a.shape != wanted or a.dtype != np.float64 or not np.isfinite(a).all():
            raise ValueError('full original vector/J invalid')
        field = 'J_projection' if jacobian else 'value_projection'
        cache = getattr(self, field); key = self.key(u)
        if cache is not None and cache[0] == key and cache[1] is full:
            if digest(a) != cache[3] or digest(cache[2]) != cache[4]: raise ValueError('projection cache changed')
            return cache[2]
        out = a[self.ids].copy(); out.setflags(write=False)
        setattr(self, field, (key, full, out, digest(a), digest(out))); return out

    def screen_vector(self, full):
        a = np.asarray(full)
        if a.shape != (self.m,) or a.dtype != np.float64 or not np.isfinite(a).all():
            raise ValueError('nonfinite/full vector screen')
        if any(a[r['expected_row']] < 0 <= a[r['retained_high_row']] for r in self.plan['relations']):
            raise ValueError('implied row violated despite retained high')
        return 'FULL_PROXY_PASS' if np.all(a >= 0) else 'REJECT_FULL_PROXY'

    def solve(self):
        self.bound()
        if self.solve_attempted: raise AssertionError('one solver call per boundary; no retry')
        self.solve_attempted = True; base = original.minimize
        def represented_minimize(fun, x0, *args, **kwargs):
            con = kwargs['constraints']; assert len(con) == 1 and con[0]['type'] == 'ineq'
            original_fun, original_jac = con[0]['fun'], con[0]['jac']
            replacement = dict(con[0], fun=lambda u: self.represented_values(u, original_fun),
                               jac=lambda u: self.represented_J(u, original_jac))
            return base(fun, x0, *args, **{**kwargs, 'constraints': [replacement]})
        with patch.object(original, 'minimize', represented_minimize): raw = super().solve()
        raw_record = dict(success=bool(raw.success), status=int(raw.status), message=str(raw.message),
                          iterations=int(raw.nit), function_evaluations=int(raw.nfev),
                          jacobian_evaluations=int(raw.njev), objective=float(raw.fun))
        self.screen = dict(raw_solver=raw_record, proposal_branch_permission=False,
                           full_proxy_status='NOT_RUN_NORMAL_NONCONVERGENCE', raw_x_hash=digest(np.asarray(raw.x)),
                           basis_binding=self.source_binding, row_map_hash=self.plan_hash)
        if not raw.success: return raw
        self.bound(); self.final_x = np.asarray(raw.x, dtype=np.float64).copy()
        if self.final_x.shape != self.start.shape or not np.isfinite(self.final_x).all(): raise ValueError('final solver x invalid')
        self.final_x.setflags(write=False)
        self.final_full = self.observer.call('final_full_proxy', lambda: self.values(self.final_x)['constraints']).copy()
        self.final_full.setflags(write=False)
        outcome = self.screen_vector(self.final_full); self.guard()
        self.screen.update(full_proxy_status=outcome, proposal_branch_permission=outcome == 'FULL_PROXY_PASS',
                           full_proxy_rows=self.m, minimum_full_constraint=float(self.final_full.min()))
        if outcome == 'FULL_PROXY_PASS': return raw
        screened = copy(raw); screened.success = False
        # Raw numerical result remains separately recorded, status and x are not redefined.
        return screened

    def certificate_guard(self, cell, theta_before, theta_after):
        self.bound(post_solver=True)
        if cell != self.cell or not self.screen or self.screen['full_proxy_status'] != 'FULL_PROXY_PASS':
            raise AssertionError('full proxy gate required before original certificate')
        import torch
        expected = self.theta+self.radius*torch.tensor(self.final_x, dtype=torch.float64)
        if not torch.equal(theta_before, self.theta) or not torch.equal(theta_after, expected):
            raise ValueError('certificate baseline/final stored parameter mismatch')
