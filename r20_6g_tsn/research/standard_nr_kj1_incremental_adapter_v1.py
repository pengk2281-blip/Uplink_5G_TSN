"""Exact within-root menu/feature reuse for the frozen paid cleanup adapter.

No candidate pruning or probability approximation. Observe clears root caches;
commit changes the selected UE version and the global available resource rows.
"""
from collections import Counter

from r20_6g_tsn.research import standard_nr_kj1_causal_adapter_v1 as A
from r20_6g_tsn.research.standard_nr_kj1_paid_cleanup_v1 import PaidCleanupAdapter


class IncrementalAdapter(PaidCleanupAdapter):
    def __init__(self, **kwargs):
        self._inc_versions = Counter()
        self._inc_counts = Counter()
        self._inc_clear()
        super().__init__(**kwargs)

    def _inc_clear(self):
        self._inc_cohorts = {}
        self._inc_pid = {}
        self._inc_features = {}
        self._inc_interval = {}
        self._inc_marginal = {}

    def observe(self, *args, **kwargs):
        self._inc_clear()
        return super().observe(*args, **kwargs)

    def _register(self, tick, entries):
        entries = tuple(entries)
        fresh = [g.ue for g, _, _, _ in entries if g.grant_id not in self._entries]
        result = super()._register(tick, entries)
        self._inc_versions.update(fresh)
        return result

    def _inc_pid_choice(self, ue):
        key = ue, self._inc_versions[ue]
        if key not in self._inc_pid:
            busy = {g.pid for g in self._by_ue.get(ue, ()) if g.interval[1] > self.tick}
            choices = [p for p in range(1 if ue < 4 else 0, 16) if p not in busy]
            if not choices:
                self._inc_pid[key] = None
            else:
                pid = choices[0]
                previous = self._by_pid.get((ue, pid))
                self._inc_pid[key] = pid, 1-previous.ndi if previous is not None else 0
        return self._inc_pid[key]

    def _inc_build_cohort(self, cohort, rows, epoch, name):
        state = self._states.get(cohort.ue_ids[0])
        result = []
        for te, sl, sy, rb, width, k2, _, _ in rows:
            row_key = te, sl, sy, rb, width, k2
            for ue in cohort.ue_ids:
                choice = self._inc_pid_choice(ue)
                if choice is None:
                    continue
                pid, ndi = choice
                ident = f'{self.tick}:{ue}:{te}:{sl}:{sy}:{rb}:{width}:{pid}'
                grant = A.Grant(ident, ue, te, sl, sy, rb, width, pid, ndi, epoch, name, k2)
                if self._legal(grant):
                    break
            else:
                continue
            payload = tuple((k,v) for k,v in grant.__dict__.items() if k!='ue') + (('mode','new'),('rv',0))
            result.append((row_key,A.Action(ident,'small' if width==2 else 'full',(ue,),payload)))
            if state is None:
                continue
            for old in state.recoveries.values():
                if old.tbs != (5 if width==2 else 32):
                    continue
                rid = ident+f':retx:{old.pid}'
                retry = A.Grant(rid,ue,te,sl,sy,rb,width,old.pid,old.ndi,epoch,name,k2)
                if not self._legal(retry):
                    continue
                rp = tuple((k,v) for k,v in retry.__dict__.items() if k!='ue') + (('mode','retx'),('rv',0))
                result.append((row_key,A.Action(rid,'recovery',(ue,),rp)))
        return tuple(result)

    def menu(self):
        if self._cached_menu is not None:
            return self._cached_menu
        occasion, result = A._occasion(self.tick), []
        self._action_class = {}
        if occasion and self.used < 8 and self.tick < self.charged_end_tick:
            epoch, name, _ = occasion
            rows = []
            for row in self._rows(epoch,name,self.tick+2*A.MS):
                _,_,_,rb,width,_,start,finish = row
                if not any(max(g.interval[0],start)<min(g.interval[1],finish)
                           and max(g.rb,rb)<min(g.rb+g.width,rb+width) for g in self._active):
                    rows.append(row)
            available = {row[:6] for row in rows}
            for cohort in self.classes():
                self._check()
                state = self._states.get(cohort.ue_ids[0])
                if state is not None and state.status=='complete':
                    continue
                key = cohort.ue_ids, tuple(self._inc_versions[u] for u in cohort.ue_ids)
                if key in self._inc_cohorts:
                    candidates = self._inc_cohorts[key]
                    self._inc_counts['cohort_menu_reused'] += 1
                else:
                    candidates = self._inc_build_cohort(cohort,rows,epoch,name)
                    self._inc_cohorts[key] = candidates
                    self._inc_counts['cohort_menu_built'] += 1
                for row_key, action in candidates:
                    if row_key in available:
                        result.append(action)
                        self._action_class[action.action_id] = cohort
        result.append(A.Action(f'advance:{self.tick}:{self.used}','advance',
                               payload=(('next_tick',self._next_control()),)))
        self._cached_menu = tuple(result)
        self.statistics['menus_built'] += 1
        self.statistics['menu_candidates_built'] += len(result)
        return self._cached_menu

    def _interval_probability(self, lo, hi, lower, upper):
        key = lo,hi,lower,upper
        if key not in self._inc_interval:
            self._inc_interval[key] = super()._interval_probability(lo,hi,lower,upper)
            self._inc_counts['interval_evaluated'] += 1
        else:
            self._inc_counts['interval_reused'] += 1
        return self._inc_interval[key]

    def _marginal_probability(self, ue, lo, hi, lower, upper):
        # With no per-UE grant history the original loop is empty. Only then
        # may ordinary UEs share this exact immutable probability result.
        owner = None if ue>=4 and not self._by_ue.get(ue) else (ue,self._inc_versions[ue])
        key = owner,lo,hi,lower,upper
        if key not in self._inc_marginal:
            self._inc_marginal[key] = super()._marginal_probability(ue,lo,hi,lower,upper)
            self._inc_counts['marginal_evaluated'] += 1
        else:
            self._inc_counts['marginal_reused'] += 1
        return self._inc_marginal[key]

    def features(self, actions=None):
        actions = self.menu() if actions is None else actions
        result = []
        for action in actions:
            self._check()
            if action.kind=='advance':
                result.append(super().features((action,))[0])
                continue
            ue = action.ue_ids[0]
            cohort = self._action_class[action.action_id]
            key = action.action_id,self._inc_versions[ue],len(cohort.ue_ids)
            if key not in self._inc_features:
                row = super().features((action,))[0]
                self._inc_features[key] = row
                self._inc_counts['feature_base_built'] += 1
                result.append(row)
                continue
            self._inc_counts['feature_base_reused'] += 1
            row = list(self._inc_features[key])
            row[12] = (8-self.used)/8
            values = dict(action.payload)
            is_report = action.kind=='small' or (action.kind=='recovery' and values['width']==2)
            if is_report:
                state = self._states.get(ue)
                status = state.status if state else 'unknown'
                lo,hi = ((state.born_low,state.born_high) if state else
                         (max(0,self._last_negative_SR(cohort)+1),999))
                if values['mode']=='retx':
                    original = self._tb_origins[self._by_pid[ue,values['pid']].grant_id]
                    latest = (original.interval[0]-A.PREP)//A.MS
                else:
                    start,_ = A.span(values['epoch'],values['slot'],values['symbol'])
                    latest = (start-A.PREP)//A.MS
                _,finish = A.span(values['epoch'],values['slot'],values['symbol'])
                probe = 0.0
                if status not in ('partial','complete'):
                    later = self._later_full_finish(finish+A.DECODE)
                    if later is not None:
                        probe = self._marginal_probability(ue,lo,hi,
                            (later-2*A.MS+A.MS-1)//A.MS,latest)
                    if any(g.grant_id not in self._acknowledged and g.tbs==5
                           and g.interval[1]+A.DECODE<=finish+A.DECODE for g in self._by_ue.get(ue,())):
                        probe = 0.0
                row[22] = probe
                row[23] = (probe/(values['width']*2+24*row[20]))*24
            result.append(tuple(row))
        return tuple(result)
