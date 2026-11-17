"""Explicit common applied-policy constraint; full physical permissions remain.

This is NOT an equivalent numerical rewrite of unrestricted PPO. Earliest
uncovered public SR selects the common UE; the policy still chooses all legal
NEW small/full shapes for that UE. No raw proposal is sampled and overridden.
"""
from array import array
from collections import Counter
import struct
import torch
from r20_6g_tsn.research.standard_nr_kj1_shared_distribution_v1 import SharedMenu


class MaintenanceMenu(SharedMenu):
    def __init__(self,owner,options):
        self.owner=owner;self.view=owner.menu();self.options=tuple(options)
        self.feature_bytes=[];self.counts=array('Q');self.inverse=array('I');self.members=[]
        ids={}
        for i,row in enumerate(owner.features(self.options)):
            bits=struct.pack('<24f',*row)
            if bits not in ids:
                ids[bits]=len(self.feature_bytes);self.feature_bytes.append(bits)
                self.counts.append(0);self.members.append(array('I'))
            g=ids[bits];self.counts[g]+=1;self.inverse.append(g);self.members[g].append(i)
        self.size=len(self.options)
        if not self.size:raise ValueError('empty maintenance menu')
        self.features=torch.frombuffer(bytearray(b''.join(self.feature_bytes)),dtype=torch.float32).reshape(-1,24)
        self.multiplicities=torch.tensor(self.counts,dtype=torch.int64)
        self.work=Counter(logical_rows=self.size,unique_rows=len(self.feature_bytes),mapping_bytes=4*self.size)

    def action(self,index):
        self._live()
        if not 0<=index<self.size:raise IndexError(index)
        return self.options[index]


def maintenance_options(owner):
    """Indexed form of existing FinePolicyMixin.cleanup_options, same order."""
    physical=owner.menu()
    covered={ue for ue,start in owner._cleanup_new.values() if start>=owner.tick}
    owed=sorted((q[0],ue) for ue,q in owner._cleanup_SR.items() if q and ue not in covered)
    for _,ue in owed:
        options=tuple(a for a in physical.for_ue(ue)
            if a.kind in ('small','full') and dict(a.payload).get('mode')=='new')
        if options:return ue,options
    return None,()


def applied_menu(owner):
    target,options=maintenance_options(owner)
    if options:
        return MaintenanceMenu(owner,options),dict(mode='MAINTENANCE',target_ue=target,
            new_small_options=sum(a.kind=='small' for a in options),new_full_options=sum(a.kind=='full' for a in options),
            physical_menu_unchanged=True,policy_constraint=True)
    return SharedMenu(owner),dict(mode='FREE',target_ue=None,physical_menu_unchanged=True,policy_constraint=False)


def reference_select(owner,menu):
    """Existing reference is unchanged, but must satisfy this common contract."""
    action=owner.rule_select()
    if isinstance(menu,MaintenanceMenu):
        if action not in menu.options:raise RuntimeError('reference bypassed common maintenance')
    elif action not in owner.menu():raise RuntimeError('reference nonphysical')
    return action


def check_applied_action(owner,menu,action):
    menu._live()
    if isinstance(menu,MaintenanceMenu) and action not in menu.options:
        raise RuntimeError('common maintenance bypass')
    if action not in owner.menu():raise RuntimeError('applied nonphysical action')


def validate_contract(full,old,policy_factory,guard):
    """Public-root and public-only pending-SR fixtures; no business episode."""
    import gc
    import pickle
    from r20_6g_tsn.research.standard_nr_kj1_grouped_active_adapter_v1 import GroupedActiveAdapter
    from r20_6g_tsn.research.standard_nr_kj1_shared_distribution_v1 import replay_terms,pack
    from r20_6g_tsn.research import standard_nr_kj1_causal_adapter_v1 as A
    from r20_6g_tsn.research import standard_nr_kj1_fine_dg_v1 as F
    results=[];policy=policy_factory();digest=policy.parameter_digest()
    def check(a,b,label):
        guard();left,meta=applied_menu(a);right,other=applied_menu(b)
        assert meta==other and pack(left)==pack(right)
        original=b.rule_select();assert reference_select(b,right)==original
        index,lp,value=policy.select_menu(left,record=True);action=left.action(index)
        check_applied_action(a,left,action)
        with torch.no_grad():
            replay_lp,replay_value,entropy=replay_terms(policy.model,policy.buffer[-1]['payload'],index)
            assert float(replay_lp)==lp and float(replay_value)==value and torch.isfinite(entropy)
            error=0.
            if isinstance(left,MaintenanceMenu):
                dense=torch.tensor(a.features(left.options),dtype=torch.float32)
                logits=policy.model.actor(dense).squeeze(-1).double()
                expected=logits[index]-torch.logsumexp(logits,0)
                error=abs(float(expected)-lp);assert error<=2e-6
                assert a.menu().advance in a.menu()
                try:check_applied_action(a,left,a.menu().advance)
                except RuntimeError as exc:assert str(exc)=='common maintenance bypass'
                else:raise AssertionError('maintenance bypass allowed')
        results.append(dict(label=label,**meta,logical_rows=left.size,unique_rows=len(left.features),
            dense_log_prob_error=error,common_menu_bytes_equal=True,reference_action_unchanged=True,
            actual_sample_replay_equal=True,selected=action.action_id))
        return left,meta
    for epoch in (0,100,250,500,750,999):
        raw=(full/f'full/public_roots/epoch_{epoch}.pkl').read_bytes()
        a=GroupedActiveAdapter(guard=guard);a.__dict__.update(pickle.loads(raw)['public_state'])
        b=GroupedActiveAdapter(guard=guard);b.__dict__.update(pickle.loads(raw)['public_state'])
        check(a,b,f'public_root_{epoch}')
        del a,b;F.FinePolicyMixin._rows.cache_clear();A.CausalAdapter._rows.cache_clear();gc.collect()
    # Only released SR timestamps/identity from the old fault are admitted.
    # No generation, deadline, buffer or HARQ truth is passed to an adapter.
    import json
    snapshot=json.loads((old/'private_scope_snapshot.json').read_text())
    ue=snapshot['ue'];assert ue==2693
    a=GroupedActiveAdapter(guard=guard);b=GroupedActiveAdapter(guard=guard)
    records=[]
    for event in snapshot['recent_state_events']:
        if event['kind']!='SR_SENT':continue
        epoch=event['tick']//A.MS;_,slot,symbol,_=a._geometry[ue]
        start,end=A.span(epoch,slot,symbol,1);assert start==event['tick']
        records.append((end+A.DECODE,dict(ue=ue,kind='SR',epoch_observed=epoch)))
    second=2691;assert a._geometry[second]==a._geometry[ue]
    ready,record=records[-1];records.append((ready,dict(record,ue=second)))
    point=next(t for t in A.control_ticks() if t>ready)
    a.observe(point,records);b.observe(point,records)
    left,meta=check(a,b,'public_SR_chronology_fixture')
    assert meta['mode']=='MAINTENANCE' and meta['target_ue']==ue
    assert meta['new_small_options']>0 and meta['new_full_options']>0
    # Choose a real paid NEW attempt, then verify the pending booking covers
    # this UE without mutating UE-side MAC or manufacturing an acknowledgement.
    action=min(left.options,key=lambda x:(dict(x.payload)['width'],dict(x.payload)['epoch'],x.action_id))
    a.commit(action)
    try:left.action(0)
    except RuntimeError as exc:assert str(exc)=='STALE_SHARED_MENU_AFTER_COMMIT_OR_OBSERVE'
    else:raise AssertionError('stale maintenance menu accepted')
    next_ue,options=maintenance_options(a);assert next_ue!=ue
    assert a._cleanup_SR[ue] and any(u==ue for u,_ in a._cleanup_new.values())
    results.append(dict(label='paid_booking_cross_commit',covered_ue=ue,next_target=next_ue,
        public_SR_not_free_cancelled=True,stale_menu_rejected=True,next_options=len(options)))
    try:policy.update()
    except ValueError as exc:assert str(exc)=='UPDATES_NOT_AUTHORIZED_IN_COLLECTION_PHASE'
    else:raise AssertionError('updates allowed')
    assert policy.parameter_digest()==digest and policy.updates==0 and all(t.grad is None for t in policy.model.parameters())
    del a,b,left;F.FinePolicyMixin._rows.cache_clear();A.CausalAdapter._rows.cache_clear();gc.collect()
    return dict(status='PASS_COMMON_MAINTENANCE_LOCAL_CONTRACT',checks=results,
        parameters_unchanged=True,update_forbidden=True,initial_policy_digest=digest,
        no_raw_proposal_override=True,physical_permissions_unchanged=True,
        same_applied_policy_constraint_for_reference_and_actor=True)
