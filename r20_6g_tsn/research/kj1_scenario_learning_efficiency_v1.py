"""Equivalent execution acceleration; frozen scientific bridge is unchanged."""
from array import array
from bisect import bisect_right
from collections import Counter,defaultdict
import copy
import struct
import time
import torch

from r20_6g_tsn.research import kj1_scenario_learning_bridge_v1 as L

M,R=L.M,L.R
IDENTITY='KJ1_SCENARIO_LEARNING_EFFICIENCY_V1'
ScenarioPPO=L.ScenarioPPO
source_namespace=L.source_namespace
DEFAULT_RECIPE=L.DEFAULT_RECIPE


def _physical_menu(public):
    """Factor every frozen legal() predicate into common-row and UE conditions.

    All caches are call-local: no observation/commit invalidation assumption.
    Row order, UE order, PID allocation and urgent maintenance remain exact.
    """
    candidates=public.candidates()
    if any(len(public.ues[u].request_times)>=public.profile['mac_and_bearer']['sr_trans_max']-1 for u in candidates):
        return (M.CausalPolicy('DEADLINE').choose(public),),'common_urgent_SR_maintenance'
    ledger=public.ledger
    by_ue=defaultdict(list);slot_counts=Counter();old_geometry=[]
    for x in ledger.grants:
        a,b=x.interval;ce=x.control[1]
        item=(x.ue,x.epoch,x.slot,x.pid,x.rb,x.width,a,b,ce)
        old_geometry.append(item);by_ue[x.ue].append(item)
        slot_counts[x.ue,x.epoch,x.slot]+=1
    rows=[];assembly={}
    for row in public.rows():
        te,sl,sy,rb,width,epoch,occasion,k2=row
        if occasion not in ('first','middle','late') or epoch%20==0 and occasion=='middle':continue
        if ledger.controls[epoch,occasion]>=8:continue
        early=sl==0 and sy==3 and (width==12 and rb==36 or width==2 and rb in range(36,48,2))
        if not early and (sl,sy,rb,width) not in ledger.late_shapes:continue
        if k2 not in (0,1,2) or 2*te+sl-2*epoch!=k2:continue
        a,b=R.span(te,sl,sy);cs,ce=R.span(epoch,0,{'first':0,'middle':8,'late':12}[occasion])
        if a-ce<R.PREP:continue
        if a not in assembly:assembly[a]=public.law.assembly(a).tick
        forbidden=set();conflict=False
        owners=R.periodic_owner(te);cg_a,cg_b=R.span(te,1,2)
        for u,_,cg_rb in owners:
            if max(a,cg_a)<min(b,cg_b):
                forbidden.add(u)
                if max(rb,cg_rb)<min(rb+width,cg_rb+12):conflict=True
        for u,_,_,_,xrb,xwidth,xa,xb,_ in old_geometry:
            if max(a,xa)<min(b,xb):
                forbidden.add(u)
                if max(rb,xrb)<min(rb+width,xrb+xwidth):conflict=True
        if conflict:continue
        cg_ues={u for u,_,_ in owners} if sl==1 else set()
        key=(te,sl,sy,width,a,b,cs,ce,assembly[a],frozenset(forbidden),frozenset(cg_ues))
        if rows and rows[-1][0]==key:rows[-1][1].append(row)
        else:rows.append((key,[row]))
    buckets=[];grant_id=f'E1:{public.serial}'
    for ue in candidates:
        if not 0<=ue<10000:continue
        pid=next((v for v in range(1,16) if (ue,v) not in public.last_pid or
            public.tick>public.last_pid[ue,v][0]+R.DECODE),None)
        if pid is None:continue
        old=public.last_pid.get((ue,pid));ndi=1-old[1] if old else 0
        pid_end=ledger.last_pid_end.get((ue,pid),-1)
        prior=ledger.last_dci_pusch.get(ue)
        for key,group_rows in rows:
            te,sl,sy,width,a,b,cs,ce,cutoff,forbidden,cg_ues=key
            if old and cutoff<old[0]+R.DECODE+1:continue
            if ue<4 and pid==0:continue
            if cs<pid_end:continue
            if prior and prior[0]<ce and a<prior[1]:continue
            if int(ue in cg_ues)+slot_counts[ue,te,sl]>=ledger.capability.different_tb_per_slot:continue
            if ue in forbidden:continue
            conflict=False
            for _,_,_,xpid,_,_,xa,xb,xce in by_ue[ue]:
                if xce!=ce and (a<xb if xce<ce else xa<b):conflict=True;break
                if xpid==pid and cs<xb:conflict=True;break
            if conflict:continue
            buckets.append((ue,pid,ndi,group_rows))
    return PhysicalMenu(grant_id,buckets),'complete_notified_new_grants_plus_end'


class PhysicalMenu:
    """Complete ordered action directory; instantiate only requested grants.

    This is representation compression, not candidate selection: every original
    physical index remains addressable. Consecutive RB variants share predicates.
    """
    def __init__(self,grant_id,buckets):
        self.grant_id=grant_id;self.buckets=buckets;self.ends=[];count=0
        for _,_,_,rows in buckets:count+=len(rows);self.ends.append(count)
        self.size=count+1
    def __len__(self):return self.size
    def grant(self,bucket,row_index):
        ue,pid,ndi,rows=self.buckets[bucket]
        te,sl,sy,rb,width,epoch,occasion,k2=rows[row_index]
        return R.Grant(self.grant_id,ue,te,sl,sy,rb,width,pid,ndi,epoch,occasion,k2)
    def __getitem__(self,index):
        if index<0:index+=self.size
        if not 0<=index<self.size:raise IndexError(index)
        if index==self.size-1:return None
        bucket=bisect_right(self.ends,index)
        offset=self.ends[bucket-1] if bucket else 0
        return self.grant(bucket,index-offset)
    def __iter__(self):
        for bucket,(_,_,_,rows) in enumerate(self.buckets):
            for row_index in range(len(rows)):yield self.grant(bucket,row_index)
        yield None


def physical_options(public):
    options,scope=_physical_menu(public)
    return tuple(options),scope


class AssemblyView:
    """Memoize exact immutable-law return objects only within one menu call."""
    def __init__(self,law):self.law=law;self.cache={};self.delays=law.delays
    def assembly(self,start):
        if start not in self.cache:self.cache[start]=self.law.assembly(start)
        return self.cache[start]


class NumericMenu(L.NumericMenu):
    def __init__(self,representative_rows,physical_counts):
        self.feature_bytes=[];self.members=[];self.counts=array('Q');self.inverse=array('I')
        bits_ids={};group_ids=[]
        for row in representative_rows:
            bits=struct.pack('<24f',*row)
            if bits not in bits_ids:
                bits_ids[bits]=len(bits_ids);self.feature_bytes.append(bits)
                self.members.append(array('I'));self.counts.append(0)
            group_ids.append(bits_ids[bits])
        for rep,count in enumerate(physical_counts):
            group=group_ids[rep];offset=len(self.inverse)
            self.members[group].extend(range(offset,offset+count))
            self.inverse.extend(array('I',[group])*count);self.counts[group]+=count
        self.size=len(self.inverse)
        if not self.size:raise ValueError('empty menu')
        self.features=torch.frombuffer(bytearray(b''.join(self.feature_bytes)),dtype=torch.float32).reshape(-1,24)
        self.multiplicities=torch.tensor(self.counts,dtype=torch.int64)


def build_menu(public,*,use_vq):
    options,scope=_physical_menu(public)
    if isinstance(options,PhysicalMenu):
        representative=[options.grant(i,0) for i in range(len(options.buckets))]+[None]
        counts=[len(rows) for _,_,_,rows in options.buckets]+[1]
    else:representative=options;counts=[1]*len(options)
    view=copy.copy(public);view.law=AssemblyView(public.law)
    rows=L.public_features(view,representative,use_vq=use_vq)
    return options,NumericMenu(rows,counts),(public.tick,public.serial),scope


class ModelPolicy(L.ModelPolicy):
    def choose(self,public):
        start=time.perf_counter()
        options,menu,stamp,scope=build_menu(public,use_vq=self.learner.use_vq)
        self.metrics['menu_and_features_seconds']+=time.perf_counter()-start
        self.metrics['menus']+=1;self.metrics['physical_rows']+=menu.size
        self.metrics['unique_rows']+=len(menu.features)
        self.metrics['menus_with_nonzero_VQ']+=int(bool(menu.features[:,21:].abs().sum()))
        if menu.size==1:
            index=0;self.metrics['forced_actions']+=1
        else:
            start=time.perf_counter()
            index,_,_=self.learner.select_menu(menu,deterministic=self.deterministic,record=self.collect)
            self.metrics['actor_and_record_seconds']+=time.perf_counter()-start
            self.metrics['learned_decisions']+=1
            self.metrics['learned_menus_with_nonzero_VQ']+=int(bool(menu.features[:,21:].abs().sum()))
        if stamp!=(public.tick,public.serial):raise ValueError('state changed during selection')
        return options[index]


class LearningEpisode(L.LearningEpisode):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        if self.learner is not None:
            self.policy=ModelPolicy(self.learner,collect=self.collect,
                deterministic=kwargs.get('deterministic',True))
