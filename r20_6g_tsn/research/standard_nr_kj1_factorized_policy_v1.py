"""Cost-oriented UE-cohort -> complete conditional grant policy.

This CHANGES the joint policy law. It is not an equivalent flat-softmax cache.
Both heads share the existing actor. Root scores use the first legal original
action's real 24 features; there are no padded pseudo-observations/teachers.
"""
from array import array
from collections import Counter
import struct
import time
import torch
from r20_6g_tsn.research import standard_nr_kj1_causal_adapter_v1 as A
from r20_6g_tsn.research.standard_nr_kj1_incremental_shared_menu_v1 import IncrementalSharedAdapter
from r20_6g_tsn.research.standard_nr_kj1_shared_distribution_v1 import SharedMenu,materialize,pack,replay_terms
from r20_6g_tsn.research.standard_nr_kj1_common_maintenance_v1 import maintenance_options


class FactorizedAdapter(IncrementalSharedAdapter):
    def __init__(self,**kwargs):
        self._factor_witness={};super().__init__(**kwargs)

    def observe(self,*args,**kwargs):
        self._factor_witness.clear();return super().observe(*args,**kwargs)


class ListMenu(SharedMenu):
    def __init__(self,owner,actions):
        self.owner=owner;self.view=owner.menu();self.options=tuple(actions)
        self.feature_bytes=[];self.counts=array('Q');self.inverse=array('I');self.members=[]
        ids={}
        for i,values in enumerate(owner.features(self.options)):
            bits=struct.pack('<24f',*values)
            if bits not in ids:
                ids[bits]=len(ids);self.feature_bytes.append(bits);self.counts.append(0);self.members.append(array('I'))
            g=ids[bits];self.counts[g]+=1;self.inverse.append(g);self.members[g].append(i)
        self.size=len(self.options)
        if not self.size:raise ValueError('empty factorized menu')
        self.features=torch.frombuffer(bytearray(b''.join(self.feature_bytes)),dtype=torch.float32).reshape(-1,24)
        self.multiplicities=torch.tensor(list(self.counts),dtype=torch.int64)

    def action(self,index):
        self._live()
        if not 0<=index<self.size:raise IndexError(index)
        return self.options[index]


class FreeRoot:
    """One first-original-legal-action witness per nonempty cohort, plus wait."""
    def __init__(self,owner):
        self.owner=owner;self.view=owner.menu();self.cohorts=[];actions=[];self.work=Counter()
        start=time.perf_counter();view=self.view
        if view.occasion and view.rows:
            ep,name,_=view.occasion;cs,ce=A.span(ep,0,{'first':0,'middle':8,'late':12}[name])
            geometries={}
            for row in view.rows:
                key=row[0],row[1],row[2],row[4],row[5],row[6],row[7]
                geometries.setdefault(key,row)
            for cohort in view.cohorts:
                owner._check();ue=cohort.ue_ids[0]
                cache=owner._factor_witness.setdefault((cohort.ue_ids,owner._inc_versions[ue]),{})
                for geo,row in geometries.items():
                    self.work['witness_geometry_visits']+=1
                    if geo not in cache:
                        cache[geo]=owner._new_descriptor(cohort,row,cs,ce);self.work['witness_legality_evaluations']+=1
                    else:self.work['witness_legality_reuses']+=1
                    desc=cache[geo]
                    if desc is not None:
                        # RB occupancy is filtered afresh by view.rows. A
                        # cached descriptor's old RB is never used as a grant.
                        ue,_,pid,ndi,mode,old=desc
                        actions.append(materialize(owner,(ue,row,pid,ndi,mode,old)))
                        self.cohorts.append(cohort);break
        actions.append(view.advance)
        self.geometry_seconds=time.perf_counter()-start;start=time.perf_counter()
        self.menu=ListMenu(owner,actions);self.feature_seconds=time.perf_counter()-start
        self.work.update(root_logical_rows=self.menu.size,root_unique_rows=len(self.menu.features))

    def conditional(self,index):
        self.menu._live()
        if index==len(self.cohorts):return None
        if not 0<=index<len(self.cohorts):raise IndexError(index)
        return ListMenu(self.owner,self.view.for_cohort(self.cohorts[index]))


def select_free(learner,owner,*,deterministic=False):
    """Internal two-stage selection; no time/event advancement between stages."""
    times={};start=time.perf_counter();root=FreeRoot(owner);times['root_build']=time.perf_counter()-start
    start=time.perf_counter();i,lp,value=learner.select_menu(root.menu,deterministic=deterministic,record=False)
    times['root_network_sample']=time.perf_counter()-start
    start=time.perf_counter();child=root.conditional(i);times['conditional_build']=time.perf_counter()-start
    first=pack(root.menu);second=None;j=None
    if child is None:action=root.menu.action(i)
    else:
        start=time.perf_counter();j,lp2,_=learner.select_menu(child,deterministic=deterministic,record=False)
        times['conditional_network_sample']=time.perf_counter()-start
        action=child.action(j);lp+=lp2;second=pack(child)
    if action not in owner.menu():raise RuntimeError('factorized nonphysical action')
    row=dict(mode='FREE_FACTORIZED',root_payload=first,root_index=i,child_payload=second,child_index=j,
        log_prob=lp,value=value,action_id=action.action_id,reward=0.,terminated=False)
    return action,row,root,child,times


def select(learner,owner,*,deterministic=False):
    start=time.perf_counter();target,options=maintenance_options(owner);query=time.perf_counter()-start
    if options:
        start=time.perf_counter();menu=ListMenu(owner,options);build=time.perf_counter()-start
        i,lp,value=learner.select_menu(menu,deterministic=deterministic,record=False);action=menu.action(i)
        row=dict(mode='MAINTENANCE',root_payload=pack(menu),root_index=i,child_payload=None,child_index=None,
            log_prob=lp,value=value,action_id=action.action_id,target_ue=target,reward=0.,terminated=False)
        return action,row,None,menu,dict(maintenance_query=query,maintenance_build=build)
    result=select_free(learner,owner,deterministic=deterministic);result[-1]['maintenance_query']=query
    return result


def replay(model,row):
    lp,value,_=replay_terms(model,row['root_payload'],row['root_index'])
    if row['child_payload'] is not None:
        extra,_,_=replay_terms(model,row['child_payload'],row['child_index']);lp=lp+extra
    return lp,value


def encode(row):
    """Both complete stage menus persist; scalar/public action metadata separate."""
    a=row['root_payload'];b=row['child_payload'] or b''
    return struct.pack('<QQ',len(a),len(b))+a+b


def update(*args,**kwargs):
    raise ValueError('FACTORIZED_UPDATES_NOT_AUTHORIZED_OR_IMPLEMENTED')
