"""Exact counted menus: batch grouping and observe-scoped commit reuse.

No permission/feature/sampler changes. All cached descriptors are UE-local;
occupied radio rows are filtered by the existing live physical menu each time.
"""
from array import array
from collections import Counter,defaultdict
import struct
import time
import numpy as np
import torch
from r20_6g_tsn.research import standard_nr_kj1_causal_adapter_v1 as A
from r20_6g_tsn.research.standard_nr_kj1_grouped_active_adapter_v1 import GroupedActiveAdapter
from r20_6g_tsn.research.standard_nr_kj1_indexed_adapter_v1 import IndexedFineAdapter
from r20_6g_tsn.research.standard_nr_kj1_shared_distribution_v1 import SharedMenu,materialize
from r20_6g_tsn.research.standard_nr_kj1_common_maintenance_v1 import maintenance_options


class IncrementalSharedAdapter(GroupedActiveAdapter):
    def __init__(self,**kwargs):
        self._clear_shared();super().__init__(**kwargs)

    def _clear_shared(self):
        self._shared_descriptors={};self._shared_dependencies={};self._shared_bases={}

    def observe(self,*args,**kwargs):
        self._clear_shared()
        return super().observe(*args,**kwargs)


def _dependencies(owner,cohort,work):
    ue=cohort.ue_ids[0]
    key=ue,owner._inc_versions[ue],len(cohort.ue_ids)
    if key not in owner._shared_dependencies:
        owner._shared_dependencies[key]=owner._ue_dependencies(ue,cohort)
        work['dependency_evaluations']+=1
    else:work['dependency_reuses']+=1
    return owner._shared_dependencies[key]


def _bits(owner,cohort,desc,dependencies,local,work):
    ue,row,pid,ndi,mode,old=desc
    start,finish,width=row[6],row[7],row[4]
    origin=start if mode=='new' else owner._tb_origins[old.grant_id].interval[0]
    kind='recovery' if mode=='retx' else 'small' if width==2 else 'full'
    key=kind,mode,start,finish,width,origin,dependencies
    if key in local:
        work['feature_signature_reuses']+=1;return local[key]
    if key not in owner._shared_bases:
        owner._shared_bases[key]=IndexedFineAdapter.features(owner,(materialize(owner,desc),))[0]
        work['base_feature_evaluations']+=1
    else:work['base_feature_reuses']+=1
    values=list(owner._shared_bases[key]);values[12]=(8-owner.used)/8
    if width==2:
        status,lo,hi=dependencies[:3];probe=0.
        if status not in ('partial','complete'):
            later=owner._later_full_finish(finish+A.DECODE)
            if later is not None:
                probe=owner._marginal_probability(ue,lo,hi,(later-2*A.MS+A.MS-1)//A.MS,(origin-A.PREP)//A.MS)
            if any(end<=finish for end in dependencies[-1]):probe=0.
        values[22]=probe;values[23]=(probe/(width*2+24*values[20]))*24
        work['resource_probe_refreshes']+=1
    local[key]=struct.pack('<24f',*values)
    work['feature_signatures_evaluated']+=1
    return local[key]


class IncrementalSharedMenu(SharedMenu):
    def __init__(self,owner,options=None):
        self.owner=owner;self.view=owner.menu();self.options=None if options is None else tuple(options)
        self.work=Counter();self.sections=defaultdict(float);self.blocks=[];self.ends=[]
        self.feature_bytes=[];ids={};local={};pieces=[];total=0
        def gid(bits):
            if bits not in ids:ids[bits]=len(self.feature_bytes);self.feature_bytes.append(bits)
            return ids[bits]
        start=time.perf_counter();owner._ensure_activity()
        geometries={};row_geometry=[];cohorts=[]
        if options is None and self.view.occasion and self.view.rows:
            ep,name,_=self.view.occasion;cs,ce=A.span(ep,0,{'first':0,'middle':8,'late':12}[name])
            for row in self.view.rows:
                key=row[0],row[1],row[2],row[4],row[5],row[6],row[7]
                geometries.setdefault(key,row);row_geometry.append(key)
            for cohort in self.view.cohorts:
                owner._check();ue=cohort.ue_ids[0];state=owner._states.get(ue)
                # Untouched cohorts can only shrink during commits. A new
                # report/touch splits a member permanently; observe resets all.
                ck=cohort.ue_ids,owner._inc_versions[ue]
                cache=owner._shared_descriptors.setdefault(ck,{})
                variants={}
                for geo,row in geometries.items():
                    self.work['geometry_visits']+=1
                    if geo not in cache:
                        self.work['geometry_legality_evaluations']+=1
                        desc=owner._new_descriptor(cohort,row,cs,ce);items=[]
                        if desc is not None:
                            items.append(desc)
                            if state is not None:
                                for old in state.recoveries.values():
                                    if owner._tbs(old)!=(5 if row[4]==2 else 32):continue
                                    if owner._legal_values(ue,row[0],row[1],row[6],row[7],old.pid,cs,ce):
                                        items.append((ue,row,old.pid,old.ndi,'retx',old))
                        cache[geo]=items
                    else:self.work['geometry_legality_reuses']+=1
                    if cache[geo]:variants[geo]=cache[geo]
                if variants:cohorts.append((cohort,variants))
        self.sections['descriptor_geometry']=time.perf_counter()-start
        start=time.perf_counter()
        if options is not None:
            logical=[]
            for action in self.options:
                v=dict(action.payload);ue=action.ue_ids[0];cohort=owner._cohort(ue)
                tx,end=A.span(v['epoch'],v['slot'],v['symbol'])
                row=(v['epoch'],v['slot'],v['symbol'],v['rb'],v['width'],v['k2'],tx,end)
                old=owner._by_pid[ue,v['pid']] if v['mode']=='retx' else None
                desc=(ue,row,v['pid'],v['ndi'],v['mode'],old)
                logical.append(gid(_bits(owner,cohort,desc,_dependencies(owner,cohort,self.work),local,self.work)))
            pieces.append(np.asarray(logical,dtype='<u4'));total=len(logical)
        else:
            for cohort,variants in cohorts:
                owner._check();dependencies=_dependencies(owner,cohort,self.work);packed={}
                for geo,items in variants.items():
                    packed[geo]=[(desc,gid(_bits(owner,cohort,desc,dependencies,local,self.work))) for desc in items]
                logical=[];starts=[total]
                for geo in row_geometry:
                    logical.extend(g for _,g in packed.get(geo,()))
                    starts.append(total+len(logical))
                if logical:
                    pieces.append(np.asarray(logical,dtype='<u4'));total+=len(logical)
                    self.blocks.append((array('I',starts),packed,row_geometry));self.ends.append(total)
            bits=struct.pack('<24f',*A.CausalAdapter.features(owner,(self.view.advance,))[0])
            pieces.append(np.asarray([gid(bits)],dtype='<u4'));total+=1
        self.sections['features_and_ordered_mapping']=time.perf_counter()-start
        start=time.perf_counter()
        if not total:raise ValueError('empty applied menu')
        self.inverse=np.concatenate(pieces);self.size=total
        counts=np.bincount(self.inverse,minlength=len(self.feature_bytes)).astype('<u8')
        self.counts=array('Q');self.counts.frombytes(counts.tobytes())
        order=np.argsort(self.inverse,kind='stable').astype('<u4')
        offsets=np.empty(len(counts)+1,dtype='<u8');offsets[0]=0;offsets[1:]=np.cumsum(counts)
        self.members=[order[int(offsets[g]):int(offsets[g+1])] for g in range(len(counts))]
        self.sections['batch_grouping']=time.perf_counter()-start
        start=time.perf_counter()
        self.features=torch.frombuffer(bytearray(b''.join(self.feature_bytes)),dtype=torch.float32).reshape(-1,24)
        self.multiplicities=torch.tensor(list(self.counts),dtype=torch.int64)
        self.sections['tensor_assembly']=time.perf_counter()-start
        self.work.update(logical_rows=self.size,unique_rows=len(self.feature_bytes),mapping_bytes=4*self.size)

    def action(self,index):
        if self.options is None:return super().action(index)
        self._live()
        if not 0<=index<self.size:raise IndexError(index)
        return self.options[index]

    def sample_index(self,distribution,generator):
        return int(super().sample_index(distribution,generator))

    def deterministic_index(self,logits):
        return int(super().deterministic_index(logits))


def applied_menu(owner):
    start=time.perf_counter();owner.menu();view_time=time.perf_counter()-start
    start=time.perf_counter();target,options=maintenance_options(owner);query_time=time.perf_counter()-start
    menu=IncrementalSharedMenu(owner,options if options else None)
    menu.sections.update(physical_view=view_time,maintenance_query=query_time)
    if options:
        meta=dict(mode='MAINTENANCE',target_ue=target,new_small_options=sum(a.kind=='small' for a in options),
            new_full_options=sum(a.kind=='full' for a in options),physical_menu_unchanged=True,policy_constraint=True)
    else:meta=dict(mode='FREE',target_ue=None,physical_menu_unchanged=True,policy_constraint=False)
    return menu,meta


def check_applied_action(owner,menu,action):
    menu._live()
    if menu.options is not None and action not in menu.options:raise RuntimeError('common maintenance bypass')
    if action not in owner.menu():raise RuntimeError('applied nonphysical action')


def reference_select(owner,menu):
    action=owner.rule_select();check_applied_action(owner,menu,action);return action
