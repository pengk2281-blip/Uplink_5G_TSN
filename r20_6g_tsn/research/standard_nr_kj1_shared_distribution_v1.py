"""Complete canonical actions, shared binary32 rows and stable counted softmax.

Counts are numbers of PHYSICAL canonical rows, never UE cohort sizes. Every
logical row remains reconstructible, with its original index and permission.
"""
from array import array
from bisect import bisect_right
from collections import Counter
import struct
import zlib
import torch
from r20_6g_tsn.research import standard_nr_kj1_causal_adapter_v1 as A
from r20_6g_tsn.research.standard_nr_kj1_indexed_adapter_v1 import IndexedFineAdapter


def materialize(owner, descriptor):
    ue,row,pid,ndi,mode,old=descriptor
    te,sl,sy,rb,width,k2,_,_=row;epoch,name,_=A._occasion(owner.tick)
    base=owner._inc_pid_choice(ue)[0] if mode=='retx' else pid
    ident=f'{owner.tick}:{ue}:{te}:{sl}:{sy}:{rb}:{width}:{base}'
    if mode=='retx':ident+=f':retx:{old.pid}'
    g=A.Grant(ident,ue,te,sl,sy,rb,width,pid,ndi,epoch,name,k2)
    payload=tuple((k,v) for k,v in g.__dict__.items() if k!='ue')+(('mode',mode),('rv',0))
    return A.Action(ident,'recovery' if mode=='retx' else ('small' if width==2 else 'full'),(ue,),payload)


class SharedMenu:
    def __init__(self,owner):
        self.owner=owner;self.view=owner.menu();owner._ensure_activity()
        self.feature_bytes=[];self.counts=array('Q');self.inverse=array('I')
        self.members=[];self.blocks=[];self.ends=[];self.work=Counter()
        feature_ids={};feature_cache={}
        def feature_id(bits):
            if bits not in feature_ids:
                feature_ids[bits]=len(self.feature_bytes);self.feature_bytes.append(bits)
                self.counts.append(0);self.members.append(array('I'))
            return feature_ids[bits]
        def append(gid):
            self.members[gid].append(len(self.inverse));self.inverse.append(gid);self.counts[gid]+=1
        if self.view.occasion and self.view.rows:
            ep,name,_=self.view.occasion;cs,ce=A.span(ep,0,{'first':0,'middle':8,'late':12}[name])
            geometries={};row_geometry=[]
            for row in self.view.rows:
                key=row[0],row[1],row[2],row[4],row[5],row[6],row[7]
                geometries.setdefault(key,row);row_geometry.append(key)
            for cohort in self.view.cohorts:
                owner._check();state=owner._states.get(cohort.ue_ids[0]);variants={}
                for geo,row in geometries.items():
                    self.work['geometry_visits']+=1
                    desc=owner._new_descriptor(cohort,row,cs,ce)
                    if desc is None:continue
                    ue,_,pid,ndi,_,_=desc;items=[desc]
                    if state is not None:
                        for old in state.recoveries.values():
                            if owner._tbs(old)!=(5 if row[4]==2 else 32):continue
                            if owner._legal_values(ue,row[0],row[1],row[6],row[7],old.pid,cs,ce):
                                items.append((ue,row,old.pid,old.ndi,'retx',old))
                    packed=[]
                    dependencies=owner._ue_dependencies(ue,cohort)
                    for desc in items:
                        mode=desc[4];origin=row[6] if mode=='new' else owner._tb_origins[desc[5].grant_id].interval[0]
                        kind='recovery' if mode=='retx' else ('small' if row[4]==2 else 'full')
                        key=kind,mode,row[6],row[7],row[4],origin,dependencies
                        if key not in feature_cache:
                            action=materialize(owner,desc)
                            values=IndexedFineAdapter.features(owner,(action,))[0]
                            feature_cache[key]=struct.pack('<24f',*values)
                            self.work['feature_signatures_evaluated']+=1
                        else:self.work['feature_signatures_reused']+=1
                        packed.append((desc,feature_id(feature_cache[key])))
                    variants[geo]=packed
                starts=array('I',[len(self.inverse)]);begin=len(self.inverse)
                for geo in row_geometry:
                    for _,gid in variants.get(geo,()):append(gid)
                    starts.append(len(self.inverse))
                if len(self.inverse)>begin:
                    self.blocks.append((starts,variants,row_geometry));self.ends.append(len(self.inverse))
        advance_row=A.CausalAdapter.features(owner,(self.view.advance,))[0]
        append(feature_id(struct.pack('<24f',*advance_row)))
        self.size=len(self.inverse)
        self.features=torch.frombuffer(bytearray(b''.join(self.feature_bytes)),dtype=torch.float32).reshape(-1,24)
        self.multiplicities=torch.tensor(self.counts,dtype=torch.int64)
        self.work.update(logical_rows=self.size,unique_rows=len(self.feature_bytes),mapping_bytes=4*self.size)

    def _live(self):
        if self.owner.menu() is not self.view:raise RuntimeError('STALE_SHARED_MENU_AFTER_COMMIT_OR_OBSERVE')

    def action(self,index):
        self._live()
        if not 0<=index<self.size:raise IndexError(index)
        if index==self.size-1:return self.view.advance
        bi=bisect_right(self.ends,index);starts,variants,geos=self.blocks[bi]
        ri=bisect_right(starts,index)-1;mi=index-starts[ri]
        desc,_=variants[geos[ri]][mi]
        ue,_,pid,ndi,mode,old=desc
        return materialize(self.owner,(ue,self.view.rows[ri],pid,ndi,mode,old))

    def deterministic_index(self,logits):
        maximum=logits.max();return min(self.members[g][0] for g in range(len(self.members)) if logits[g]==maximum)

    def sample_index(self,distribution,generator):
        gid=int(torch.multinomial(distribution.group_probs,1,generator=generator))
        rank=int(torch.randint(len(self.members[gid]),(1,),generator=generator))
        return self.members[gid][rank]


class CountedDistribution:
    """Float32 encoder; float64 normalization and count-weighted public mean."""
    def __init__(self,model,features,counts):
        if features.ndim!=2 or features.shape[1]!=24 or len(features)!=len(counts):raise ValueError('schema')
        if not torch.isfinite(features).all() or (counts<0).any() or counts.sum()<=0:raise ValueError('invalid counted menu')
        self.logits=model.actor(features).squeeze(-1)
        if not torch.isfinite(self.logits[counts>0]).all():raise FloatingPointError('nonfinite logits')
        weights=counts.to(torch.float64);z=self.logits.to(torch.float64)
        masked=z+torch.where(counts>0,weights.log(),-torch.inf)
        self.logZ=torch.logsumexp(masked,dim=0)
        self.individual_log_probs=z-self.logZ
        self.group_probs=torch.softmax(masked,dim=0)
        pooled=((features.to(torch.float64)*weights[:,None]).sum(0)/weights.sum()).to(torch.float32)
        self.value=model.critic(pooled).squeeze(-1)
        self.counts=counts

    def log_prob(self,logical_index,inverse):return self.individual_log_probs[int(inverse[logical_index])]

    def entropy(self):return -(self.group_probs*self.individual_log_probs).sum()


def pack(menu):
    # Complete row order, all binary32 bits and all-true canonical mask persist.
    return zlib.compress(struct.pack('<II',len(menu.features),menu.size)+b''.join(menu.feature_bytes)+
                         menu.counts.tobytes()+menu.inverse.tobytes(),level=1)


def unpack(payload):
    data=zlib.decompress(payload);groups,rows=struct.unpack_from('<II',data);end=8+groups*96
    if len(data)!=end+groups*8+rows*4:raise ValueError('replay length')
    features=torch.frombuffer(bytearray(data[8:end]),dtype=torch.float32).reshape(groups,24)
    counts=array('Q');counts.frombytes(data[end:end+groups*8]);inverse=array('I');inverse.frombytes(data[end+groups*8:])
    if Counter(inverse)!=Counter({i:n for i,n in enumerate(counts)}):raise ValueError('replay counts')
    return features,torch.tensor(counts,dtype=torch.int64),inverse


def replay_terms(model,payload,action):
    features,counts,inverse=unpack(payload);dist=CountedDistribution(model,features,counts)
    return dist.log_prob(action,inverse),dist.value,dist.entropy()
