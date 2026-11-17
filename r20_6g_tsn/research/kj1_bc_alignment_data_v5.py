"""Derive aligned root inputs from fixed TRAIN states; never create labels."""
import copy
import gc
import pickle
import time
from collections import Counter
from pathlib import Path
import torch
from r20_6g_tsn.research.kj1_durable_meter_v5 import atomic,read,sha
from r20_6g_tsn.research import kj1_bc_root_batch_cache_v4 as F
from r20_6g_tsn.research import kj1_bc_incremental_menu_v1 as M
from r20_6g_tsn.research import kj1_bc_aligned_root_v5 as N
from r20_6g_tsn.research import kj1_causal_teacher_bc_v1 as V1
from r20_6g_tsn.research import kj1_causal_teacher_bc_v2 as T
from r20_6g_tsn.research import kj1_bc_train_public_states_v2 as R
from r20_6g_tsn.research.standard_nr_kj1_empty_menu_shortcut_v1 import maintenance_options
from r20_6g_tsn.research.kj1_td_joint_learner_v1 import content_digest,Counted31Distribution,unpack31
from r20_6g_tsn.research.kj1_bc_rank_fix_probe_v3 import require,dump_pickle

ROOT=Path(__file__).resolve().parents[2]
ART=ROOT/'r20_6g_tsn/artifacts'
BASE=ART/'kj1_bc_incremental_v1_20261101'
COMP=ART/'kj1_bc_completion_v2_20261101'

def build(protocol,out,guard,publish,timed):
    """All actor arguments are public owners; future transport remains in R."""
    from r20_6g_tsn.research.kj1_bc_incremental_probe_v1 import load_fixture
    from r20_6g_tsn.research import kj1_bc_completion_probe_v2 as C
    # Bind the existing read/validate/slim helper's output paths locally without
    # mutating its module globals or writing any old experiment artifact.
    from types import FunctionType
    env=dict(C.load_public_transport.__globals__);env.update(OUT=out,PREV=BASE)
    load=FunctionType(C.load_public_transport.__code__,env,'load_public_transport',C.load_public_transport.__defaults__)
    collections=[]
    for path,count in ((BASE/'fit_samples.pkl',64),(COMP/'new_fit/samples.pkl',128),(COMP/'heldout/samples.pkl',64)):
        with path.open('rb') as stream:samples=pickle.load(stream)
        require(len(samples)==count,'fixed complete data count')
        for s in samples:require(content_digest({k:v for k,v in s.items() if k!='identity'})==s['identity'],'old sample identity')
        collections.append(samples)
    work=Counter();rows=[];checks=[];restore_done=False;free_checks=0;model=None

    def convert(owner,old,split,index):
        nonlocal restore_done,free_checks
        guard();F.install(owner);owner._ensure_activity()
        require((owner.tick,owner.used)==(old['tick'],old['used']),'old sample tick/DCI mismatch')
        rng=torch.random.get_rng_state().clone()
        _,options=maintenance_options(owner)
        stamp=time.perf_counter()
        if options:
            require(old['mode']=='MAINTENANCE','mode changed')
            menu=M.ListMenu31(owner,options);root=None;child=None
            action=menu.action(old['root_index'])
        else:
            require(old['mode']=='FREE_FACTORIZED','mode changed')
            root=F.FreeRoot31(owner);menu=root.menu;child=root.conditional(old['root_index'])
            action=menu.action(old['root_index']) if child is None else child.action(old['child_index'])
        old_seconds=time.perf_counter()-stamp
        require(V1._masked_payload(menu)==old['root_payload'],'old complete root features/ordering not reproduced')
        require((None if child is None else V1._masked_payload(child))==old['child_payload'],'old complete child not reproduced')
        require((action.action_id,action.kind)==(old['action_id'],old['action_kind']),'registered teacher action mapping changed')
        new=copy.deepcopy(old);stats=dict(split=split,index=index,mode=old['mode'],kind=old['action_kind'],
            old_identity=old['identity'],old_root_and_selected_child_seconds=old_seconds,changed=False)
        if root is not None:
            stamp=time.perf_counter();aligned=N.AlignedRoot31(owner,guard=guard);elapsed=time.perf_counter()-stamp
            require(tuple(c.ue_ids for c in root.cohorts)==tuple(c.ue_ids for c in aligned.cohorts),'full cohort order/cardinality changed')
            require(menu.options[-1]==aligned.menu.options[-1],'wait changed')
            best=max(aligned.public_priorities)
            targets=tuple(i for i,p in enumerate(aligned.public_priorities) if p==best)
            require(targets==tuple(old['root_targets']),'new public summary disagrees with frozen teacher target set')
            reference=M.ListMenu31(owner,aligned.menu.options)
            # ALL 31 fields, physical multiplicities and inverse groups (not a
            # masked-only comparison); inherited cache must remain exact.
            require(torch.equal(reference.features,aligned.menu.features) and
                torch.equal(reference.multiplicities,aligned.menu.multiplicities) and
                list(reference.inverse)==list(aligned.menu.inverse),'new reference/cache full31 mismatch')
            payload=V1._masked_payload(aligned.menu)
            new['root_payload']=payload
            stats.update(changed=payload!=old['root_payload'],summary_seconds=aligned.summary_seconds,
                aligned_root_seconds=elapsed,root_logical_rows=menu.size,rank_work=dict(aligned.work))
            work.update(aligned.work)
            # Two first encountered FREE roots, fixed by source order, not by
            # quality. New representation intentionally differs from old root.
            if free_checks<2:
                teacher,priorities,_=T._free_rule_and_priorities(owner,owner.menu(),guard)
                require(tuple(priorities[c.ue_ids] for c in root.cohorts)+((0.,0.,0.,0.),)==aligned.public_priorities,'independent teacher traversal priority mismatch')
                require(teacher==action,'registered stable teacher changed')
                ids=sorted(set(list(range(min(3,len(root.cohorts))))+([old['root_index']] if child is not None else [])))
                for i in ids:
                    before=root.conditional(i);after=aligned.conditional(i)
                    require(before.options==after.options and V1._masked_payload(before)==V1._masked_payload(after),'complete conditional action menu changed')
                    rank=max(V1._primary_rank(owner,a) for a in before.options)
                    require(rank==aligned.public_priorities[i] and aligned.menu.options[i] in before.options,'best summary not a legal child maximum')
                # Actual VQ and no-VQ representations both equal their own full
                # uncached references. Masking only 28:31 makes common inputs.
                saved=owner.use_vq
                try:
                    for flag in (False,True):
                        owner.use_vq=flag
                        other=N.AlignedRoot31(owner,guard=guard)
                        ref=M.ListMenu31(owner,other.menu.options)
                        require(torch.equal(ref.features,other.menu.features) and list(ref.inverse)==list(other.menu.inverse),'arm cache mismatch')
                        af,_,ai=unpack31(payload);bf,_,bi=unpack31(V1._masked_payload(other.menu))
                        require(torch.equal(af[list(ai)],bf[list(bi)]),'non-VQ common logical features differ across arms')
                finally:owner.use_vq=saved
                checks.append(dict(split=split,index=index,all_root_priorities_equal=True,complete_conditional_cohorts=ids,both_VQ_masks_equal=True))
                free_checks+=1
            if not restore_done:
                fingerprint=R.public_fingerprint(owner);oldguard=owner.guard
                try:
                    owner.guard=None;asset=dump_pickle(out/'public_boundary.pkl',owner)
                finally:owner.guard=oldguard
                with (out/'public_boundary.pkl').open('rb') as stream:restored=pickle.load(stream)
                restored.guard=guard
                require(R.public_fingerprint(restored)==fingerprint,'public/debt restoration mismatch')
                restored_root=N.AlignedRoot31(restored,guard=guard)
                require(V1._masked_payload(restored_root.menu)==payload,'restored representation changed')
                common=V1.common_initial_model(model)
                f,c,inv=unpack31(payload);rf,rc,ri=unpack31(V1._masked_payload(restored_root.menu))
                with torch.no_grad():
                    d=Counted31Distribution(common,f,c);rd=Counted31Distribution(common,rf,rc)
                for key in ('logits','group_probs','individual_log_probs','value'):
                    require(torch.equal(getattr(d,key),getattr(rd,key)),'restored distribution differs')
                ga=torch.Generator().manual_seed(protocol['seed']);gb=torch.Generator();gb.set_state(ga.get_state())
                # Use the actual grouped sampler: group then member draw, then
                # the full conditional sampler when a cohort was selected.
                a=aligned.menu.sample_index(d,ga);b=restored_root.menu.sample_index(rd,gb)
                require(a==b and torch.equal(ga.get_state(),gb.get_state()),'restored next random draw differs')
                ca=aligned.conditional(a);cb=restored_root.conditional(b)
                if ca is not None:
                    require(cb is not None and ca.options==cb.options and V1._masked_payload(ca)==V1._masked_payload(cb),'restored sampled child differs')
                    cf,cc,_=unpack31(V1._masked_payload(ca));rf,rc,_=unpack31(V1._masked_payload(cb))
                    with torch.no_grad():
                        cd=Counted31Distribution(common,cf,cc);cr=Counted31Distribution(common,rf,rc)
                    ja=ca.sample_index(cd,ga);jb=cb.sample_index(cr,gb)
                    require(ja==jb and ca.action(ja)==cb.action(jb) and torch.equal(ga.get_state(),gb.get_state()),'restored conditional sampler mismatch')
                require(R.public_fingerprint(owner)==fingerprint,'summary changed causal state')
                atomic(out/'public_restore.json',dict(passed=True,asset=asset,source=old['source'],
                    input_sample_identity=old['identity'],tick=owner.tick,used=owner.used,full_public_debt_equal=True,
                    full_root_payload_probability_value_equal=True,next_logical_draw_equal=True,
                    original_sampler_unchanged=True,full_runner_resume_verified=False))
                del restored,restored_root,common;restore_done=True
        require(torch.equal(rng,torch.random.get_rng_state()),'summary consumed global torch RNG')
        if stats['changed']:
            new['representation']=dict(version='BEST_PUBLIC_LEGAL_GRANT_31_V5',parent_sample_identity=old['identity'])
            new.pop('identity');new['identity']=content_digest(new)
        for field in ('source','tick','used','mode','action_id','action_kind','root_index','root_targets','child_payload','child_index','child_targets'):
            require(new[field]==old[field],'unauthorized data/label change '+field)
        stats['new_identity']=new['identity'];rows.append(stats)
        return new,action

    def old_branch():
        nonlocal model
        session=load_fixture(protocol['fixtures'][0],protocol,guard)
        model=copy.deepcopy(session.learner.model) if hasattr(session,'learner') else None
        # TDSession holds the explicitly bound learner under session.learner.
        require(model is not None,'initial model transport missing')
        require(session.learner.updates==0,'old teacher branch must start before updates')
        require(session.learner.parameter_digest()==read(BASE/'initial_identity.json')['initial_parameter_digest'],'common initial weights changed')
        saved=[]
        for i,old in enumerate(collections[0]):
            guard()
            if not session.loop['open']:
                session.runner.advance(session.ticks[session.loop['control_index']]);session.loop['open']=True
            new,action=convert(session.runner.public,old,'reused_fit',i)
            session.runner.check_action(action)
            with session.runner.transition():
                if action.kind=='advance':session.loop['open']=False;session.loop['control_index']+=1
                else:session.runner.commit(action)
            saved.append(new)
            if (i+1)%16==0:
                dump_pickle(out/'reused_fit.partial.pkl',saved);publish('RECONSTRUCT_OLD_TEACHER_BRANCH',samples=i+1)
        dump_pickle(out/'reused_fit.pkl',saved)
        atomic(out/'reused_fit_reconstruction.json',dict(passed=True,complete_samples=len(saved),
            technical_committed_original_actions=64,all_old_payloads_and_action_ids_equal=True,
            new_teacher_labels=0,full_business_trajectory=False))
        del session;gc.collect();return saved
    reused=timed('RECONSTRUCT_OLD_TEACHER_BRANCH',old_branch)
    answers=[]
    for source,olds in zip(protocol['sources'],collections[1:]):
        split=source['split'];folder=out/split;folder.mkdir()
        complete,_=timed(split+'_LOAD_COMPLETE',lambda:load(source,'complete',protocol,guard))
        rolling,_=timed(split+'_LOAD_ROLLING',lambda:load(source,source['rolling'],protocol,guard))
        selection=read(COMP/split/'selection.json');selected=selection['indices']
        require(selected==[s['source']['source_row_index'] for s in olds],'selection changed')
        samples=[]
        def collect(owner,point):
            i=len(samples);old=olds[i]
            require(point['row_index']==selected[i],'source order changed')
            sample,_=convert(owner,old,split,i);samples.append(sample)
            if len(samples)%16==0:
                dump_pickle(folder/'samples.partial.pkl',samples);publish(split+'_ROOT_ALIGNMENT',samples=len(samples))
        audit=timed(split+'_PUBLIC_RECONSTRUCTION',lambda:R.reconstruct_public_train(complete,
            source['receipts']['complete']['binding'],selected_indices=selected,guard=guard,on_state=collect,
            rolling_bundle=rolling,rolling_receipt=source['receipts'][source['rolling']],adapter_transform=F.install))
        atomic(folder/'reconstruction.json',audit);require(len(samples)==len(olds),'complete source count')
        dump_pickle(folder/'samples.pkl',samples);answers.append(samples)
        del complete,rolling;gc.collect()
    require(free_checks==2 and restore_done,'necessary equivalence/restore checks incomplete')
    report=dict(passed=True,samples=len(rows),changed=sum(x['changed'] for x in rows),rows=rows,
        work=dict(work),target_labels_changed=0,full_physical_menus_preserved=True,checks=checks,
        timing_limit='same-owner ordered construction; shared caches; not a paired end-to-end speed estimate')
    atomic(out/'representation_alignment.json',report)
    return model,reused,answers[0],answers[1]
