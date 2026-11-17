"""Independent NumPy forward and exact score/action/statistic verification."""
from collections import Counter,defaultdict
from fractions import Fraction as F
from time import monotonic
import numpy as np
from .run import ROOT,BASE,OUT,CONFIG,read,sha,write,rows_read
from ..mainline_sample_guidance_v1.common import bound_inputs
from ..mainline_static_guidance_trial_v1.common import bundle

def forward(theta,x,present,mask,legal_pool):
    scope=np.logical_and(present,mask) if legal_pool else present
    if not np.all(np.count_nonzero(scope,axis=1)):raise ValueError('empty action domain')
    pool=np.sum(np.where(scope[:,:,None],x,0.),axis=1)/np.count_nonzero(scope,axis=1)[:,None]
    input_rows=np.concatenate([x,np.repeat(pool[:,None,:],9,axis=1)],axis=2)
    first=np.tanh(np.einsum('naj,kj->nak',input_rows,theta[:1728].reshape(32,54),optimize=True)+theta[1728:1760])
    second=np.tanh(np.einsum('naj,kj->nak',first,theta[1760:2272].reshape(16,32),optimize=True)+theta[2272:2288])
    z=np.einsum('naj,j->na',second,theta[2288:2304],optimize=True)+theta[2304]
    return np.where(mask,z,-np.inf)

def selected(z,meta):
    available=[j for j,ok in enumerate(meta['mask']) if ok]
    top=max(float(z[j]) for j in available)
    ties=[j for j in available if float(z[j])==top]
    return sorted(ties,key=lambda j:(meta['deadlines'].get(meta['actions'][j],10**30),meta['actions'][j]))[0]

def main():
    start=monotonic();cfg=read(CONFIG);manifest=read(OUT/'manifest.json')
    assert not [p for p,h in manifest['bindings'].items() if sha(ROOT/p)!=h]
    inp,data,pairs,index=bound_inputs();n=len(inp)
    x=np.zeros((n,9,27));present=np.zeros((n,9),bool);mask=np.zeros_like(present)
    for i,d in enumerate(data['demos']):
        k=len(d['features']);x[i,:k]=np.asarray(d['features']);present[i,:k]=True;mask[i,:k]=d['mask']
    # Synthetic unit fixtures do not create a traffic scenario or policy.
    theta=np.linspace(-.01,.01,2305);xx=np.ones((1,9,27));pr=np.zeros((1,9),bool);pr[0,:3]=True
    mm=np.zeros_like(pr);mm[0,:2]=True;changed=xx.copy();changed[0,2]=1e6
    z=forward(theta,xx,pr,mm,True);zz=forward(theta,changed,pr,mm,True)
    assert np.array_equal(z,zz)
    assert not np.array_equal(forward(theta,xx,pr,mm,False),forward(theta,changed,pr,mm,False))
    assert np.array_equal(forward(theta,xx,pr,pr,True),forward(theta,xx,pr,pr,False))
    try:forward(theta,xx,pr,np.zeros_like(mm),True);raise AssertionError('empty mask accepted')
    except ValueError:pass
    cell_reviews=[];max_error=0.
    for cp in cfg['checkpoints']:
        for v in cfg['variants']:
            for seed in cfg['seeds']:
                cell=f'{v}_seed{seed}_cp{cp}';b=bundle(cell)
                assert np.array_equal(x,b['dx']) and np.array_equal(present,b['dp']) and np.array_equal(mask,b['dm'])
                old=forward(b['theta_before'],x,present,mask,False);new=forward(b['theta_before'],x,present,mask,True)
                ss=rows_read(OUT/f'states/{cell}.jsonl.gz');ps=rows_read(OUT/f'pairs/{cell}.jsonl.gz')
                assert len(ss)==7680 and len(ps)==2996
                groups={}
                for i,(m,r) in enumerate(zip(inp,ss)):
                    oo=np.asarray([q if q is not None else -np.inf for q in r['logits_before']]);nn=np.asarray([q if q is not None else -np.inf for q in r['logits_candidate']])
                    assert np.array_equal(np.isfinite(oo),mask[i]) and np.array_equal(np.isfinite(nn),mask[i])
                    err=max(float(np.max(np.abs(old[i,mask[i]]-oo[mask[i]]))),float(np.max(np.abs(new[i,mask[i]]-nn[mask[i]]))))
                    max_error=max(max_error,err)
                    assert np.allclose(old[i,mask[i]],oo[mask[i]],atol=1e-10,rtol=1e-8)
                    assert np.allclose(new[i,mask[i]],nn[mask[i]],atol=1e-10,rtol=1e-8)
                    a=selected(old[i],m);c=selected(new[i],m);g=[F(q) for q in m['guidance']];t=m['target'];rb=g[t]-g[a];ra=g[t]-g[c]
                    assert (r['global_index'],r['config'],r['record_index'],r['input_hash'])==(i,m['config'],m['record_index'],m['input_hash'])
                    assert (a,c,str(rb),str(ra))==(r['action_before'],r['action_candidate'],r['regret_before'],r['regret_candidate'])
                    flags=dict(changed=a!=c,regret_increased=ra>rb,regret_decreased=ra<rb,original_error=rb>0,
                        corrected_to_zero=rb>0 and ra==0,new_error=rb==0 and ra>0,teacher_before=a==t,teacher_after=c==t,
                        scalar_optimal_before=rb==0,scalar_optimal_after=ra==0,high_enter=rb<=F(1,20)<ra,high_exit=ra<=F(1,20)<rb,
                        mask_error=not m['mask'][c],H_error=not m['h_mask'][c],last_error=bool(m['last']) and not m['h_mask'][c],retry_error=bool(m['retry']) and not m['h_mask'][c])
                    assert flags==r['flags']
                    for key in ('all','config:'+m['config'],'critical:'+str(m['critical']),'region:'+m['region'],
                                'legal:'+('single' if sum(m['mask'])==1 else 'multiple'),
                                'config:'+m['config']+'|legal:'+('single' if sum(m['mask'])==1 else 'multiple')):
                        q=groups.setdefault(key,dict(states=0,counts=Counter(),before=F(0),after=F(0)))
                        q['states']+=1;q['counts'].update({k:int(val) for k,val in flags.items()})
                        if rb>0:q['before']+=rb;q['after']+=ra
                result=read(OUT/f'cells/{cell}.json')
                for key,q in groups.items():
                    ref=result['state_groups'][key]
                    assert q['states']==ref['states'] and dict(q['counts'])==ref['counts']
                    assert str(q['before'])==ref['original_error_G_sum'] and str(q['after'])==ref['candidate_error_G_sum']
                violations=0
                for j,(p,r) in enumerate(zip(pairs,ps)):
                    o=p['occurrences'][0];i=index[o['config'],o['record_index']];t,k=p['target'],p['competitor']
                    change=float((new[i,t]-new[i,k])-(old[i,t]-old[i,k]))
                    assert r['global_index']==i and r['pair_index']==j and r['G_gap']==o['gap']
                    assert abs(change-r['margin_change'])<=1e-10
                    violation=change < -1e-10;assert violation==r['margin_violation'];violations+=violation
                counts=groups['all']['counts'];gates=dict(every_state_exact_G_nonincrease=counts['regret_increased']==0,
                    all_protected_margins=violations==0,legal_H_last_retry=all(counts[k]==0 for k in ('mask_error','H_error','last_error','retry_error')))
                assert gates==result['gates'] and all(gates.values())==result['stage_A_pass']
                cell_reviews.append(dict(cell=cell,stage_A_pass=all(gates.values()),verified_states=n,verified_pairs=len(ps)))
                assert monotonic()-start<cfg['review_seconds']
    assert len(cell_reviews)==18 and max_error<=1e-10
    information=read(OUT/'information_audit.json');aliases=defaultdict(list);within=0
    for m,d in zip(inp,data['demos']):
        def numeric(j):
            a=np.asarray(d['features'][j],dtype='<f8').copy();a[a==0.]=0.;return a.tobytes().hex()
        legal=[j for j,q in enumerate(m['mask']) if q];g=[F(q) for q in m['guidance']]
        signature=tuple(sorted(numeric(j) for j in legal));aliases[signature].append({numeric(j) for j in legal if g[j]==g[m['target']]})
        classes=defaultdict(list)
        for j in legal:classes[numeric(j)].append(g[j])
        within+=sum(max(vv)-min(vv)>F(1,20) for vv in classes.values())
    conflicts=sum(not set.intersection(*members) for members in aliases.values())
    assert conflicts==len(information['conflicting_teacher_optimal_feature_classes'])
    assert within==len(information['within_feature_class_high_G_conflicts'])
    go=not conflicts and not within and all(r['stage_A_pass'] for r in cell_reviews)
    assert go==read(OUT/'summary.json')['stage_A_all_pass']
    write('review.json',dict(passed=True,cells=18,states=138240,pairs=53928,max_forward_absolute_error=max_error,
        independent_forward='NumPy linear/Tanh with frozen bundle parameters, no torch implementation reuse',
        teacher_alias_conflicts=conflicts,within_class_conflicts=within,synthetic_checks=4,
        stage_A_all_pass=go,rows=cell_reviews,seconds=monotonic()-start))
    write('decision.json',dict(candidate='legal-candidate mean pooling only',verification_complete=True,
        stage_A_all_pass=go,status='STAGE_A_PASS_REQUIRES_STAGE_B' if go else 'NO_GO',
        stage_B_started=False,repair_implemented=False,original_learner_modified=False,
        training_permission=False,training_updates=0,G8_original=False,G8_claims_closure=True,
        V3=False,Stage8C5_allowed=False,held_out_development=False,
        Learning_Benefit=False,Amortization_Benefit=False,Closed_loop_Benefit=False,RL_independent_necessity=False))
    files=[p for p in OUT.rglob('*') if p.is_file()]
    write('review_manifest.json',dict(bindings={**manifest['bindings'],**{p.relative_to(ROOT).as_posix():sha(p) for p in files}}))
    print('INDEPENDENT REVIEW PASS; scientific decision', 'NEEDS_STAGE_B' if go else 'NO_GO', 'max error',max_error)

if __name__=='__main__':main()
