import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import sys
import time
import subprocess
from .common import OUT,ROOT,REPO,CONFIG,A1,E5,S1,read,sha,write,text_file,rows_read,canonical,integrity,load_inputs,mismatches,memory_hash
from fractions import Fraction
from hashlib import sha256

def independent_pick(values,meta):
    import math
    allowed=[i for i,b in enumerate(meta['mask']) if b]
    assert allowed and all(math.isfinite(float(values[i])) for i in allowed)
    assert all(float(values[i])==float('-inf') for i,b in enumerate(meta['mask']) if not b)
    assert all(float(x)==float('-inf') for x in values[len(meta['mask']):])
    top=max(float(values[i]) for i in allowed)
    tied=[i for i in allowed if float(values[i])==top]
    ordered=sorted(tied,key=lambda i:(meta['deadlines'].get(meta['actions'][i],10**30),meta['actions'][i]))
    return ordered[0]

def independent_row(meta,old,new,declines,protected):
    score=list(map(Fraction,meta['guidance']));br=score[meta['target']]-score[old];nr=score[meta['target']]-score[new]
    assert br>=0 and nr>=0
    change=nr-br
    return {'config':meta['config'],'record_index':meta['record_index'],'baseline_index':old,'selected_index':new,
        'baseline_action':meta['actions'][old],'action':meta['actions'][new],
        'teacher_agreement':new==meta['target'],'teacher_optimal_agreement':nr==0,
        'baseline_regret':str(br),'regret':str(nr),'regret_change':{1:'increase',0:'unchanged',-1:'decrease'}[(change>0)-(change<0)],
        'action_changed':old!=new,'zero_to_positive':not br and nr>0,'positive_to_zero':br>0 and not nr,
        'high_regret_enter':br<=Fraction(1,20) and nr>Fraction(1,20),
        'high_regret_exit':br>Fraction(1,20) and nr<=Fraction(1,20),
        'mask_valid':bool(meta['mask'][new]),'H_valid':bool(meta['h_mask'][new]),
        'last_error':bool(meta['last'] and not meta['h_mask'][new]),
        'retry_error':bool(meta['retry'] and not meta['h_mask'][new]),
        'critical':meta['critical'],'region':meta['region'],
        'multiplicity':'single' if meta['mask'].count(True)==1 else 'multiple',
        'margin_decreased_pairs':declines,'protected_pairs':protected,'margin_decreased':declines!=0}

def independent_summary(rows):
    groups={}
    mandatory=['critical:False','critical:True','region:critical','region:high-confidence','region:free','multiplicity:single','multiplicity:multiple']
    for r in rows:
        labels=['all','config:'+r['config'],'multiplicity:'+r['multiplicity'],'critical:'+str(r['critical']),
            'region:'+r['region'],'config:'+r['config']+'|'+r['multiplicity']]
        for label in labels:groups.setdefault(label,[]).append(r)
    for label in mandatory:groups.setdefault(label,[])
    out={}
    keys=['action_changed','teacher_agreement','teacher_optimal_agreement','zero_to_positive','positive_to_zero',
        'high_regret_enter','high_regret_exit','last_error','retry_error','margin_decreased']
    for label,rs in groups.items():
        counts={};cross={}
        if rs:
            counts={k:sum(int(bool(r[k])) for r in rs) for k in keys}
            counts.update(mask_errors=sum(not r['mask_valid'] for r in rs),H_errors=sum(not r['H_valid'] for r in rs),
                protected_states=sum(r['protected_pairs']>0 for r in rs))
            for s in set(r['regret_change'] for r in rs): counts['regret_'+s]=sum(r['regret_change']==s for r in rs)
            for r in rs:
                k='margin=%d|action=%d|worse=%d'%(r['margin_decreased'],r['action_changed'],r['regret_change']=='increase')
                cross[k]=cross.get(k,0)+1
        total=sum((Fraction(r['regret']) for r in rs),Fraction(0))
        out[label]=dict(states=len(rs),counts=counts,cross=cross,mean_regret=str(total/len(rs)) if rs else None,
            max_regret=str(max(Fraction(r['regret']) for r in rs)) if rs else None,
            teacher_agreement_rate=counts['teacher_agreement']/len(rs) if rs else None,
            teacher_optimal_rate=counts['teacher_optimal_agreement']/len(rs) if rs else None)
    return out

def forward(policy,data,delta,alpha,c):
    import numpy as np
    from rl_training.stage8c4n_learning import torch,pack
    params={};cursor=0
    if delta is not None:
        for name,p in policy.named_parameters():
            n=p.numel();part=torch.from_numpy(delta[cursor:cursor+n].copy()).reshape(p.shape)
            params[name]=p.detach()+part*alpha;cursor+=n
        assert cursor==delta.size
    result=[]
    with torch.no_grad():
        for j in range(0,7680,c['batch_size']):
            args=pack(data['demos'][j:j+c['batch_size']])
            z=policy(*args) if delta is None else torch.func.functional_call(policy,params,args)
            result.append(z.detach().numpy())
    return np.vstack(result)

def review_cell(v,seed):
    import numpy as np
    from rl_training.stage8c4n_learning import torch,Learner
    torch.set_num_threads(1);c,data,meta,pairs=load_inputs()
    learner=Learner.load(ROOT/f'artifacts/stage8c4n/{v}/seed{seed}/checkpoint6.pt')
    memory=memory_hash(learner,torch);rng=sha256(torch.get_rng_state().numpy().tobytes()).hexdigest()
    saved=np.load(OUT/f'logits/{v}_seed{seed}.npz');baseline=forward(learner.policy,data,None,0,c)
    assert np.array_equal(baseline,saved['baseline'])
    pick=[independent_pick(z,m) for z,m in zip(baseline,meta)]
    expected_baseline=[independent_row(m,j,j,0,0) for m,j in zip(meta,pick)]
    assert list(rows_read(f'baseline/{v}_seed{seed}.jsonl.gz'))==expected_baseline
    recorded=read(OUT/f'cells/{v}_seed{seed}.json')
    assert independent_summary(expected_baseline)==recorded['baseline']
    for sid in c['train_configs']:
        e2=read(ROOT/f"artifacts/innovation_symmetry_audit/configs/{sid.split('/')[-1]}.json")
        offset=c['train_configs'].index(sid)*2560
        for r in e2['policy_choices']:
            if (r['variant'],r['seed'],r['checkpoint'])==(v,seed,6):
                root=next(x for x in e2['roots'] if x['root']==r['root'])
                assert pick[offset+root['record_index']]==r['selected']
    raw=np.asarray(read(ROOT/f'artifacts/innovation_optimizer_audit/cells/{v}_seed{seed}.json')['last_Adam_vector'],dtype=np.float64)
    projected=np.load(S1/f'cells/{v}_seed{seed}.npz')['projected']*np.sqrt(np.dot(raw,raw))
    offsets={s:i*2560 for i,s in enumerate(c['train_configs'])}
    ids=np.array([offsets[p['representative']['config']]+p['representative']['record_index'] for p in pairs])
    ts=np.array([p['target'] for p in pairs]);cs=np.array([p['competitor'] for p in pairs])
    base_margin=baseline[ids,ts]-baseline[ids,cs];a1=np.load(A1/f'finite/{v}_seed{seed}.npz')
    assert np.max(np.abs(base_margin-a1['baseline']))<=c['identity_tolerance']
    total=0
    for direction,delta in [('projected',projected),('raw_control',raw)]:
        for alpha in c['multipliers']:
            key=f'{direction}_{alpha}';z=forward(learner.policy,data,delta,alpha,c)
            # Forward construction is separate. Allow the original numerical tolerance,
            # but require identical exact greedy decisions as well as original margins.
            mask=np.isfinite(z);assert np.array_equal(mask,np.isfinite(saved[key]))
            assert np.max(np.abs(z[mask]-saved[key][mask]))<=c['identity_tolerance']
            new=[independent_pick(a,m) for a,m in zip(z,meta)]
            assert new==[independent_pick(a,m) for a,m in zip(saved[key],meta)]
            margin=z[ids,ts]-z[ids,cs]
            assert np.max(np.abs(margin-a1[key]))<=c['identity_tolerance']
            negative=margin-base_margin < -c['margin_tolerance']
            declines=[0]*7680;protected=[0]*7680
            for k,p in enumerate(pairs):
                for o in p['occurrences']:
                    idx=offsets[o['config']]+o['record_index'];protected[idx]+=1;declines[idx]+=int(negative[k])
            rows=[]
            for k,m in enumerate(meta):
                r=independent_row(m,pick[k],new[k],declines[k],protected[k])
                r.update(variant=v,seed=seed,direction=direction,multiplier=alpha);rows.append(r)
            stored=list(rows_read(f'rows/{v}_seed{seed}_{key}.jsonl.gz'));assert rows==stored
            rec=next(r for r in recorded['probes'] if (r['direction'],r['multiplier'])==(direction,alpha))
            assert rec['groups']==independent_summary(rows) and rec['protected_margin_decreases']==int(negative.sum())
            assert rec['groups']['all']['counts']['H_errors']==rec['groups']['all']['counts']['mask_errors']==0
            total+=len(rows)
    assert total==46080 and memory==memory_hash(learner,torch) and all(p.grad is None for p in learner.policy.parameters())
    assert rng==sha256(torch.get_rng_state().numpy().tobytes()).hexdigest()
    write(f'review_cells/{v}_seed{seed}.json',dict(passed=True,state_rows_checked=total,forward_units=7,
        original_E2_choices_restored=True,all_E5_A1_margins_restored=True,independent_metrics=True,memory_unchanged=True))
    print('reviewed',v,seed,flush=True)

def review_metadata(c,data,meta):
    for sid in c['train_configs']:
        name=sid.split('/')[-1];receipt=read(OUT/f'metadata/{name}.json')
        actions=[(r['tick'],r['action']) for r in rows_read(f'metadata/{name}_actions.jsonl.gz')]
        events=list(rows_read(f'metadata/{name}_events.jsonl.gz'))
        old=read(ROOT/f'artifacts/stage8c4n/teacher/{name}.json');rule=read(ROOT/f'artifacts/stage8c4h/rules/{name}_B4.json')
        assert sha256(str(actions).encode()).hexdigest()==old['action_hash']
        assert sha256(canonical(actions)).hexdigest()==receipt['action_hash']==rule['action_hash']
        assert sha256(canonical(events)).hexdigest()==receipt['event_hash']==rule['event_hash']
        assert receipt['metrics']==old['metrics'] and receipt['all_inputs_restored'] and receipt['full_FLUSH']
        scores=read(E5/f'scores/{name}.json')
        assert len(actions)==len(receipt['rows'])==len(scores)==2560
        for i,(m,r,g) in enumerate(zip(receipt['rows'],data['perconfig'][sid],scores)):
            assert m['record_index']==i and m['config']==sid and m['input_hash']==sha256(canonical(r)).hexdigest()
            assert m['mask']==list(r['mask']) and m['target']==r['target'] and m['guidance']==g['guidance']
            assert actions[i]==(m['tick'],m['actions'][m['target']])
            last=any(a>0 and b==0 for a,b in m['H'][:-1]);retry=not last and any(a==2 and b<2 for a,b in m['H'][:-1])
            assert m['last']==last and m['retry']==retry
            assert m['critical']==bool(last or retry or m['dominance'] is not None or sum(m['mask'])==1)
            assert m['region']==g['region']
            teacher=sorted([j for j,b in enumerate(m['mask']) if b],
                key=lambda j:(-Fraction(m['guidance'][j]),m['deadlines'].get(m['actions'][j],10**30),m['actions'][j]))[0]
            assert teacher==m['target']

def verify_seal():
    e=read(OUT/'evidence_manifest.json');bad=mismatches({**e['files'],**e['source_and_input_bindings']},e['external_runtime_bindings'])
    assert not bad,bad
    print(dict(read_only=True,workspace_bindings=len(e['files'])+len(e['source_and_input_bindings']),
        external_bindings=len(e['external_runtime_bindings']),mismatches=bad))

def main():
    if '--verify' in sys.argv: verify_seal();return
    if '--cell' in sys.argv: review_cell(sys.argv[-2],int(sys.argv[-1]));return
    start=time.monotonic();assert not integrity()
    c,data,meta,pairs=load_inputs();done=read(OUT/'completion.json');assert done['complete']
    from .test_design import checks
    assert checks()['passed'] and read(OUT/'design_tests.json')['passed']
    review_metadata(c,data,meta)
    for v in c['variants']:
        for seed in c['seeds']:
            remaining=min(c['model_timeout_seconds'],c['total_timeout_seconds']-(time.monotonic()-start));assert remaining>0
            try:
                proc=subprocess.run([sys.executable,'-m','r20_6g_tsn.research.innovation_behavior.review','--cell',v,str(seed)],
                    cwd=REPO,capture_output=True,text=True,timeout=remaining,creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
                log=dict(returncode=proc.returncode,stdout=proc.stdout,stderr=proc.stderr,timed_out=False)
            except subprocess.TimeoutExpired:
                log=dict(returncode=None,timed_out=True)
            write(f'review_logs/{v}_seed{seed}.json',log);print('review',v,seed,log,flush=True)
            if log['timed_out'] or log['returncode']!=0:
                write('review_failure.json',dict(stopped=True,variant=v,seed=seed,G8=False));raise RuntimeError('review single attempt failure')
    assert not integrity() and time.monotonic()-start<c['total_timeout_seconds']
    assert all(done[k]==0 for k in ('policy_updates','persistent_updates','held_out_semantic_reads','perturbed_checkpoints_saved'))
    assert done['teacher_replays']==3 and done['probe_state_rows']==414720 and done['baseline_units']==9 and done['probe_units']==54
    review=dict(passed=True,seconds=time.monotonic()-start,checks=['all_7680_metadata_action_event_endpoint_restored',
        'all_9_baseline_and_54_probe_forwards_recomputed','independent_selection_and_state_metrics',
        'all_414720_rows_and_strata_cross_tables_recomputed','original_E2_74_roots_and_E5_A1_margins_restored',
        'original_model_optimizer_RNG_counters_unchanged','single_attempt_budgets_and_zero_training_or_certification',
        'input_bindings_unchanged'],G8=False,training_permission=False)
    write('review.json',review)
    from .closure import build_package
    build_package()
    assert not integrity()
    entry=read(OUT/'entry.json');files={p.relative_to(REPO).as_posix():sha(p) for p in OUT.rglob('*') if p.is_file()}
    write('evidence_manifest.json',dict(files=files,source_and_input_bindings=entry['bindings'],
        external_runtime_bindings=entry['external_runtime_bindings'],G8=False,training_permission=False))
    verify_seal()

if __name__=='__main__': main()
