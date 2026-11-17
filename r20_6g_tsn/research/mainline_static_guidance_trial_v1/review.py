"""Independent numerical and metric review; no Torch/autograd or executor summaries."""
import time
from .common import OUT,ROOT,REPO,CONFIG,BOUNDARY,F,np,math,read,sha,bound_inputs,bundle,pack,rows_read,write,bindings
from . import numpy_impl as ni


def select(z,m):
    options=[(float(z[j]),m['deadlines'].get(a,10**30),a,j) for j,a in enumerate(m['actions']) if m['mask'][j]]
    assert options and all(np.isfinite(v[0]) for v in options)
    assert all(np.isneginf(z[j]) for j in range(9) if j>=len(m['mask']) or not m['mask'][j])
    top=max(q[0] for q in options)
    return sorted((q for q in options if q[0]==top),key=lambda q:(q[1],q[2]))[0][3]


def grouped_states(rows):
    groups={}
    for r in rows:
        cat='single' if r['legal_candidates']==1 else 'multiple'
        for label in ('all','config:'+r['config'],'critical:'+str(r['critical']),'region:'+r['region'],'legal:'+cat,'config:'+r['config']+'|legal:'+cat):
            q=groups.setdefault(label,{'states':0,'counts':{},'original_error_G_sum':F(0),'candidate_error_G_sum':F(0)})
            q['states']+=1
            for k,v in r['flags'].items():q['counts'][k]=q['counts'].get(k,0)+int(v)
            if F(r['regret_before'])>0:
                q['original_error_G_sum']+=F(r['regret_before']);q['candidate_error_G_sum']+=F(r['regret_candidate'])
    for q in groups.values():
        q['original_error_G_sum']=str(q['original_error_G_sum']);q['candidate_error_G_sum']=str(q['candidate_error_G_sum'])
    return groups


def grouped_pairs(rows):
    groups={}
    for r in rows:
        for label in ('all','config:'+r['config'],'critical:'+str(r['critical']),'region:'+r['region']):
            q=groups.setdefault(label,{'pairs':0,'margin_violations':0,'min_margin_change':None})
            q['pairs']+=1;q['margin_violations']+=int(r['margin_violation'])
            q['min_margin_change']=r['margin_change'] if q['min_margin_change'] is None else min(q['min_margin_change'],r['margin_change'])
    groups['legal:single']={'pairs':0,'margin_violations':None,'min_margin_change':None,'note':'N/A: protected pairs have two distinct legal actions'}
    return groups


def gate_values(s,p,o,n,old):
    counts=s['all']['counts'];err=counts['original_error']
    return {'all_protected_margins':p['all']['margin_violations']==0,
        'every_state_original_G_regret_nonincrease':counts['regret_increased']==0,
        'corrects_at_least_one_original_error':not err or counts['corrected_to_zero']>0,
        'original_error_G_sum_strictly_decreases':not err or F(s['all']['candidate_error_G_sum'])<F(s['all']['original_error_G_sum']),
        'original_same_batch_total_nonincrease':o['original_after']['total']<=o['original_before']['total'],
        'proposed_same_batch_total_nonincrease':o['proposed_after']['total']<=o['proposed_before']['total'],
        'displacement_not_degenerate':n>0 and n>=old/20,
        'legal_H_last_retry':sum(counts[k] for k in ('mask_error','H_error','last_error','retry_error'))==0}


def close(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys(),(a.keys(),b.keys())
        for k in a:close(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b):close(x,y)
    elif isinstance(a,float):assert math.isclose(a,b,abs_tol=1e-10,rel_tol=1e-8),(a,b)
    else:assert a==b,(a,b)


def main():
    assert not (OUT/'review.json').exists() and not (OUT/'review_failure.json').exists(),'One review only.'
    start=time.monotonic();cfg=read(CONFIG);deadline=start+cfg['review_seconds'];complete=read(OUT/'execution_complete.json');done=[]
    try:
        assert complete['complete'];bindings()
        inp,data,pairs,index=bound_inputs();dx,dp,dm,dt,dw=pack(data['demos']);c=read(ROOT/'configs/stage8c4n.json')
        rawG=[[F(g) for g in m['guidance']] for m in inp]
        rho=np.zeros((7680,9))
        for i,m in enumerate(inp):
            legal=[j for j,ok in enumerate(m['mask']) if ok];values=[rawG[i][j] for j in legal]
            hi=max(values);lo=min(values);assert rawG[i][m['target']]==hi
            for j in legal:rho[i,j]=float((hi-rawG[i][j])/(hi-lo)) if hi!=lo else 0.
        with np.load(OUT/'normalized_static_input.npz',allow_pickle=False) as z:assert np.array_equal(rho,z['rho'])
        assert sha(OUT/'normalized_static_input.npz')==read(OUT/'input_transform.json')['sha']
        expected=[f'{v}_seed{s}_cp{cp}' for v in cfg['variants'] for s in cfg['seeds'] for cp in cfg['checkpoints']]
        assert complete['cells']==expected
        maxima={'gradient':0.,'delta':0.,'logits':0.}
        for cell in expected:
            assert time.monotonic()<deadline;old=read(BOUNDARY/f'cells/{cell}.json');actual=read(OUT/f'cells/{cell}.json');b=bundle(cell)
            v=old['variant'];cp=old['checkpoint'];theta=b['theta_before']
            for name,a in zip(('dx','dp','dm','dt','dw'),(dx,dp,dm,dt,dw)):assert np.array_equal(a,b[name])
            lam=c['guide_schedule']['start']+(c['guide_schedule']['end']-c['guide_schedule']['start'])*cp/(c['episodes']-1)
            assert lam==old['lambda_guide'];group={'lr':c['learning_rate'],'eps':c['adam_eps'],'betas':[.9,.999]}
            assert group==actual['group'] and old['original_update']==actual['original_update']
            streams=[('static_a',b['ids'])]+([('static_b',b['second'])] if v=='B5' else [])
            newg={};oldg={};before={};after={}
            for role,ids in streams:
                assert len(ids)==128
                z,tape=ni.forward(theta,dx[ids],dp[ids],dm[ids]);rv,dl=ni.cost(z,dm[ids],rho[ids],dw[ids]);cv,cl=ni.ce(z,dm[ids],dt[ids],dw[ids])
                newg[role]=ni.backprop(theta,tape,dl);oldg[role]=ni.backprop(theta,tape,cl);before[role]={'CE':cv,'R':rv}
                assert np.allclose(oldg[role],b['g_'+role],atol=1e-10,rtol=1e-8)
            own=0.;pol=0.;before_own={'own':0.,'PPO':0.};after_own={'own':0.,'PPO':0.}
            if v!='B5':
                ids=b['idx'];z,tape=ni.forward(theta,b['x'][ids],b['p'][ids],b['mask'][ids])
                ov,dl=ni.ce(z,b['mask'][ids],b['t'][ids],b['w'][ids]);own=ni.backprop(theta,tape,dl);before_own['own']=ov
                assert np.allclose(own,b['g_own'],atol=1e-10,rtol=1e-8)
                if v=='B4':
                    pv,pl=ni.ppo(z,b['mask'][ids],b['action'][ids],b['oldlogp'][ids],b['adv'][ids],c)
                    pol=ni.backprop(theta,tape,pl);before_own['PPO']=pv
                    assert np.allclose(pol,b['g_ppo'],atol=1e-10,rtol=1e-8)
            def combine(ow,sa,sb,pp):
                if v=='B4':return pp+(.5*lam)*(ow+sa)
                if v=='B5':return (sa+sb)/2
                return (ow+sa)/2
            gradient=combine(b['g_own'],newg['static_a'],newg.get('static_b',np.zeros(2305)),b['g_ppo'])
            og=combine(own,oldg['static_a'],oldg.get('static_b',np.zeros(2305)),pol)
            assert np.allclose(og,b['g_total'],atol=1e-10,rtol=1e-8)
            delta,cg,gn,scale=ni.adam(gradient,b['moment_m_before'],b['moment_v_before'],old['original_update'],group,c['max_grad_norm'])
            od,_,_,_=ni.adam(b['g_total'],b['moment_m_before'],b['moment_v_before'],old['original_update'],group,c['max_grad_norm'])
            assert np.allclose(od,b['delta_predicted'],atol=1e-10,rtol=1e-8)
            candidate=theta+delta
            bz,_=ni.forward(theta,dx,dp,dm);az,_=ni.forward(candidate,dx,dp,dm);rz,_=ni.forward(theta+od,dx,dp,dm)
            for z,k in ((bz,'logits_before'),(rz,'logits_after')):assert np.allclose(z,b[k],atol=1e-10,rtol=1e-8)
            with np.load(OUT/f'vectors/{cell}.npz',allow_pickle=False) as f:stored={k:f[k] for k in f.files}
            for name,value in [('static_A_gradient',newg['static_a']),('static_B_gradient',newg.get('static_b',np.zeros(2305))),
                ('candidate_total_gradient',gradient),('candidate_clipped_gradient',cg),('candidate_delta',delta),('candidate_logits',az)]:
                assert np.allclose(value,stored[name],atol=1e-10,rtol=1e-8),(cell,name)
                finite=np.isfinite(value);error=float(np.max(np.abs(value[finite]-stored[name][finite])))
                key='logits' if name=='candidate_logits' else 'delta' if name=='candidate_delta' else 'gradient';maxima[key]=max(maxima[key],error)
            for role,ids in streams:
                z,_=ni.forward(candidate,dx[ids],dp[ids],dm[ids]);rv,_=ni.cost(z,dm[ids],rho[ids],dw[ids]);cv,_=ni.ce(z,dm[ids],dt[ids],dw[ids]);after[role]={'CE':cv,'R':rv}
            if v!='B5':
                ids=b['idx'];z,_=ni.forward(candidate,b['x'][ids],b['p'][ids],b['mask'][ids]);after_own['own']=ni.ce(z,b['mask'][ids],b['t'][ids],b['w'][ids])[0]
                if v=='B4':after_own['PPO']=ni.ppo(z,b['mask'][ids],b['action'][ids],b['oldlogp'][ids],b['adv'][ids],c)[0]
            objectives={}
            for label,kind,vals,ow in [('original_before','CE',before,before_own),('original_after','CE',after,after_own),('proposed_before','R',before,before_own),('proposed_after','R',after,after_own)]:
                sa=vals['static_a'][kind];sb=vals.get('static_b',{}).get(kind,0.)
                objectives[label]={'own_CE':ow['own'],'PPO':ow['PPO'],'static_A':sa,'static_B':sb,'total':combine(ow['own'],sa,sb,ow['PPO'])}
            close(objectives,actual['objectives']);states=[]
            for i,m in enumerate(inp):
                if i%256==0:assert time.monotonic()<deadline
                previous=select(bz[i],m);reference=select(rz[i],m);action=select(az[i],m);t=m['target'];G=rawG[i]
                assert previous==select(b['logits_before'][i],m) and reference==select(b['logits_after'][i],m)
                rb=G[t]-G[previous];rr=G[t]-G[reference];ra=G[t]-G[action]
                flags={'changed':previous!=action,'regret_increased':ra>rb,'regret_decreased':ra<rb,'original_error':rb>0,
                    'corrected_to_zero':rb>0 and not ra,'new_error':not rb and ra>0,'original_teacher_label':previous==t,
                    'candidate_teacher_label':action==t,'candidate_teacher_optimal':not ra,
                    'high_regret_enter':rb<=F(1,20) and ra>F(1,20),'high_regret_exit':ra<=F(1,20) and rb>F(1,20),
                    'better_than_reconstructed_Adam':ra<rr,'worse_than_reconstructed_Adam':ra>rr,'mask_error':not m['mask'][action],
                    'H_error':not m['h_mask'][action],'last_error':bool(m['last']) and not m['h_mask'][action],'retry_error':bool(m['retry']) and not m['h_mask'][action]}
                states.append({'cell':cell,'global_index':i,'config':m['config'],'record_index':m['record_index'],'input_hash':m['input_hash'],
                    'critical':m['critical'],'region':m['region'],'legal_candidates':sum(m['mask']),'teacher_index':t,'action_before':previous,
                    'action_reconstructed_Adam':reference,'action_candidate':action,'regret_before':str(rb),'regret_reconstructed_Adam':str(rr),'regret_candidate':str(ra),'flags':flags})
            recorded=rows_read(OUT/f'states/{cell}.jsonl.gz');assert recorded==states,(cell,'state rows')
            pairrows=[]
            for pi,pair in enumerate(pairs):
                assert len(pair['occurrences'])==1;o=pair['occurrences'][0];gi=index[(o['config'],o['record_index'])];m=inp[gi];t=pair['target'];k=pair['competitor']
                assert rawG[gi][t]-rawG[gi][k]==F(o['gap'])>F(1,20)
                # Before margin is the sealed original logit, matching the registered baseline.
                bm=float(b['logits_before'][gi,t]-b['logits_before'][gi,k]);am=float(az[gi,t]-az[gi,k]);ch=am-bm
                pairrows.append({'cell':cell,'pair_index':pi,'global_index':gi,'config':m['config'],'record_index':m['record_index'],
                    'input_hash':m['input_hash'],'critical':m['critical'],'region':m['region'],'teacher_index':t,'competitor_index':k,
                    'G_gap':o['gap'],'margin_before':bm,'margin_candidate':am,'margin_change':ch,'margin_violation':ch < -1e-10})
            close(pairrows,rows_read(OUT/f'pairs/{cell}.jsonl.gz'));sg=grouped_states(states);pg=grouped_pairs(pairrows)
            close(sg,actual['state_groups']);close(pg,actual['pair_groups'])
            dn=math.sqrt(math.fsum(float(x)*float(x) for x in delta));on=math.sqrt(math.fsum(float(x)*float(x) for x in b['delta_predicted']))
            checks=gate_values(sg,pg,objectives,dn,on);assert checks==actual['gates'] and all(checks.values())==actual['scientific_pass'],(cell,'unresolved gate disagreement')
            close(dn,actual['delta_norm']);close(on,actual['original_delta_norm']);close(gn,actual['gradient_norm']);close(scale,actual['clip_scale'])
            assert actual['counts']=={'network_forward_batches':6,'network_forward_state_occurrences':15872,'static_autograd_calls':2 if v=='B5' else 1}
            for k in ('optimizer_step_calls','parameter_updates','checkpoint_saves','environment_replays','exact_O_calls','solver_calls','value_forward_calls'):assert actual[k]==0
            assert actual['original_memory_tensors_unchanged'] and actual['torch_global_RNG_unchanged']
            done.append(cell);print('independent review',cell,'complete',flush=True)
        assert ni.COUNTS=={'network_forward_batches':126,'network_forward_state_occurrences':423936,'manual_backprop_calls':66},ni.COUNTS
        assert complete['counts']==cfg['expected_execution_counts'];bindings()
        assert sum(f.stat().st_size for f in OUT.rglob('*') if f.is_file())<cfg['output_bytes'] and time.monotonic()<deadline
        write('review.json',dict(passed=True,cells=done,states_checked=138240,pairs_checked=53928,full_source_gradients_checked=True,
            new_static_gradients_checked=24,original_static_CE_gradients_checked=24,own_CE_gradients_checked=12,PPO_gradients_checked=6,
            exact_action_and_regret_and_gate_agreement=True,maximum_absolute_errors=maxima,counts=ni.COUNTS,
            seconds=time.monotonic()-start,original_file_hash_mismatches=0,optimizer_step_calls=0,checkpoint_saves=0,training_permission=False,
            separate_forward_manual_chain_rule_scalar_Adam_and_metrics=True,certification_semantic_reads=0))
    except Exception as ex:
        write('review_failure.json',dict(error=repr(ex),completed_cells=done,seconds=time.monotonic()-start,stopped=True,no_retry=True,training_permission=False));raise


if __name__=='__main__':main()
