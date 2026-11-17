import sys
import time
from .common import *
from . import torch_impl as ti


def main():
    started=time.monotonic();cell=sys.argv[1];deadline=float(sys.argv[2]);torch=ti.torch
    torch.set_num_threads(1);rng=torch.random.get_rng_state().clone()
    cfg=read(ROOT/'configs/stage8c4n.json');old=read(BOUNDARY/f'cells/{cell}.json')
    variant=old['variant'];seed=old['seed'];cp=old['checkpoint'];assert cp in (0,3)
    b=bundle(cell);inp,data,pairs,index=bound_inputs();teacher=pack(data['demos'])
    for name,a in zip(('dx','dp','dm','dt','dw'),teacher):assert np.array_equal(b[name],a)
    checkpoint=torch.load(ROOT/f'artifacts/stage8c4n/{variant}/seed{seed}/checkpoint{cp}.pt',map_location='cpu',weights_only=False)
    group=checkpoint['optimizer']['param_groups'][0];assert len(checkpoint['optimizer']['param_groups'])==1
    assert group['lr']==cfg['learning_rate'] and group['eps']==cfg['adam_eps']
    assert group['betas']==(.9,.999) and group['weight_decay']==0 and not group['amsgrad'] and not group['maximize']
    layout=old['layout'];names=[name for name,shape,n in layout]
    theta_from_checkpoint=torch.cat([checkpoint['policy'][name].reshape(-1) for name in names])
    assert np.array_equal(theta_from_checkpoint.numpy(),b['theta_before'])
    mm=[];vv=[]
    for name,pid in zip(names,group['params']):
        param=checkpoint['policy'][name];state=checkpoint['optimizer']['state'].get(pid,{})
        if state:assert int(state['step'])==checkpoint['optimizer_steps']
        mm.append(state.get('exp_avg',torch.zeros_like(param)).reshape(-1))
        vv.append(state.get('exp_avg_sq',torch.zeros_like(param)).reshape(-1))
    assert np.array_equal(torch.cat(mm).numpy(),b['moment_m_before']) and np.array_equal(torch.cat(vv).numpy(),b['moment_v_before'])
    step=checkpoint['optimizer_steps']+1;assert step==old['original_update']
    lam=cfg['guide_schedule']['start']+(cfg['guide_schedule']['end']-cfg['guide_schedule']['start'])*cp/(cfg['episodes']-1)
    assert lam==old['lambda_guide']
    T=lambda a:torch.tensor(np.array(a,copy=True))
    tx,tp,tm,tt,tw=[T(a) for a in teacher]
    with np.load(OUT/'normalized_static_input.npz',allow_pickle=False) as f:rho=T(f['rho'])
    assert sha(OUT/'normalized_static_input.npz')==read(OUT/'input_transform.json')['sha']
    theta=T(b['theta_before']).requires_grad_(True);moment=T(b['moment_m_before']);variance=T(b['moment_v_before'])
    oldg=ti.combine(variant,lam,T(b['g_own']),T(b['g_static_a']),T(b['g_static_b']),T(b['g_ppo']))
    assert torch.allclose(oldg,T(b['g_total']),atol=1e-10,rtol=1e-8)
    og,_,_=ti.clipped(T(b['g_total']),cfg['max_grad_norm'])
    old_delta=ti.adam(og,moment,variance,step,group)
    assert torch.allclose(old_delta,T(b['delta_predicted']),atol=1e-10,rtol=1e-8)
    with torch.no_grad():fresh_before=ti.forward(theta,tx,tp,tm).numpy()
    assert np.allclose(fresh_before,b['logits_before'],atol=1e-10,rtol=1e-8)
    indices=[('static_a',b['ids'])]+([('static_b',b['second'])] if variant=='B5' else [])
    gradients={};static_before={};static_after={}
    for role,selected in indices:
        assert len(selected)==128;sel=T(selected)
        z=ti.forward(theta,tx[sel],tp[sel],tm[sel]);r=ti.cost(z,rho[sel],tw[sel])
        gradient=torch.autograd.grad(r,theta)[0].detach();ti.COUNTS['static_autograd_calls']+=1
        assert torch.isfinite(gradient).all()
        gradients[role]=gradient
        with torch.no_grad():static_before[role]=dict(CE=float(ti.ce(z,tt[sel],tw[sel])),R=float(r.detach()))
    def own_values(at):
        if variant=='B5':return dict(own=0.,PPO=0.)
        selected=b['idx'];z=ti.forward(at,T(b['x'][selected]),T(b['p'][selected]),T(b['mask'][selected]))
        return dict(own=float(ti.ce(z,T(b['t'][selected]),T(b['w'][selected]))),
            PPO=float(ti.ppo(z,T(b['action'][selected]),T(b['oldlogp'][selected]),T(b['adv'][selected]),cfg)) if variant=='B4' else 0.)
    with torch.no_grad():own_before=own_values(theta)
    totalg=ti.combine(variant,lam,T(b['g_own']),gradients['static_a'],gradients.get('static_b',torch.zeros(2305,dtype=torch.float64)),T(b['g_ppo']))
    clipped,norm,scale=ti.clipped(totalg,cfg['max_grad_norm']);delta=ti.adam(clipped,moment,variance,step,group)
    assert torch.isfinite(delta).all();assert time.monotonic()<deadline
    with torch.no_grad():
        candidate=theta+delta;after=ti.forward(candidate,tx,tp,tm).numpy()
        own_after=own_values(candidate)
        for role,selected in indices:
            sel=T(selected);z=ti.forward(candidate,tx[sel],tp[sel],tm[sel])
            static_after[role]=dict(CE=float(ti.ce(z,tt[sel],tw[sel])),R=float(ti.cost(z,rho[sel],tw[sel])))
    def losses(own,static,kind):
        sa=static['static_a'][kind];sb=static.get('static_b',{}).get(kind,0.)
        return dict(own_CE=own['own'],PPO=own['PPO'],static_A=sa,static_B=sb,
                    total=ti.combine(variant,lam,own['own'],sa,sb,own['PPO']))
    objectives=dict(original_before=losses(own_before,static_before,'CE'),original_after=losses(own_after,static_after,'CE'),
        proposed_before=losses(own_before,static_before,'R'),proposed_after=losses(own_after,static_after,'R'))
    for k,v in {'own':objectives['original_before']['own_CE'],'ppo':objectives['original_before']['PPO'],
                'static_a':objectives['original_before']['static_A'],'static_b':objectives['original_before']['static_B'],
                'total':objectives['original_before']['total']}.items():
        assert math.isclose(v,old['finite_objective_before'][k],abs_tol=1e-10,rel_tol=1e-8),(cell,k)
    state_rows=[]
    for i,m in enumerate(inp):
        if i%256==0:assert time.monotonic()<deadline
        original=choose(b['logits_before'][i],m);assert choose(fresh_before[i],m)==original
        reference=choose(b['logits_after'][i],m);action=choose(after[i],m);G=[F(g) for g in m['guidance']]
        t=m['target'];rb=G[t]-G[original];rr=G[t]-G[reference];ra=G[t]-G[action]
        flags=dict(changed=action!=original,regret_increased=ra>rb,regret_decreased=ra<rb,
            original_error=rb>0,corrected_to_zero=rb>0 and ra==0,new_error=rb==0 and ra>0,
            original_teacher_label=original==t,candidate_teacher_label=action==t,candidate_teacher_optimal=ra==0,
            high_regret_enter=rb<=F(1,20)<ra,high_regret_exit=ra<=F(1,20)<rb,
            better_than_reconstructed_Adam=ra<rr,worse_than_reconstructed_Adam=ra>rr,
            mask_error=not m['mask'][action],H_error=not m['h_mask'][action],
            last_error=bool(m['last']) and not m['h_mask'][action],retry_error=bool(m['retry']) and not m['h_mask'][action])
        state_rows.append(dict(cell=cell,global_index=i,config=m['config'],record_index=m['record_index'],input_hash=m['input_hash'],
            critical=m['critical'],region=m['region'],legal_candidates=sum(m['mask']),teacher_index=t,
            action_before=original,action_reconstructed_Adam=reference,action_candidate=action,
            regret_before=str(rb),regret_reconstructed_Adam=str(rr),regret_candidate=str(ra),flags=flags))
    pair_rows=[]
    for i,pair in enumerate(pairs):
        assert len(pair['occurrences'])==1;o=pair['occurrences'][0];gi=index[o['config'],o['record_index']];m=inp[gi]
        t,k=pair['target'],pair['competitor'];assert F(m['guidance'][t])-F(m['guidance'][k])==F(o['gap'])>F(1,20)
        bm=float(b['logits_before'][gi,t]-b['logits_before'][gi,k]);am=float(after[gi,t]-after[gi,k]);change=am-bm
        pair_rows.append(dict(cell=cell,pair_index=i,global_index=gi,config=m['config'],record_index=m['record_index'],
            input_hash=m['input_hash'],critical=m['critical'],region=m['region'],teacher_index=t,competitor_index=k,
            G_gap=o['gap'],margin_before=bm,margin_candidate=am,margin_change=change,margin_violation=change < -1e-10))
    sg=state_groups(state_rows);pg=pair_groups(pair_rows)
    dn=float(torch.linalg.vector_norm(delta));on=float(torch.linalg.vector_norm(T(b['delta_predicted'])))
    checks=gates(sg,pg,objectives,dn,on)
    save(f'vectors/{cell}.npz',static_A_gradient=gradients['static_a'].numpy(),
         static_B_gradient=gradients.get('static_b',torch.zeros(2305,dtype=torch.float64)).numpy(),
         candidate_total_gradient=totalg.numpy(),candidate_clipped_gradient=clipped.numpy(),
         candidate_delta=delta.numpy(),candidate_logits=after)
    rows_write(f'states/{cell}.jsonl.gz',state_rows);rows_write(f'pairs/{cell}.jsonl.gz',pair_rows)
    assert theta.grad is None and torch.equal(rng,torch.random.get_rng_state())
    assert np.array_equal(theta.detach().numpy(),b['theta_before']) and np.array_equal(moment.numpy(),b['moment_m_before']) and np.array_equal(variance.numpy(),b['moment_v_before'])
    assert time.monotonic()<deadline
    write(f'cells/{cell}.json',dict(cell=cell,original_variant=variant,candidate_label=variant+'-R_static',checkpoint=cp,
        complete=True,states=7680,pairs=2996,state_groups=sg,pair_groups=pg,gates=checks,scientific_pass=all(checks.values()),
        objectives=objectives,delta_norm=dn,original_delta_norm=on,delta_norm_ratio=dn/on if on else None,
        gradient_norm=norm,clip_scale=scale,group={k:group[k] for k in ('lr','eps','betas')},original_update=step,
        counts=dict(ti.COUNTS),static_sample_occurrences=128*len(indices),own_CE_cached_sample_occurrences=0 if variant=='B5' else 128,
        seconds=time.monotonic()-started,optimizer_step_calls=0,parameter_updates=0,checkpoint_saves=0,
        environment_replays=0,exact_O_calls=0,solver_calls=0,value_forward_calls=0,
        original_memory_tensors_unchanged=True,torch_global_RNG_unchanged=True,training_permission=False,original_G8=False))
    print(cell,'pass',all(checks.values()),'regret increased',sg['all']['counts']['regret_increased'],
          'corrected',sg['all']['counts']['corrected_to_zero'],'margin violations',pg['all']['margin_violations'],flush=True)


if __name__=='__main__':main()
