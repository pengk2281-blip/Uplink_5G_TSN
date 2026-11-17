from collections import Counter, defaultdict
from fractions import Fraction as F
from pathlib import Path
from time import monotonic
import gzip
import json
import hashlib
import numpy as np
from ..mainline_sample_guidance_v1.common import bound_inputs,pack
from ..mainline_static_guidance_trial_v1.common import bundle,choose,state_groups,pair_groups

ROOT=Path(__file__).resolve().parents[3];BASE=ROOT/'r20_6g_tsn'
OUT=BASE/'artifacts/mainline_guidance_pool_check_20261008'
CONFIG=BASE/'configs/mainline_guidance_pool_check_20261008.json'
PROTO=BASE/'docs/MAINLINE_GUIDANCE_POOL_CHECK_20261008_PROTOCOL.md'
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(name,v):
    p=OUT/name;p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x',encoding='utf-8') as f:json.dump(v,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')
def rows_write(name,v):
    p=OUT/name;p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('xb') as raw,gzip.GzipFile(fileobj=raw,mode='wb',mtime=0) as f:
        for r in v:f.write((json.dumps(r,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n').encode())
def rows_read(p):
    with gzip.open(p,'rt',encoding='utf-8') as f:return [json.loads(x) for x in f]

def information_audit(inp,demos):
    groups=defaultdict(list);within=[];counts=Counter();sensitivity=Counter()
    for i,(m,d) in enumerate(zip(inp,demos)):
        x=np.asarray(d['features'],dtype='<f8');legal=[j for j,ok in enumerate(m['mask']) if ok]
        def key(j):
            a=x[j].copy();a[a==0]=0.;return a.tobytes().hex()
        keys=[key(j) for j in legal];signature=tuple(sorted(keys));g=[F(v) for v in m['guidance']]
        optimal={key(j) for j in legal if g[j]==g[m['target']]}
        groups[signature].append((i,optimal))
        bykey=defaultdict(list)
        for j in legal:bykey[key(j)].append(j)
        for vv in bykey.values():
            if max(g[j] for j in vv)-min(g[j] for j in vv)>F(1,20):within.append(dict(global_index=i,indices=vv))
        counts[str((len(x),len(legal)))]+=1
        old=x.mean(0);new=x[legal].mean(0)
        if not np.array_equal(old,new):sensitivity[m['config']]+=1
    conflicts=[];duplicates=0
    for members in groups.values():
        if len(members)>1:duplicates+=len(members)
        intersection=set.intersection(*(s for _,s in members))
        if not intersection:conflicts.append(dict(indices=[i for i,_ in members]))
    return dict(states=len(inp),legal_feature_multiset_groups=len(groups),repeated_state_occurrences=duplicates,
        conflicting_teacher_optimal_feature_classes=conflicts,within_feature_class_high_G_conflicts=within,
        all_pass=not conflicts and not within,present_and_legal_count_distribution=dict(counts),
        pool_changes_by_config=dict(sensitivity),
        limitation='absence of exact numerical alias conflicts in these data does not prove excluded candidates are causally irrelevant or guarantee generalization')

def candidate_forward(policy,x,present,mask):
    use=present & mask
    if not bool(use.any(1).all()):raise ValueError('no legal present candidate')
    pool=(x*use.unsqueeze(-1)).sum(1)/use.sum(1).unsqueeze(-1)
    import torch
    z=torch.cat((x,pool.unsqueeze(1).expand(-1,x.shape[1],-1)),dim=-1)
    return policy.net(z).squeeze(-1).masked_fill(~mask,-torch.inf)

def metrics(cell,inp,pairs,index,old,new):
    states=[];pp=[]
    for i,m in enumerate(inp):
        before=choose(old[i],m);after=choose(new[i],m);g=[F(v) for v in m['guidance']];t=m['target']
        rb=g[t]-g[before];ra=g[t]-g[after]
        flags=dict(changed=before!=after,regret_increased=ra>rb,regret_decreased=ra<rb,original_error=rb>0,
            corrected_to_zero=rb>0 and ra==0,new_error=rb==0 and ra>0,teacher_before=before==t,teacher_after=after==t,
            scalar_optimal_before=rb==0,scalar_optimal_after=ra==0,high_enter=rb<=F(1,20)<ra,high_exit=ra<=F(1,20)<rb,
            mask_error=not m['mask'][after],H_error=not m['h_mask'][after],
            last_error=bool(m['last']) and not m['h_mask'][after],retry_error=bool(m['retry']) and not m['h_mask'][after])
        states.append(dict(cell=cell,global_index=i,config=m['config'],record_index=m['record_index'],input_hash=m['input_hash'],
            critical=m['critical'],region=m['region'],legal_candidates=sum(m['mask']),teacher=t,
            action_before=before,action_candidate=after,regret_before=str(rb),regret_candidate=str(ra),flags=flags,
            logits_before=[float(v) if np.isfinite(v) else None for v in old[i]],
            logits_candidate=[float(v) if np.isfinite(v) else None for v in new[i]]))
    for j,p in enumerate(pairs):
        assert len(p['occurrences'])==1;o=p['occurrences'][0];i=index[o['config'],o['record_index']]
        t,k=p['target'],p['competitor'];assert F(inp[i]['guidance'][t])-F(inp[i]['guidance'][k])==F(o['gap'])>F(1,20)
        bm=float(old[i,t]-old[i,k]);am=float(new[i,t]-new[i,k])
        pp.append(dict(cell=cell,pair_index=j,global_index=i,config=inp[i]['config'],critical=inp[i]['critical'],region=inp[i]['region'],
            teacher=t,competitor=k,G_gap=o['gap'],margin_before=bm,margin_candidate=am,margin_change=am-bm,margin_violation=am-bm < -1e-10))
    sg=state_groups(states);pg=pair_groups(pp);c=sg['all']['counts']
    gates=dict(every_state_exact_G_nonincrease=c['regret_increased']==0,
        all_protected_margins=pg['all']['margin_violations']==0,
        legal_H_last_retry=all(c[k]==0 for k in ('mask_error','H_error','last_error','retry_error')))
    return states,pp,sg,pg,gates

def main():
    if (OUT/'entry.json').exists():raise FileExistsError('preserve single attempt')
    cfg=read(CONFIG);prior=BASE/'artifacts/model_trust_audit_20261008/delivery_manifest.json'
    protected={**read(prior)['bindings'],prior.relative_to(ROOT).as_posix():sha(prior)}
    for folder in ('mainline_boundary_attribution_v1','mainline_pair_direction_v1','mainline_sorting_audit_v1_1'):
        for p in (BASE/'artifacts'/folder).rglob('*'):
            if p.is_file():protected[p.relative_to(ROOT).as_posix()]=sha(p)
    protected.update({p.relative_to(ROOT).as_posix():sha(p) for p in (CONFIG,PROTO,*Path(__file__).parent.glob('*.py'))})
    write('entry.json',dict(config=cfg,bindings=protected,old_4N_binding_exception_retained=True,conditional_repair_only=True))
    assert not [p for p,h in protected.items() if sha(ROOT/p)!=h]
    start=monotonic();inp,data,pairs,index=bound_inputs();assert len(inp)==7680 and len(pairs)==2996
    audit=information_audit(inp,data['demos']);write('information_audit.json',audit)
    x,p,m,t,w=pack(data['demos'])
    from rl_training.stage8c4n_learning import Policy,torch,phash
    torch.set_num_threads(1);initial_rng=torch.random.get_rng_state().clone()
    tx,tp,tm=[torch.from_numpy(a) for a in (x,p,m)];results=[]
    for cp in cfg['checkpoints']:
        for variant in cfg['variants']:
            for seed in cfg['seeds']:
                begin=monotonic();assert begin-start<cfg['execution_seconds'];cell=f'{variant}_seed{seed}_cp{cp}'
                checkpoint=BASE/f'artifacts/stage8c4n/{variant}/seed{seed}/checkpoint{cp}.pt'
                saved=torch.load(checkpoint,map_location='cpu',weights_only=True)
                policy=Policy(seed);policy.load_state_dict(saved['policy']);policy.eval();before_hash=phash(policy)
                b=bundle(cell);theta=torch.cat([v.reshape(-1) for v in policy.state_dict().values()]).numpy()
                assert np.array_equal(theta,b['theta_before']) and before_hash==saved['policy_hash']
                with torch.no_grad():old=policy(tx,tp,tm).numpy();new=candidate_forward(policy,tx,tp,tm).numpy()
                assert np.array_equal(np.isneginf(old),np.isneginf(b['logits_before']))
                assert np.allclose(old[m],b['logits_before'][m],atol=1e-10,rtol=1e-8)
                assert all(choose(old[i],v)==choose(b['logits_before'][i],v) for i,v in enumerate(inp))
                ss,pp,sg,pg,gates=metrics(cell,inp,pairs,index,old,new)
                assert phash(policy)==before_hash and torch.equal(initial_rng,torch.random.get_rng_state())
                assert monotonic()-begin<cfg['per_cell_seconds'] and monotonic()-start<cfg['execution_seconds']
                rows_write(f'states/{cell}.jsonl.gz',ss);rows_write(f'pairs/{cell}.jsonl.gz',pp)
                result=dict(cell=cell,checkpoint=cp,variant=variant,seed=seed,states=7680,pairs=2996,
                    state_groups=sg,pair_groups=pg,gates=gates,stage_A_pass=all(gates.values()),
                    seconds=monotonic()-begin,weights_unchanged=True)
                write(f'cells/{cell}.json',result);results.append(result)
                print(cell,'compatible',result['stage_A_pass'],'regret+',sg['all']['counts']['regret_increased'],
                      'corrected',sg['all']['counts']['corrected_to_zero'],'margin-',pg['all']['margin_violations'],flush=True)
    changed=[p for p,h in protected.items() if sha(ROOT/p)!=h];assert not changed
    go=audit['all_pass'] and all(r['stage_A_pass'] for r in results)
    write('summary.json',dict(cells=len(results),states=sum(r['states'] for r in results),pairs=sum(r['pairs'] for r in results),
        stage_A_all_pass=go,information_all_pass=audit['all_pass'],stage_A_pass_cells=sum(r['stage_A_pass'] for r in results),
        rows=[dict(cell=r['cell'],pass_A=r['stage_A_pass'],counts=r['state_groups']['all']['counts'],
                   margin_violations=r['pair_groups']['all']['margin_violations']) for r in results],
        elapsed_seconds=monotonic()-start,protected_changes=changed,
        forward_batches=36,forward_state_occurrences=276480,gradients=0,optimizer_steps=0,parameter_updates=0,
        checkpoint_saves=0,environment_replays=0,new_teacher_queries=0,
        note='Stage A is a representation compatibility gate; zero initialized readout can pass without any repair. No learning or closed-loop gain claim.'))
    files=[p for p in OUT.rglob('*') if p.is_file()]
    assert sum(p.stat().st_size for p in files)<cfg['output_bytes']
    write('manifest.json',dict(bindings={**protected,**{p.relative_to(ROOT).as_posix():sha(p) for p in files}}))
    print('STAGE A', 'PASS_REQUIRES_STAGE_B' if go else 'NO_GO_STOP_NO_REPAIR',flush=True)

if __name__=='__main__':main()
