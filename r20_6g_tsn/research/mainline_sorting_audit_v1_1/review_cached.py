"""Independent per-state metric reconstruction; no learned modules imported."""
import math
import json
import time
from .common import REPO,ROOT,OUT,PARENT,CONFIG,read,sha,canonical,teacher_data,read_rows,write,check_bindings,F,np


def independent(row, demo, score, before, after, core, config):
    n=len(row['actions']);legal=[j for j,v in enumerate(row['mask']) if v]
    def chosen(z):
        assert all(math.isfinite(float(z[j])) if j in legal else float(z[j]) == -math.inf for j in range(9))
        return sorted(legal,key=lambda j:(-float(z[j]),row['deadlines'].get(row['actions'][j],10**30),row['actions'][j]))[0]
    b,a,t=chosen(before),chosen(after),row['target']
    g=[];zt=[];yt=[]
    for xs,us in zip(score['delta_X'],score['delta_U']):
        zv=[F(v['Z'])*F(x) for v,x in zip(score['debt'],xs)]
        yv=[F(0) if v['Y'] is None else -F(v['Y'])*F(u)/F(v['period'])**2 for v,u in zip(score['debt'],us)]
        zt.append(zv);yt.append(yv);g.append(sum(zv,F(0))+sum(yv,F(0)))
    assert list(map(str,g))==row['guidance']
    rb,ra=g[t]-g[b],g[t]-g[a]
    def fit(z):
        maximum=max(float(z[j]) for j in legal)
        centered=[float(z[j])-maximum for j in legal]
        den=sum(math.exp(v) for v in centered)
        lp=float(z[t])-maximum-math.log(den)
        return -lp*demo['weight'],math.exp(lp)
    cb,pb=fit(before);ca,pa=fit(after);delta=ca-cb
    optimal=[j for j in legal if g[j]==g[t]]
    peers=[j for j in legal if demo['features'][j]==demo['features'][t]]
    def flow(j):
        return 'idle' if row['actions'][j]=='idle' else row['actions'][j].split('/')[-2]
    oldterms={};newterms={}
    for dest,index in ((oldterms,b),(newterms,a)):
        for k,fid in enumerate(core['flowids']):
            dest[fid]=dict(Z_X=str(zt[t][k]-zt[index][k]),Y_U=str(yt[t][k]-yt[index][k]))
    d=dict(config=row['config'],record_index=row['record_index'],input_hash=row['input_hash'],tick=row['tick'],
        before_index=b,after_index=a,teacher_index=t,before_action=row['actions'][b],after_action=row['actions'][a],
        teacher_action=row['actions'][t],before_flow=flow(b),after_flow=flow(a),teacher_flow=flow(t),
        teacher_optimal_indices=optimal,feature_peer_indices=peers,
        regret_before=str(rb),regret_after=str(ra),regret_delta=str(ra-rb),
        regret_change='increase' if ra>rb else 'decrease' if ra<rb else 'unchanged',
        regret_terms_before=oldterms,regret_terms_after=newterms,
        changed=a!=b,zero_to_positive=not rb and ra>0,positive_to_zero=rb>0 and not ra,
        high_enter=rb<=F('1/20') and ra>F('1/20'),high_exit=ra<=F('1/20') and rb>F('1/20'),
        mask_error=a not in legal,H_error=not row['h_mask'][a],last_error=row['last'] and not row['h_mask'][a],
        retry_error=row['retry'] and not row['h_mask'][a],dominance_error=row['dominance'] is not None and a!=row['dominance'],
        point_before=b==t,point_after=a==t,optimal_before=rb==0,optimal_after=ra==0,
        multiplicity='single' if len(legal)==1 else 'multiple',critical=row['critical'],region=row['region'],
        last=row['last'],retry=row['retry'],teacher_multiple_optima=len(optimal)>1,
        CE_before=cb,CE_after=ca,CE_delta=delta,
        CE_direction='numerically_unresolved' if abs(delta)<=config['engineering_tolerance']['absolute'] else
            'decrease' if delta<0 else 'increase',
        teacher_probability_before=pb,teacher_probability_after=pa,
        teacher_strict_superiors_before=sum(float(before[j])>float(before[t]) for j in legal),
        teacher_strict_superiors_after=sum(float(after[j])>float(after[t]) for j in legal),
        teacher_logit_peers_before=sum(float(before[j])==float(before[t]) for j in legal),
        teacher_logit_peers_after=sum(float(after[j])==float(after[t]) for j in legal),
        all_legal_tied_before=all(float(before[j])==float(before[t]) for j in legal),
        teacher_to_after_margin_before=float(before[t])-float(before[a]),
        teacher_to_after_margin_after=float(after[t])-float(after[a]),
        original_E2_root=core['root'] is not None,original_E2_core=core['is_core'],
        inside_feature_class_before=b in peers,inside_feature_class_after=a in peers,
        teacher_after_features_identical=demo['features'][t]==demo['features'][a])
    return d


def keys(r):
    return ['all','config:'+r['config'],'multiplicity:'+r['multiplicity'],
        'config:'+r['config']+'|'+r['multiplicity'],'critical:'+str(r['critical']),'region:'+r['region'],
        'last:'+str(r['last']),'retry:'+str(r['retry']),'teacher_multiple_optima:'+str(r['teacher_multiple_optima']),
        'behavior:'+r['regret_change'],'CE:'+r['CE_direction'],'E2_core:'+str(r['original_E2_core']),
        'flow:'+r['before_flow']+'->'+r['after_flow']]


def aggregate_independent(rows):
    out={}
    flags=('changed','zero_to_positive','positive_to_zero','high_enter','high_exit','mask_error','H_error',
        'last_error','retry_error','dominance_error','point_before','point_after','optimal_before','optimal_after',
        'teacher_multiple_optima','all_legal_tied_before','teacher_after_features_identical')
    for r in rows:
        for key in keys(r):
            q=out.setdefault(key,dict(states=0,counts={k:0 for k in flags},cross={},regret_before=F(0),
                regret_after=F(0),regret_max_after=F(0),CE_before=0.,CE_after=0.,CE_delta=0.,
                CE_decline_contribution=0.,CE_rise_contribution=0.))
            q['states']+=1
            for k in flags:q['counts'][k]+=int(bool(r[k]))
            for k in ['increase','decrease','unchanged']:
                q['counts'].setdefault('regret_'+k,0);q['counts']['regret_'+k]+=int(r['regret_change']==k)
            for k in ['regret_before','regret_after']:q[k]+=F(r[k])
            q['regret_max_after']=max(q['regret_max_after'],F(r['regret_after']))
            for k in ['CE_before','CE_after','CE_delta']:q[k]+=r[k]
            if r['CE_delta']<0:q['CE_decline_contribution']+=r['CE_delta']
            else:q['CE_rise_contribution']+=r['CE_delta']
            ck=f"{r['CE_direction']}|regret={r['regret_change']}|action={r['changed']}"
            q['cross'][ck]=q['cross'].get(ck,0)+1
    for key in ('critical:False','critical:True','region:free','region:high-confidence','region:critical',
        'multiplicity:single','multiplicity:multiple','teacher_multiple_optima:False',
        'teacher_multiple_optima:True','E2_core:False','E2_core:True'):out.setdefault(key,None)
    for key,q in out.items():
        if q is None:
            out[key]=dict(states=0,counts=None,cross=None,mean_regret_after=None,mean_CE_delta=None)
        else:
            q['mean_regret_after']=str(q['regret_after']/q['states'])
            for k in ['regret_before','regret_after','regret_max_after']:q[k]=str(q[k])
            q['mean_CE_delta']=q['CE_delta']/q['states'];q['point_after_rate']=q['counts']['point_after']/q['states']
            q['optimal_after_rate']=q['counts']['optimal_after']/q['states']
    return out


def equivalent(a,b,config):
    if isinstance(a,float) or isinstance(b,float):
        assert isinstance(a,(int,float)) and isinstance(b,(int,float))
        assert math.isclose(a,b,abs_tol=config['engineering_tolerance']['absolute'],
                            rel_tol=config['engineering_tolerance']['relative']),(a,b)
    elif isinstance(a,dict):
        assert a.keys()==b.keys(),(a.keys(),b.keys())
        for k in a:equivalent(a[k],b[k],config)
    elif isinstance(a,list):
        assert len(a)==len(b)
        for v,w in zip(a,b):equivalent(v,w,config)
    else:assert a==b,(a,b)


def main():
    check_bindings();config=read(CONFIG)
    interruption=json.loads((OUT/'review_io_interruption.json').read_text(encoding='utf-8-sig'))
    start=time.monotonic()-interruption['elapsed_seconds']
    assert not (OUT/'review.json').exists()
    assert read(OUT/'execution_complete.json')['complete']
    data=teacher_data();original=[]
    for sid in config['train_configs']:
        name=sid.split('/')[-1]
        meta=read(ROOT/f'artifacts/innovation_behavior_risk/metadata/{name}.json')['rows']
        score=read(ROOT/f'artifacts/innovation_guard_feasibility/scores/{name}.json')
        symmetry=read(ROOT/f'artifacts/innovation_symmetry_audit/configs/{name}.json')
        roots={r['record_index']:r for r in symmetry['roots']}
        core_ids={p['root'] for p in symmetry['policy_choices'] if F(p['regret'])>0}
        flowids=sorted({a.split('/')[-2] for m in meta for a in m['actions'] if a!='idle'})
        for i,(m,s,d) in enumerate(zip(meta,score,data['perconfig'][sid])):
            assert m['input_hash']==__import__('hashlib').sha256(canonical(d)).hexdigest()
            root=roots.get(i)
            original.append((m,s,d,dict(root=root,flowids=flowids,is_core=root is not None and root['root'] in core_ids)))
    saved_inputs=list(read_rows('inputs.jsonl.gz'));assert len(original)==len(saved_inputs)==7680
    for i,((m,s,d,core),r) in enumerate(zip(original,saved_inputs)):
        expected=dict(global_index=i,**m,features=d['features'],weight=d['weight'],flowids=core['flowids'],
            exact_debt=s['debt'],delta_X=s['delta_X'],delta_U=s['delta_U'],
            original_E2_root=core['root'] is not None,
            original_E2_core=core['is_core'])
        assert expected==r
    cells=[]
    for variant in config['variants']:
        for seed in config['seeds']:
            for cp in config['checkpoints']:
                assert time.monotonic()-start<config['review_seconds'],'Review budget exhausted'
                cell=f'{variant}_seed{seed}_cp{cp}';stored=list(read_rows(f'rows/{cell}.jsonl.gz'))
                assert len(stored)==7680
                fresh=[]
                with np.load(PARENT/f'bundles/{cell}.npz',allow_pickle=False) as compressed:
                    arrays={k:compressed[k] for k in ('dx','dm','dt','logits_before','logits_after')}
                if arrays:
                    for i,((m,s,d,core),r) in enumerate(zip(original,stored)):
                        n=len(d['features']);assert arrays['dx'][i,:n].tolist()==d['features']
                        assert arrays['dm'][i,:n].tolist()==list(d['mask']) and arrays['dt'][i]==d['target']
                        z=independent(m,d,s,arrays['logits_before'][i],arrays['logits_after'][i],core,config)
                        exact={k:v for k,v in r.items() if k not in ['cell','global_index','CE_raw_direction']}
                        assert r['cell']==cell and r['global_index']==i
                        equivalent(z,exact,config)
                        assert r['CE_raw_direction']==('decrease' if r['CE_delta']<0 else 'increase' if r['CE_delta']>0 else 'unchanged')
                        fresh.append(z)
                equivalent(aggregate_independent(fresh),read(OUT/f'cells/{cell}.json')['groups'],config)
                cells.append(dict(cell=cell,rows=7680,passed=True));print('independent review',cell,flush=True)
    check_bindings();assert time.monotonic()-start<config['review_seconds']
    write('review.json',dict(passed=True,cells=cells,state_rows=138240,seconds=time.monotonic()-start,
        independent_action_G_contract_CE_and_aggregation=True,
        discrete_actions_and_fraction_values_exact=True,new_policy_forwards=0,new_gradients=0,
        optimizer_step_calls=0,full_training_failure_cause_proved=False,original_G8=False,
        io_repair_only=True,prior_interruption_seconds=interruption['elapsed_seconds'],
        total_budget_includes_interrupted_review=True))


if __name__=='__main__':main()
