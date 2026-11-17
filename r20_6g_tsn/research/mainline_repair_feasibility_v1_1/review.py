"""Independent fsum/binary-rational verification. No solver or torch import."""
import time
from .common import REPO,ROOT,SOURCE,BOUNDARY,OUT,CONFIG,read,read_rows,write,check_bindings,np,math,Fraction


def close(a,b,c):
    assert math.isclose(float(a),float(b),abs_tol=c['engineering_tolerance']['absolute'],
                        rel_tol=c['engineering_tolerance']['relative']),(a,b)


def dot(row,vector):
    return math.fsum(float(a)*float(b) for a,b in zip(row,vector))


def norm(vector):
    return math.sqrt(math.fsum(float(x)*float(x) for x in vector))


def binary_null(J,g,weights,eta):
    nonzero=[i for i,v in enumerate(weights) if v]
    parts={i:float(weights[i]).as_integer_ratio() for i in nonzero}
    en,ed=float(eta).as_integer_ratio()
    for k in range(J.shape[1]):
        terms=[]
        for i in nonzero:
            jn,jd=float(J[i,k]).as_integer_ratio(); wn,wd=parts[i]
            terms.append((jn*wn,jd*wd))
        gn,gd=float(g[k]).as_integer_ratio();terms.append((-en*gn,ed*gd))
        denominator=max(v[1] for v in terms)
        numerator=sum(n*(denominator//d) for n,d in terms)
        if numerator:
            return dict(exact_zero=False,first_nonzero_column=k,
                first_exact_residual=str(Fraction(numerator,denominator)),support=len(nonzero))
    return dict(exact_zero=True,first_nonzero_column=None,first_exact_residual=None,support=len(nonzero))


def dual_bound(J,g,E,y,eta,norms):
    eps=np.finfo(float).eps; count=len(y)+4; gamma=count*eps/(1-count*eps)
    residual=[]; envelopes=[]
    for k in range(J.shape[1]):
        products=[float(J[i,k])*float(y[i]) for i in range(len(y))]
        products.append(-eta*float(g[k]))
        s=math.fsum(products);mag=math.fsum(abs(v) for v in products)
        error=math.nextafter(gamma*mag/(1-gamma)/(1-4*eps)+count*np.nextafter(0.,1.),math.inf)
        residual.append(s);envelopes.append(math.nextafter(abs(s)+error,math.inf))
    # The denominator bound includes both each row norm and the final positive sum.
    terms=[float(y[i])*float(norms[i]) for i in range(len(y)) if E[i]]
    S=math.fsum(terms); n=len(y)+J.shape[1]+8; sg=n*eps/(1-n*eps)
    low=math.nextafter(S*(1-sg)-count*np.nextafter(0.,1.),-math.inf)
    ng=(J.shape[1]+4)*eps/(1-(J.shape[1]+4)*eps)
    numerator=math.nextafter(norm(envelopes)/(1-ng),math.inf)
    upper=math.nextafter(numerator/low,math.inf) if low>0 else None
    return dict(error_weighted_norm_sum=S,residual_norm=norm(residual),rho_upper=upper,lower_S=low)


def groups(records):
    answer={}
    for r in records:
        keys=['all',f"config:{r['config']}",f"critical:{r['critical']}",f"region:{r['region']}",
              f"error_reason:{r['error_reason']}"]
        for k in keys:
            if k not in answer:answer[k]={'pairs':0,'errors':0,'exact_conflict_member':0}
            answer[k]['pairs']+=1;answer[k]['errors']+=int(r['in_E'])
            answer[k]['exact_conflict_member']+=int(r['exact_conflict_member'])
    return answer


def main():
    start=time.monotonic();c=read(CONFIG)
    assert not (OUT/'review.json').exists() and not (OUT/'review_failure.json').exists()
    try:
        check_bindings();execution=read(OUT/'execution_complete.json')
        from ..mainline_pair_direction.common import bound_inputs
        inp,data,pairs,index=bound_inputs()
        verified=[];independent_states={};row_count=0;primal_count=dual_count=null_count=resolved_count=0;disagreements=[]
        for path in sorted((OUT/'cells').glob('*.json')):
            assert time.monotonic()-start<c['review_seconds'],'Independent review budget exhausted'
            result=read(path);cell=result['cell'];position=result['position']
            J=np.load(SOURCE/f'jacobians/{position}.npy',allow_pickle=False)
            with np.load(BOUNDARY/f'bundles/{cell}.npz',allow_pickle=False) as source:
                g=source['g_total'];delta=source['delta_predicted'];before=source['logits_before']
            with np.load(OUT/f'vectors/{cell}.npz',allow_pickle=False) as saved:
                v={k:saved[k] for k in saved.files}
            stored=read_rows(OUT/f'rows/{cell}.jsonl.gz');assert len(stored)==len(pairs)==2996
            fresh=[];E=[];norms=[]
            for i,(pair,r) in enumerate(zip(pairs,stored)):
                if i%128==0:assert time.monotonic()-start<c['review_seconds'],'Independent review budget exhausted'
                occ=pair['occurrences'];assert len(occ)==1
                o=occ[0];gi=index[o['config'],o['record_index']];m=inp[gi]
                t,j=pair['target'],pair['competitor'];legal=[k for k,ok in enumerate(m['mask']) if ok]
                assert m['target']==t and t in legal and j in legal
                top=sorted(legal,key=lambda k:(-float(before[gi,k]),m['deadlines'].get(m['actions'][k],10**30),m['actions'][k]))[0]
                margin=float(before[gi,t])-float(before[gi,j])
                reason='negative_margin' if margin<0 else 'wrong_exact_tie' if margin==0 and top==j else None
                gap=Fraction(m['guidance'][t])-Fraction(m['guidance'][j]);assert gap==Fraction(o['gap'])>Fraction('1/20')
                n=norm(J[i]);norms.append(n);E.append(reason is not None)
                conflict=result['exact_conflict_pair'] is not None and i in result['exact_conflict_pair']
                expected=dict(cell=cell,pair_index=i,config=m['config'],record_index=m['record_index'],global_index=gi,
                    input_hash=m['input_hash'],critical=m['critical'],region=m['region'],G_gap=str(gap),
                    teacher_index=t,competitor_index=j,margin_before=margin,before_choice=top,in_E=reason is not None,
                    error_reason=reason,J_norm=n,exact_conflict_member=conflict,
                    primal_J_dot=None,dual_weight=None if 'dual_y' not in v else float(v['dual_y'][i]))
                for key in expected:
                    if key=='primal_J_dot':continue
                    if isinstance(expected[key],float):close(expected[key],r[key],c)
                    else:assert expected[key]==r[key],(cell,key,expected[key],r[key])
                if 'primal_d' in v:
                    exact_dot=dot(J[i],v['primal_d']);expected['primal_J_dot']=exact_dot
                    magnitude=math.fsum(abs(float(a)*float(b)) for a,b in zip(J[i],v['primal_d']))
                    gamma=(J.shape[1]+4)*np.finfo(float).eps/(1-(J.shape[1]+4)*np.finfo(float).eps)
                    bound=gamma*magnitude/(1-gamma)+c['engineering_tolerance']['absolute']
                    assert abs(exact_dot-r['primal_J_dot'])<=bound,(cell,i,exact_dot,r['primal_J_dot'],bound)
                else:assert r['primal_J_dot'] is None
                fresh.append(expected)
            E=np.asarray(E,dtype=bool);norms=np.asarray(norms)
            assert np.array_equal(E,v['E']) and int(E.sum())==result['errors']
            assert np.allclose(norms,v['J_norms'],atol=c['engineering_tolerance']['absolute'],rtol=c['engineering_tolerance']['relative'])
            assert groups(fresh)==result['groups']
            exactcols=[j for j in range(J.shape[1]) if any(J[:,j]!=0.) or g[j]!=0.]
            assert len(exactcols)==result['active_columns'];close(norm(delta),result['radius'],c)
            pm=None;dm=None;verified_classification=result['classification']
            assert result['objective_row_present']==bool(np.any(g!=0.))
            assert float(v['objective_scale'][0])==float(np.linalg.norm(g))
            close(norm(g),result['gradient_norm'],c)
            if 'primal_d' in v:
                d=v['primal_d'];assert d.shape==(2305,) and np.isfinite(d).all()
                normalized=np.array([r['primal_J_dot']/n if n else 0. for r,n in zip(fresh,norms)])
                gd=dot(g,d);gn=norm(g);dn=norm(d);emin=min(normalized[E]) if E.any() else None
                rho=float(emin/dn) if emin is not None and dn else None
                feasible=min(normalized)>=-1e-10 and (emin is None or emin>=1-1e-10) and (gd/gn if gn else 0.)<=1e-10
                resolved=bool(feasible and (not E.any() or rho is not None and rho>1e-10))
                pm=dict(numerically_feasible=bool(feasible),positive_rho_resolved=resolved,rho_point_estimate=rho,
                    min_normalized_protection=float(min(normalized)),min_normalized_error=None if emin is None else float(emin),
                    normalized_objective_dot=gd/gn if gn else 0.)
                primal_count+=1
                preliminary=result['classification']=='numerically_feasible_positive_rho'
                if preliminary!=resolved:
                    disagreements.append(dict(cell=cell,preliminary_resolved=preliminary,independent_resolved=resolved))
                    verified_classification='blocked_independent_primal_disagreement'
                if preliminary and resolved:resolved_count+=1
            if 'dual_y' in v:
                dual_count+=1
                raw_y=v['raw_dual_y'];raw_eta=float(v['raw_dual_eta'][0]);y=v['dual_y'];eta=float(v['dual_eta'][0])
                if result['dual_origin']=='normalized_LP_mapped_to_original':
                    ny=v['normalized_raw_dual_y'];ne=float(v['normalized_raw_dual_eta'][0])
                    inverse=np.array([float(w)/float(n) if n else 0. for w,n in zip(ny,v['J_norms'])])
                    objective_norm=float(v['objective_scale'][0])
                    inverse_eta=ne/objective_norm if result['objective_row_present'] else 0.
                    assert np.array_equal(inverse,raw_y) and inverse_eta==raw_eta
                    assert len(ny)==2996 and (result['objective_row_present'] or ne==0.)
                assert np.array_equal(y,np.array([max(float(a),0.) for a in raw_y])) and eta==max(raw_eta,0.)
                assert y.shape==(2996,) and (y>=0).all() and eta>=0
                null=binary_null(J,g,y,eta);dm=dual_bound(J,g,E,y,eta,norms);dm['exact_null']=null
                assert null==result['dual']['exact_null']
                if null['exact_zero'] and dm['error_weighted_norm_sum']>0:null_count+=1
                close(dm['error_weighted_norm_sum'],result['dual']['error_weighted_norm_sum'],c)
                # Independent arithmetic also confirms the saved enclosure dominates the actual residual.
                upper=result['dual']['conservative_rho_upper_bound']
                if upper is not None and dm['error_weighted_norm_sum']>0:
                    assert upper>=dm['residual_norm']/dm['error_weighted_norm_sum'],(cell,upper,dm)
                if result['classification'].startswith('certified_infeasible'):
                    assert null['exact_zero'] and dm['error_weighted_norm_sum']>0
                if result['classification']=='blocked_near_zero_rho_upper_bound':
                    if dm['rho_upper'] is None or dm['rho_upper']>1e-10:
                        verified_classification='blocked_independent_upper_bound_unconfirmed'
            if result['classification']=='certified_infeasible_exact_opposite_pairs':
                a,b=result['exact_conflict_pair'];assert (E[a] or E[b]) and any(J[a]!=0.)
                assert all(float(x)==-float(y) for x,y in zip(J[a],J[b]))
            if result['classification']=='certified_infeasible_zero_error_J':
                assert all(E[i] and not any(J[i]!=0.) for i in result['zero_error_pairs'])
            independent_states[result['classification']]=independent_states.get(result['classification'],0)+1
            row_count+=len(fresh);verified.append(dict(cell=cell,pairs=len(fresh),errors=int(E.sum()),
                execution_classification=result['classification'],classification=verified_classification,primal=pm,dual=dm,passed=True))
            print('independent LP-certificate review',cell,result['classification'],flush=True)
        assert row_count==execution['pair_rows'] and len(verified)==execution['cells_completed']
        assert independent_states==execution['classifications'];check_bindings()
        assert time.monotonic()-start<c['review_seconds']
        write('review.json',dict(passed=True,complete=execution['complete'],cells=verified,pair_rows=row_count,
            seconds=time.monotonic()-start,independent_error_set=True,independent_aggregation=True,solver_calls=0,
            independent_primal_points=primal_count,independent_dual_vectors=dual_count,
            independent_exact_null_certificates=null_count,independent_resolved_primal_points=resolved_count,
            independent_primal_disagreements=disagreements,
            first_gate_passed=execution['complete'] and len(verified)==18 and all(v['classification']=='numerically_feasible_positive_rho' for v in verified),
            new_policy_forwards=0,new_autograd_calls=0,optimizer_step_calls=0,
            original_G8=False,training_permission=False))
        write('review_coverage.json',dict(pair_rows_checked=row_count,independent_primal_points=primal_count,
            independent_dual_vectors=dual_count,independent_exact_null_certificates=null_count,
            independent_resolved_primal_points=resolved_count,independent_primal_disagreements=disagreements,
            solver_calls=0))
    except Exception as ex:
        write('review_failure.json',dict(passed=False,error=repr(ex),seconds=time.monotonic()-start,
            stopped=True,no_retry=True,training_permission=False,original_G8=False))
        raise


if __name__=='__main__':
    main()
