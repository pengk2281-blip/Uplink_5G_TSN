"""Independent scalar chain rule, tuple identity and fsum contributions.

Does not call the executor's hidden/gradient/key/category/aggregation functions.
"""
import hashlib
import struct
import time
from .common import (REPO, ROOT, OUT, BOUNDARY, PAIRS, CONFIG, read, rows, write, bindings,
                     bound_inputs, load_bundle, np, math, Fraction)


def identity(a):
    x, p, m, t, w = a
    return tuple(float(v) for v in x.ravel()) + tuple(bool(v) for v in p) + tuple(bool(v) for v in m) + (int(t), float(w))


def digest_identity(a):
    x, p, m, t, w = a
    h = hashlib.sha256(b'full-supervised-input-v1')
    h.update(b''.join(struct.pack('<d', 0. if float(v) == 0. else float(v)) for v in x.ravel()))
    h.update(bytes(int(v) for v in p)); h.update(bytes(int(v) for v in m))
    h.update(struct.pack('<q', int(t))); h.update(struct.pack('<d', 0. if float(w)==0. else float(w)))
    return h.hexdigest()


def independent_gradient(theta, a):
    x, p, mask, target, weight = a
    count = int(sum(p)); legal = [i for i in range(9) if mask[i]]
    assert count > 0 and int(target) in legal and not theta[2288:].any()
    pooled = [math.fsum(float(x[i, k]) for i in range(9) if p[i]) / count for k in range(27)]
    W1 = theta[:1728].reshape(32, 54).tolist(); W2 = theta[1760:2272].reshape(16, 32).tolist()
    h = {}
    for action in legal:
        u = x[action].tolist() + pooled
        first = [math.tanh(math.fsum(v*z for v,z in zip(row,u)) + float(theta[1728+j])) for j,row in enumerate(W1)]
        h[action] = [math.tanh(math.fsum(v*z for v,z in zip(row,first)) + float(theta[2272+j])) for j,row in enumerate(W2)]
    probability = 1. / len(legal)
    result = [float(weight) * (math.fsum(probability*h[i][k] for i in legal) - h[int(target)][k]) for k in range(16)]
    result.append(float(weight) * math.fsum(probability - float(i == int(target)) for i in legal))
    return result, h, len(legal)


def dot(a, b):
    return math.fsum(x*y for x,y in zip(a,b))


def direction(v, magnitude):
    eps = np.finfo(float).eps
    gamma = 260*eps/(1-260*eps)
    tol = 1e-10 + gamma*magnitude/(1-gamma)
    return 'unresolved' if abs(v) <= tol else 'positive' if v > 0 else 'negative'


def causal_label(d, count):
    if d['guide'] != 'negative': return 'guide_not_resolved_bad'
    if count == 0: return 'absent_numeric_class_external_bad'
    if d['self'] == 'positive' and d['external'] == 'negative': return 'self_good_external_bad'
    if d['self'] == 'negative': return 'self_already_bad'
    return 'mixed_or_unresolved'


def summarize(records):
    answer = {}
    for r in records:
        keys = ['all', 'config:'+r['config'], 'critical:'+str(r['critical']), 'region:'+r['region'],
                'multiplicity:'+r['multiplicity'], 'new_worse:'+str(r['new_worse_selected']),
                'visited_numeric:'+str(r['numeric_occurrences']>0),
                'config:'+r['config']+'|new_worse:'+str(r['new_worse_selected'])]
        for k in keys:
            if k not in answer: answer[k] = {'pairs':0,'categories':{},'reference':{},'guide':{},'exact_record_visited':0}
            q = answer[k]; q['pairs'] += 1; q['exact_record_visited'] += int(r['exact_record_occurrences']>0)
            for dst, value in [('categories',r['category']),('reference',r['directions']['reference']),('guide',r['directions']['guide'])]:
                q[dst][value] = q[dst].get(value,0)+1
    for config in ['prospective-v2/dev-normal','prospective-v2/dev-joint','prospective-v2/dev-stress']:
        for mult in ['single','multiple']:
            selected = [r for r in records if r['config']==config and r['multiplicity']==mult]
            answer['config:'+config+'|'+mult] = dict(pairs=len(selected), counts=None if not selected else {
                'new_worse_selected':sum(r['new_worse_selected'] for r in selected)}, note='N/A when no protected pairs in stratum')
    if 'multiplicity:single' not in answer: answer['multiplicity:single'] = dict(pairs=0,categories=None,reference=None,guide=None)
    return answer


def main():
    start = time.monotonic(); c = read(CONFIG); deadline = start + c['review_seconds']
    assert not (OUT/'review.json').exists() and not (OUT/'review_failure.json').exists()
    try:
        bindings(); execution = read(OUT/'execution_complete.json'); assert execution['complete']
        inp, data, pairs, index = bound_inputs()
        # Independent packing from the bound original ragged teacher rows.
        tx = np.zeros((7680,9,27)); tp = np.zeros((7680,9),dtype=bool); tm = tp.copy()
        for i, r in enumerate(data['demos']):
            tx[i,:len(r['features'])] = r['features']; tp[i,:len(r['features'])] = True; tm[i,:len(r['mask'])] = r['mask']
        tt = np.array([r['target'] for r in data['demos']]); tw = np.array([r['weight'] for r in data['demos']])
        teacher = (tx,tp,tm,tt,tw)
        state_cache = {}; seed_parameters = {}; verified = []; sample_count = pair_count = contribution_count = action_count = 0
        raw_sign_disagreements = raw_zero_gradient_disagreements = 0
        max_gradient_error = max_contribution_error = max_J_error = max_raw_sign_disagreement_value = 0.
        for method in ('B4','B5','B6'):
            for seed in (42,7,19):
                assert time.monotonic() < deadline, 'Independent review time limit'
                cell = f'{method}_seed{seed}_cp0'; old = read(BOUNDARY/f'cells/{cell}.json'); b = load_bundle(cell)
                assert old['original_update']==1 and old['lambda_guide']==1. and not b['theta_before'][2288:].any()
                theta = b['theta_before']
                if seed in seed_parameters: assert np.array_equal(theta,seed_parameters[seed])
                else: seed_parameters[seed]=theta
                for field, a in zip(('dx','dp','dm','dt','dw'),teacher): assert np.array_equal(b[field],a)
                def obtain(a):
                    nonlocal action_count
                    key = (seed,identity(a))
                    if key not in state_cache:
                        g,h,count = independent_gradient(theta,a); action_count += count
                        state_cache[key] = (g,h)
                    return state_cache[key]
                source_roles = [('static_a',b['ids']),('static_b',b['second'])] if method=='B5' else [('own',b['idx']),('static_a',b['ids'])]
                saved_samples = read(OUT/f'samples/{cell}.json'); assert saved_samples['source_roles']==[v[0] for v in source_roles]
                with np.load(OUT/f'vectors/{cell}.npz',allow_pickle=False) as z: v = {k:z[k] for k in z.files}
                assert v['contributions'].shape==(2996,256)
                independent_q = []; inputs = []; reconstructed = []; roles = []; groups = {}
                for role, selection in source_roles:
                    assert len(selection)==128; q = []
                    for j, n in enumerate(selection):
                        a = tuple(b[k][n] for k in ('x','p','mask','t','w')) if role=='own' else tuple(arr[n] for arr in teacher)
                        g,_ = obtain(a); q.append(g); independent_q.append(g); inputs.append(identity(a)); roles.append(role)
                        s = saved_samples['samples'][len(independent_q)-1]
                        gi = None if role=='own' else int(n); sid = old['config'] if gi is None else inp[gi]['config']
                        assert s['occurrence_index']==len(independent_q)-1 and s['stream_index']==j and s['role']==role
                        assert s['original_index']==int(n) and s['static_global_index']==gi and s['config']==sid
                        assert s['teacher_index']==int(a[3]) and s['weight']==float(a[4])
                        assert s['coefficient']==.5 and s['denominator']==128 and s['numeric_key']==digest_identity(a)
                        assert s['physical_identity']==('own_trajectory_record_not_matched_to_teacher_physical_state' if gi is None else 'original_teacher_record')
                        legal = int(sum(a[2])); assert s['legal_candidates']==legal
                        key = role+'|'+sid+'|'+('single' if legal==1 else 'multiple')
                        qg = groups.setdefault(key,dict(occurrences=0,exact_zero_gradient=0));qg['occurrences']+=1
                        # Raw floating zero is execution-representation dependent. Check
                        # every vector independently, retain that representation count,
                        # and report any different zero classification separately.
                        original_zero = not v['sample_unweighted_grad_readout'][len(independent_q)-1].any()
                        independent_zero = not any(g)
                        assert np.allclose(g,v['sample_unweighted_grad_readout'][len(independent_q)-1],atol=1e-10,rtol=1e-8)
                        raw_zero_gradient_disagreements += int(original_zero != independent_zero)
                        if legal == 1: assert original_zero and independent_zero
                        qg['exact_zero_gradient'] += int(original_zero)
                    source = np.zeros(2305); source[2288:]=[math.fsum(g[k] for g in q)/128 for k in range(17)]
                    assert not b['g_'+role][:2288].any()
                    assert np.allclose(source,b['g_'+role],atol=1e-10,rtol=1e-8),(cell,role)
                    max_gradient_error=max(max_gradient_error,float(np.max(np.abs(source-b['g_'+role]))))
                    reconstructed.append(source)
                assert len(independent_q)==256 and len(saved_samples['samples'])==256
                assert np.allclose(independent_q,v['sample_unweighted_grad_readout'],atol=1e-10,rtol=1e-8)
                scaled = [[value*.5/128 for value in g] for g in independent_q]
                assert np.allclose(scaled,v['sample_scaled_grad_readout'],atol=1e-10,rtol=1e-8)
                assert np.allclose(reconstructed,v['reconstructed_source_gradients'],atol=1e-10,rtol=1e-8)
                guide = .5*(reconstructed[0]+reconstructed[1]); assert np.allclose(guide,v['reconstructed_guide'],atol=1e-10,rtol=1e-8)
                original_guide = .5*(b['g_static_a']+b['g_static_b']) if method=='B5' else .5*(b['g_own']+b['g_static_a'])
                assert np.array_equal(original_guide,v['original_guide'])
                assert np.allclose(guide+(b['g_ppo'] if method=='B4' else 0.),b['g_total'],atol=1e-10,rtol=1e-8)
                parent = read(PAIRS/f'cells/{cell}.json'); J=np.load(PAIRS/f"jacobians/{parent['position']}.npy",mmap_mode='r',allow_pickle=False)
                assert not J[:,:2288].any() and not J[:,-1].any()
                stored = rows(OUT/f'rows/{cell}.jsonl.gz'); fresh=[]
                with np.load(BOUNDARY/f'bundles/{cell}.npz',allow_pickle=False) as z: before=z['logits_before'];after=z['logits_after']
                for i,(pair,r) in enumerate(zip(pairs,stored)):
                    if i%64==0:assert time.monotonic()<deadline,'Independent review time limit'
                    o=pair['occurrences'][0];assert len(pair['occurrences'])==1
                    gi=index[o['config'],o['record_index']];m=inp[gi]; a=tuple(arr[gi] for arr in teacher)
                    ref,h=obtain(a);target,competitor=pair['target'],pair['competitor']
                    row=J[i,2288:].tolist();analytic=[h[target][k]-h[competitor][k] for k in range(16)]+[0.]
                    max_J_error=max(max_J_error,max(abs(x-y) for x,y in zip(row,analytic)))
                    assert np.allclose(row,analytic,atol=1e-10,rtol=1e-8)
                    anchor_identity=identity(a);same=[anchor_identity==value for value in inputs]
                    exact=[s['static_global_index']==gi for s in saved_samples['samples']]
                    d=[-dot(row,g) for g in scaled]
                    error=float(np.max(np.abs(np.asarray(d)-v['contributions'][i])));max_contribution_error=max(max_contribution_error,error)
                    assert np.allclose(d,v['contributions'][i],atol=1e-10,rtol=1e-8),(cell,i)
                    values=dict(guide=math.fsum(d),self=math.fsum(z for z,match in zip(d,same) if match),
                        external=math.fsum(z for z,match in zip(d,same) if not match),reference=-dot(row,ref),
                        exact_record_self=math.fsum(z for z,match in zip(d,exact) if match),
                        cached_guide=-dot(row,original_guide[2288:].tolist()),
                        PPO=-dot(row,b['g_ppo'][2288:].tolist()) if method=='B4' else 0.)
                    mag=dict(guide=math.fsum(abs(z) for z in d),self=math.fsum(abs(z) for z,match in zip(d,same) if match),
                        external=math.fsum(abs(z) for z,match in zip(d,same) if not match),
                        reference=math.fsum(abs(x*y) for x,y in zip(row,ref)))
                    directions={k:direction(values[k],mag[k]) for k in mag}
                    legal=[j for j,ok in enumerate(m['mask']) if ok]
                    chosen=lambda scores:sorted(legal,key=lambda j:(-float(scores[j]),m['deadlines'].get(m['actions'][j],10**30),m['actions'][j]))[0]
                    bc,ac=chosen(before[gi]),chosen(after[gi]);G=[Fraction(g) for g in m['guidance']]
                    new_worse=ac==competitor and G[target]-G[ac]>G[target]-G[bc]
                    gap=G[target]-G[competitor];assert gap==Fraction(o['gap'])>Fraction('1/20')
                    expected=dict(cell=cell,pair_index=i,global_index=gi,config=m['config'],record_index=m['record_index'],
                        input_hash=m['input_hash'],numeric_key=digest_identity(a),critical=m['critical'],region=m['region'],
                        legal_candidates=len(legal),multiplicity='single' if len(legal)==1 else 'multiple',
                        teacher_index=target,competitor_index=competitor,G_gap=str(gap),
                        numeric_occurrences=sum(same),exact_record_occurrences=sum(exact),
                        same_numeric_own_occurrences=sum(match and role=='own' for match,role in zip(same,roles)),
                        same_numeric_different_static_records=sum(match and s['static_global_index'] is not None and s['static_global_index']!=gi for match,s in zip(same,saved_samples['samples'])),
                        new_worse_selected=new_worse,directions=directions,category=causal_label(directions,sum(same)),
                        reference_is_actual_batch_contribution=False,own_physical_identity_confirmed=False)
                    for key,value in expected.items():assert r[key]==value,(cell,i,key,r[key],value)
                    for key,value in values.items():
                        assert math.isclose(value,r['values'][key],abs_tol=1e-10,rel_tol=1e-8)
                        sign='positive' if value>0 else 'negative' if value<0 else 'zero'
                        if sign!=r['raw_signs'][key]:
                            raw_sign_disagreements+=1
                            max_raw_sign_disagreement_value=max(max_raw_sign_disagreement_value,abs(value),abs(r['values'][key]))
                    assert math.isclose(values['reference'],float(v['pair_reference'][i]),abs_tol=1e-10,rel_tol=1e-8)
                    for key,value in mag.items():assert math.isclose(value,r['magnitudes'][key],abs_tol=1e-10,rel_tol=1e-8)
                    for role in [v[0] for v in source_roles]:
                        value=math.fsum(z for z,ro in zip(d,roles) if ro==role)
                        assert math.isclose(value,r['role_contributions'][role],abs_tol=1e-10,rel_tol=1e-8)
                    assert set(r['source_configuration_contributions'])=={s['config'] for s in saved_samples['samples']}
                    for sid in r['source_configuration_contributions']:
                        value=math.fsum(z for z,s in zip(d,saved_samples['samples']) if s['config']==sid)
                        assert math.isclose(value,r['source_configuration_contributions'][sid],abs_tol=1e-10,rel_tol=1e-8)
                    fresh.append(expected); contribution_count+=256
                result=read(OUT/f'cells/{cell}.json');assert summarize(fresh)==result['groups']
                assert groups==result['sample_groups']
                sample_count+=256;pair_count+=len(fresh)
                verified.append(dict(cell=cell,pairs=len(fresh),samples=256,groups=summarize(fresh),passed=True))
                print('independent sample-gradient review',cell,flush=True)
        assert sample_count==2304 and pair_count==26964 and contribution_count==6902784
        bindings();assert time.monotonic()<deadline
        write('review.json',dict(passed=True,complete=True,cells=verified,pair_rows=pair_count,
            sample_gradient_occurrences=sample_count,sample_pair_contributions=contribution_count,
            independent_unique_supervised_inputs=len(state_cache),independent_legal_hidden_action_evaluations=action_count,
            raw_float_sign_disagreements=raw_sign_disagreements,engineering_sign_disagreements=0,
            max_raw_sign_disagreement_absolute_value=max_raw_sign_disagreement_value,
            raw_zero_gradient_disagreements=raw_zero_gradient_disagreements,
            max_source_gradient_error=max_gradient_error,max_contribution_error=max_contribution_error,max_J_error=max_J_error,
            seconds=time.monotonic()-start,independent_physical_own_identity_confirmed=False,
            policy_module_calls=0,autograd_calls=0,solver_calls=0,environment_replays=0,
            optimizer_step_calls=0,parameter_updates=0,training_permission=False,original_G8=False))
    except Exception as ex:
        write('review_failure.json',dict(passed=False,error=repr(ex),seconds=time.monotonic()-start,
              stopped=True,no_retry=True,training_permission=False,original_G8=False));raise


if __name__=='__main__':main()
