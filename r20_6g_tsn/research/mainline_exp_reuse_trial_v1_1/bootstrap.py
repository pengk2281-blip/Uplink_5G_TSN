"""Prepare new supervision scope before registration; old trials stay closed."""
from pathlib import Path
import json
HERE=Path(__file__).resolve().parent
BASE=HERE.parents[1]
OLD=BASE/'research/mainline_marshal_guard_trial_v1'

def emit(name,text):
    with (HERE/name).open('x',encoding='utf-8') as f:f.write(text)

def main():
    for name in ('common.py','run.py','bridge.py','constructor.py','runtime.py','checks.py','review.py','finalize_base.py','finalize.py'):
        t=(OLD/name).read_text(encoding='utf-8')
        t=t.replace('mainline_marshal_guard_trial','mainline_exp_reuse_trial').replace('MAINLINE_MARSHAL_GUARD_TRIAL','MAINLINE_EXP_REUSE_TRIAL')
        t=t.replace('mainline_marshal_guard_adapter_v1','mainline_exp_reuse_adapter_v1')
        t=t.replace('MARSHAL_GUARD_FINITE_ENTRANCE_PASSED','EXP_REUSE_FINITE_ENTRANCE_PASSED')
        t=t.replace('MARSHAL_GUARD_ADAPTER_PREFLIGHT_PASSED_RESEARCH_NOT_REGISTERED','EXP_REUSE_ADAPTER_PREFLIGHT_PASSED_RESEARCH_NOT_REGISTERED')
        if name=='constructor.py':t=t.replace('MarshalConstructor','ExpReuseConstructor')
        elif name=='runtime.py':
            at='def cell_main(cell):'
            extra="""def archive_exp(out,cell,obj):
    write_at(out,'exp_runtime/'+cell+'.json',dict(plan=obj.plan['exp_reuse'],normal_return=True,
        counts=obj.exp_counts,signed_value_calls=obj.signed_counts['signed_value_calls'],
        memo_retained=False,new_archive_calculations=0))

"""
            t=t.replace(at,extra+at).replace('archive_marshal(RUN,cell,obj);verify','archive_marshal(RUN,cell,obj);archive_exp(RUN,cell,obj);verify')
        elif name=='checks.py':
            t=t.replace('parent_adapter250_and_independent97_inherited=True','parent_adapter262_and_independent109_inherited=True')
            at="            control=obj.initial_builtin_control"
            extra="""            runtime.archive_exp(PREP,obj.cell,obj)
            er=read(PREP/'exp_runtime'/f'{obj.cell}.json');counts=er['counts']
            assert er['plan']==obj.plan['exp_reuse'] and er['new_archive_calculations']==0 and not er['memo_retained']
            assert counts['evaluations']==er['signed_value_calls'] and counts['requests']==counts['calls']+counts['hits']
            assert counts['hits']>0 and not obj.exp_record['persistent_memos']
            names.extend(variant+'_'+s for s in ('exp_constructor_actual_reached','exp_counts_and_ephemeral_only','exp_archive_without_new_calculation'))
"""
            assert at in t;t=t.replace(at,extra+at)
        elif name=='review.py':
            at='def main():'
            extra="""def exp_review(end):
    ex=read(RUN/'execution.json');complete=set(ex['completed']);rows=[]
    parent=read(ADAPTER/'implementation_checks.json')['cases'][0]['exp_reuse']
    for file in sorted((RUN/'representation').glob('*.json')):
        deadline(end);cell=file.stem;plan=read(file)['exp_reuse'];assert plan==parent
        assert plan['private_per_state_per_evaluation'] and not plan['persistent_memos']
        assert plan['flags_restored'] and not plan['exceptions_cached'] and plan['all_original_arithmetic_and_final_gates_retained']
        for path,value in plan['sources'].items():assert sha(Path(path))==value
        row=dict(cell=cell,completed=cell in complete,actual_exp_plan_verified=True,returned_counts=None)
        if cell in complete:
            a=read(RUN/'exp_runtime'/f'{cell}.json');s=read(RUN/'signed_runtime'/f'{cell}.json');c=a['counts']
            assert a['normal_return'] and a['plan']==plan and not a['memo_retained'] and a['new_archive_calculations']==0
            assert c['evaluations']==a['signed_value_calls']==s['counts']['signed_value_calls']
            assert c['requests']==c['calls']+c['hits'] and c['hits']>0
            assert c['states']==s['counts']['coefficient_states']
            row['returned_counts']=c
        else:
            assert not (RUN/'exp_runtime'/f'{cell}.json').exists();row['after_stop_counts']='UNKNOWN'
        rows.append(row)
    assert complete=={v['cell'] for v in rows if v['completed']}
    return rows

"""
            assert at in t;t=t.replace(at,extra+at)
            at="    print(dict(guard_review_passed=True"
            extra="""    erows=exp_review(end);verify(e['bindings'],e['external']);deadline(end)
    write_at(RUN,'exp_review.json',dict(passed=True,cells=erows,new_solver_calls=0,
        no_additional_policy_J_or_parameter_points=True,ephemeral_only=True,
        all_original_scalar_risk_review_retained=True,stable_speedup_not_established=True))
"""
            assert at in t;t=t.replace(at,extra+at)
        elif name=='finalize.py':
            t=t.replace('MARSHAL_GUARD_RESULTS.md','EXP_REUSE_RESULTS.md').replace('完整marshal2容量修复：原18边界有限验证','同参指数复用：原18边界有限验证')
            t=t.replace('新增变化为已封存ABI保护容量writer的完整绑定及一次准备期builtin摘要对照；父受保护零尾部后端保持',
                        '新增变化为已封存同参指数复用；父ABI保护完整容量writer、一次准备期builtin摘要对照及受保护零尾部后端保持')
            t=t.replace('主接入250项、独立97项','主接入262项、独立109项')
            at='    seal(out,e)'
            extra="""    er=read(out/'exp_review.json');assert er['passed']
    note=['\\n## 同参指数复用实际接入\\n',
        '所有已启动边界完整指数计划与源码核对；memo只在当前状态当前评价局部存在。完成边界的评价数等于原signed_value_calls，状态数等于原coefficient_states，requests=calls+hits。停止后的计数未知。全状态前向、全部约束/梯度、80/160位端点、原工作计数和最终严格门槛不减少。\\n']
    for row in er['cells']:
        if row['returned_counts'] is not None:note.append(row['cell']+'：'+str(row['returned_counts'])+'\\n')
    note.append('父合成风险/系数中位数下降约21%，尚不代表真实总求解稳定提速；不同轨迹和工作量不可直接用总时长比估计因果收益。整体可靠纠错仅在本登记18/18 SAFE_CORRECTION成立。')
    with (out/'EXP_REUSE_RESULTS.md').open('a',encoding='utf-8') as f:f.write('\\n'.join(note))
"""
            assert at in t;t=t.replace(at,extra+at)
        emit(name,t)
    c=json.loads((BASE/'configs/mainline_marshal_guard_trial_v1.json').read_text(encoding='utf-8'))
    c.update(id='MAINLINE-EXP-REUSE-FINITE-TRIAL-v1',parent='r20_6g_tsn/artifacts/mainline_exp_reuse_adapter_v1/delivery_manifest.json',
        authorization='2026-10-11 用户：继续推进打通整体可靠纠错的工作',
        scope='one original-scope current-evaluation exponential reuse finite verification; no training or closed loop',
        exp_memo_scope='private same state current evaluation; never retained',original_operations_and_gates_retained=True)
    with (BASE/'configs/mainline_exp_reuse_trial_v1_1.json').open('x',encoding='utf-8') as f:json.dump(c,f,ensure_ascii=False,indent=2)

if __name__=='__main__':main()
