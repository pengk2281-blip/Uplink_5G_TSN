"""Before registration only: preserve frozen supervision/audit code in new scope."""
from pathlib import Path
import json

HERE=Path(__file__).resolve().parent
BASE=HERE.parents[1]
OLD=BASE/'research/mainline_zero_guard_trial_v1'


def emit(name,content):
    with (HERE/name).open('x',encoding='utf-8') as f:f.write(content)


def source(name):return (OLD/name).read_text(encoding='utf-8')


def main():
    text=source('common.py').replace("ADAPTER=BASE/'artifacts/mainline_zero_guard_adapter_v1'","ADAPTER=BASE/'artifacts/mainline_marshal_guard_adapter_v1'")
    text=text.replace('mainline_zero_guard_trial_entrance_v1','mainline_marshal_guard_trial_entrance_v1')
    text=text.replace('mainline_zero_guard_trial_v1','mainline_marshal_guard_trial_v1')
    text=text.replace('MAINLINE_ZERO_GUARD_TRIAL_V1_PROTOCOL','MAINLINE_MARSHAL_GUARD_TRIAL_V1_PROTOCOL')
    text=text.replace('ZERO_GUARD_FINITE_ENTRANCE_PASSED','MARSHAL_GUARD_FINITE_ENTRANCE_PASSED')
    text=text.replace('ZERO_GUARD_ADAPTER_PREFLIGHT_PASSED_RESEARCH_NOT_REGISTERED','MARSHAL_GUARD_ADAPTER_PREFLIGHT_PASSED_RESEARCH_NOT_REGISTERED')
    text=text.replace("    files=[PLAN,PROTO,p,*sorted(Path(__file__).parent.glob('*.py'))]", "    files=[PLAN,PROTO,p,*sorted(Path(__file__).parent.glob('*.py')),\n        BASE/'research/mainline_zero_guard_trial_v1/telemetry.py']")
    emit('common.py',text)
    text=source('run.py').replace('mainline_zero_guard_trial_v1.runtime','mainline_marshal_guard_trial_v1.runtime')
    text=text.replace('guarded_preflight_hash','marshal_preflight_hash')
    emit('run.py',text)
    text=source('bridge.py').replace('from .telemetry import GuardRecorder','from ..mainline_zero_guard_trial_v1.telemetry import GuardRecorder')
    text=text.replace('from ..mainline_zero_guard_adapter_v1.constructor import GuardedConstructor','from .constructor import TrialConstructor as GuardedConstructor')
    text=text.replace('guarded_preflight_hash','marshal_preflight_hash')
    emit('bridge.py',text)
    text=source('runtime.py')
    at="def cell_main(cell):"
    addition="""def archive_marshal(out,cell,obj):
    write_at(out,'marshal_runtime/'+cell+'.json',dict(plan=obj.plan['marshal_binding'],normal_return=True,
        initial_builtin_control=obj.initial_builtin_control,serializations=obj.marshal_serializations,
        binary_binding_checks=obj.binding_checks['binary'],complete_root_each_call=True,
        no_fingerprint_result_cache=True,new_archive_calculations=0,global_marshal_changed=False))

"""
    text=text.replace(at,addition+at)
    text=text.replace("    archive_guard(RUN,cell,obj);verify", "    archive_guard(RUN,cell,obj);archive_marshal(RUN,cell,obj);verify")
    emit('runtime.py',text)
    text=source('checks.py').replace('from . import bridge,runtime,telemetry','from . import bridge,runtime\nfrom ..mainline_zero_guard_trial_v1 import telemetry')
    text=text.replace('from ..mainline_zero_guard_adapter_v1.constructor import GuardedConstructor','from .constructor import TrialConstructor as GuardedConstructor')
    text=text.replace('parent_adapter185_and_independent82_inherited=True','parent_adapter250_and_independent97_inherited=True')
    anchor="            names.extend(variant+'_'+k for k in ('baseline_table_archived'"
    extra="""            control=obj.initial_builtin_control
            assert control['passed'] and control['controls']==1 and control['complete_fields']==22
            assert control['candidate_digest']==control['builtin_digest']==obj.source_binding
            assert control['preparation_only'] and control['new_forward_or_J_or_parameter_points']==0
            runtime.archive_marshal(PREP,obj.cell,obj)
            mr=read(PREP/'marshal_runtime'/f'{obj.cell}.json')
            assert mr['plan']==obj.marshal_record and mr['serializations']==mr['binary_binding_checks']>0
            assert mr['new_archive_calculations']==0 and mr['complete_root_each_call'] and not mr['global_marshal_changed']
            names.extend(variant+'_'+s for s in ('initial_full_builtin_digest_equal','control_only_once_before_solver',
                'zero_extra_policy_J_or_parameter_points','serialization_count_equals_full_binary_checks','marshal_archive_no_calculation'))
"""
    assert anchor in text;text=text.replace(anchor,extra+anchor)
    emit('checks.py',text)
    text=source('review.py')
    anchor='def main():'
    extra="""def marshal_review(end):
    from ..mainline_marshal_abi_guard_preflight_v1_1.abi import KEYS,expected
    from ..mainline_binding_guard_repair_v1_1.constructor import ALGORITHM
    expected_ABI=dict(zip(KEYS,expected()));ex=read(RUN/'execution.json');complete=set(ex['completed']);rows=[]
    adapter=read(ADAPTER/'implementation_checks.json')['cases'][0]['marshal_binding']
    for file in sorted((RUN/'representation').glob('*.json')):
        deadline(end);cell=file.stem;plan=read(file);r=plan['marshal_binding']
        assert r==adapter and r['ABI']==expected_ABI and r['capacity_bytes']==134217728
        assert r['binding_algorithm']==ALGORITHM and r['complete_root'] and r['version']==2
        assert sha(Path(r['library_path']))==r['library_sha256'] and sha(Path(r['source_path']))==r['source_sha256']
        events=[json.loads(v) for v in (RUN/'telemetry'/f'{cell}.jsonl').read_bytes().split(b'\\n')[:-1]]
        exits=[v for v in events if v['kind']=='exit' and v['stage']=='marshal_initial_builtin_control']
        assert len(exits)==1 and exits[0]['error'] is None
        solver=[v for v in events if v['kind']=='enter' and v['stage']=='solver']
        assert solver and exits[0]['sequence']<solver[0]['sequence']
        row=dict(cell=cell,completed=cell in complete,actual_marshal_plan_verified=True,
            actual_initial_builtin_control_event=True,control_before_solver=True,returned_serializations=None)
        if cell in complete:
            archive=read(RUN/'marshal_runtime'/f'{cell}.json');binding=read(RUN/'binding'/f'{cell}.json');control=archive['initial_builtin_control']
            assert archive['normal_return'] and archive['plan']==r and archive['new_archive_calculations']==0
            assert archive['complete_root_each_call'] and archive['no_fingerprint_result_cache'] and not archive['global_marshal_changed']
            assert archive['serializations']==archive['binary_binding_checks']==binding['checks']['binary']>0
            assert control['passed'] and control['controls']==1 and control['complete_fields']==22 and control['states']==7680
            assert control['candidate_digest']==control['builtin_digest']==binding['source_basis']==plan['binding']['source_basis']
            assert control['preparation_only'] and control['new_forward_or_J_or_parameter_points']==0
            row.update(returned_serializations=archive['serializations'],actual_initial_original_digest_verified=True)
        else:
            assert not (RUN/'marshal_runtime'/f'{cell}.json').exists()
            row['initial_digest_record_after_stop']='UNKNOWN; successful initial event only'
        rows.append(row)
    assert complete=={r['cell'] for r in rows if r['completed']}
    return rows

"""
    assert anchor in text;text=text.replace(anchor,extra+anchor)
    text=text.replace("    print(dict(guard_review_passed=True", "    mrows=marshal_review(end);verify(e['bindings'],e['external']);deadline(end)\n    write_at(RUN,'marshal_review.json',dict(passed=True,cells=mrows,new_solver_calls=0,\n        no_additional_policy_J_or_parameter_points=True,initial_builtin_control_before_solver=True,\n        source_and_17_ABI_reviewed=True,stable_speedup_not_established=True))\n    print(dict(guard_review_passed=True")
    emit('review.py',text)
    text=(BASE/'research/mainline_constraint_representation_trial_v1/finalize.py').read_text(encoding='utf-8')
    text=text.replace('原VQ引导RL更新：约束表示有限验证结果','原VQ引导RL更新：完整绑定修复有限验证结果')
    text=text.replace('数值表示改变已预注册','完整绑定序列化修复及一次准备期builtin摘要对照已预注册')
    text=text.replace('结构减行不自动证明提速','父合成降耗不自动证明真实提速')
    emit('finalize_base.py',text)
    text=source('finalize.py').replace('from ..mainline_constraint_representation_trial_v1 import finalize as inherited','from . import finalize_base as inherited')
    text=text.replace('受保护零尾部后端：原18边界有限验证','完整marshal2容量修复：原18边界有限验证')
    text=text.replace('唯一求解变化为已封存Householder受保护零项消除','新增变化为已封存ABI保护容量writer的完整绑定及一次准备期builtin摘要对照；父受保护零尾部后端保持')
    text=text.replace('ZERO_GUARD_RESULTS.md','MARSHAL_GUARD_RESULTS.md')
    text=text.replace("    seal(out,e)","""    mr=read(out/'marshal_review.json');assert mr['passed']
    note=['\\n## 完整绑定实际接入复核\\n',
        '各已启动边界的17项ABI、原生方法来源、固定128MiB容量及原完整SHA摘要合同均核对。每个准备阶段只有一次独立builtin完整摘要对照，并在solver开始前成功返回；无额外前向/J或新参数点。完成边界的控制摘要与source_basis相同，完整序列化次数等于二进制检查次数，不复用旧摘要。停止边界只有成功事件证据，关闭后的控制记录未知。\\n',
        '主接入250项、独立97项与入口检查继承/执行边界明确披露。父固定合成降幅32.01%/41.77%不代表真实总求解比例。预分配临时峰值128MiB、可能提前OOM的限制保持；原2GiB预算不增加。真实研究J未另做全列独立微分，实际证书与原完整风险审查保持。\\n',
        '本次新登记关闭；学习、摊销、闭环收益与RL独立必要性未由此建立。']
    with (out/'MARSHAL_GUARD_RESULTS.md').open('a',encoding='utf-8') as f:f.write('\\n'.join(note))
    seal(out,e)""")
    emit('finalize.py',text)
    cfg=json.loads((BASE/'configs/mainline_zero_guard_trial_v1.json').read_text(encoding='utf-8'))
    cfg.update(id='MAINLINE-MARSHAL-GUARD-FINITE-TRIAL-v1',
        parent='r20_6g_tsn/artifacts/mainline_marshal_guard_adapter_v1/delivery_manifest.json',
        scope='one original-scope full binding capacity finite verification; no training or closed loop',
        authorization='2026-10-11 用户：继续修复传递链',capacity_bytes=134217728,
        initial_builtin_digest_controls_per_cell=1,initial_control_preparation_only=True,new_compiler_attempts=0)
    with (BASE/'configs/mainline_marshal_guard_trial_v1.json').open('x',encoding='utf-8') as f:json.dump(cfg,f,ensure_ascii=False,indent=2)


if __name__=='__main__':main()
