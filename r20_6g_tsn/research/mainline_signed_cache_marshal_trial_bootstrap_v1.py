"""Prospective full-cache candidate trial; no stopped registration is resumed."""
from pathlib import Path
import json
BASE=Path(__file__).resolve().parents[1]

def main():
    old=BASE/'research/mainline_exp_reuse_trial_v1_1'
    new=BASE/'research/mainline_signed_cache_marshal_trial_v1';new.mkdir(exist_ok=False)
    for p in sorted(old.glob('*.py')):
        if p.name=='bootstrap.py':continue
        t=p.read_text(encoding='utf-8').replace('mainline_exp_reuse_trial_v1_1','mainline_signed_cache_marshal_trial_v1')
        t=t.replace('mainline_exp_reuse_trial_entrance_v1_1','mainline_signed_cache_marshal_trial_entrance_v1')
        t=t.replace('MAINLINE_EXP_REUSE_TRIAL_V1_1_PROTOCOL','MAINLINE_SIGNED_CACHE_MARSHAL_TRIAL_V1_PROTOCOL')
        t=t.replace('mainline_exp_reuse_adapter_v1','mainline_signed_cache_marshal_adapter_v1_1')
        t=t.replace('EXP_REUSE_FINITE_ENTRANCE_PASSED','SIGNED_CACHE_MARSHAL_FINITE_ENTRANCE_PASSED')
        t=t.replace('EXP_REUSE_ADAPTER_PREFLIGHT_PASSED_RESEARCH_NOT_REGISTERED','SIGNED_CACHE_MARSHAL_ADAPTER_PREFLIGHT_PASSED_RESEARCH_NOT_REGISTERED')
        if p.name=='constructor.py':
            t=t.replace('from ..mainline_signed_cache_marshal_adapter_v1_1.constructor import ExpReuseConstructor',
                        'from ..mainline_signed_cache_marshal_adapter_v1_1.constructor import CacheMarshalConstructor as ExpReuseConstructor')
        elif p.name=='common.py':
            start=t.index("    closure=BASE/");finish=t.index("    if read(ADAPTER/",start)
            t=t[:start]+t[finish:]
            t=t.replace("files=[PLAN,PROTO,p,closure,BASE/'research/mainline_exp_reuse_trial_bootstrap_v1_1.py',",
                        "files=[PLAN,PROTO,p,BASE/'research/mainline_signed_cache_marshal_trial_bootstrap_v1.py',")
            at="    files=[PLAN,PROTO,p,"
            t=t.replace(at,"    if not read(ADAPTER/'decision.json')['finite_original18_trial_registration_allowed']:raise PermissionError('new compute preflight required')\n"+at)
        elif p.name=='runtime.py':
            at='def cell_main(cell):'
            extra='''def archive_cache(out,cell,obj):
    write_at(out,'cache_runtime/'+cell+'.json',dict(plan=obj.plan['cache_marshal'],normal_return=True,
        serializations=obj.cache_serializations,existing_counters_only=True,new_archive_calculations=0,
        full_cache_each_check=True,fingerprint_cached=False,global_marshal_changed=False))

'''
            t=t.replace(at,extra+at).replace('archive_exp(RUN,cell,obj);verify','archive_exp(RUN,cell,obj);archive_cache(RUN,cell,obj);verify')
        elif p.name=='checks.py':
            t=t.replace('parent_adapter262_and_independent109_inherited=True', 'parent_adapter_counts=parent_counts')
            t=t.replace('from ..mainline_behavior_repair_trial_v1.transaction import snapshot',
                        'from ..mainline_behavior_repair_trial_v1.transaction import snapshot,digest\nimport json\nfrom ..mainline_signed_cache_marshal_adapter_v1_1.controls import source_control')
            at='    torch.set_num_threads(1);'
            t=t.replace(at,"    parent_counts={k:read(ADAPTER/f)['checks'] for k,f in [('primary','implementation_checks.json'),('review','review.json')]}\n    source_control(names)\n"+at)
            at='            control=obj.initial_builtin_control'
            extra='''            decoded=json.loads(json.dumps(obj.plan,allow_nan=False))
            assert decoded==obj.plan and digest(decoded)==obj.plan_hash
            runtime.archive_cache(PREP,obj.cell,obj)
            cr=read(PREP/'cache_runtime'/f'{obj.cell}.json')
            assert cr['plan']==decoded['cache_marshal']==read(ADAPTER/'implementation_checks.json')['cases'][0]['cache_marshal']
            assert cr['serializations']==obj.observer.totals['signed_cache_binding']['calls']>0
            assert cr['new_archive_calculations']==0 and not cr['fingerprint_cached'] and not cr['global_marshal_changed']
            names.extend(variant+'_'+s for s in ('whole_JSON_plan_digest_roundtrip','actual_cache_constructor_reached',
                'full_cache_stage_accounting','cache_archive_existing_counts_only'))
'''
            t=t.replace(at,extra+at)
        elif p.name=='review.py':
            extra='''def cache_review(end):
    ex=read(RUN/'execution.json');complete=set(ex['completed']);rows=[]
    parent=read(ADAPTER/'implementation_checks.json')['cases'][0]['cache_marshal']
    from ..mainline_behavior_repair_trial_v1.transaction import digest
    for file in sorted((RUN/'representation').glob('*.json')):
        deadline(end);cell=file.stem;full=read(file);plan=full['cache_marshal'];assert plan==parent
        assert plan['complete_cache_each_check'] and not plan['fingerprint_cached'] and not plan['global_marshal_changed']
        for path,value in plan['sources'].items():assert sha(Path(path))==value
        events=[json.loads(v) for v in (RUN/'telemetry'/f'{cell}.jsonl').read_bytes().split(b'\\n')[:-1]]
        enters={v['id']:v for v in events if v['kind']=='enter' and v['stage']=='signed_cache_binding'}
        exits=[v for v in events if v['kind']=='exit' and v['stage']=='signed_cache_binding']
        assert all(v['id'] in enters and v['error'] is None for v in exits)
        returned={v['id'] for v in exits};pending=[v for k,v in enters.items() if k not in returned];assert len(pending)<=1
        solver=[v for v in events if v['kind']=='enter' and v['stage']=='solver'];assert len(solver)==1
        solver_exits=[v for v in events if v['kind']=='exit' and v['stage']=='solver']
        supervisor=read(RUN/'supervision'/f'{cell}.json')
        stop=solver[0]['since']+solver_exits[0]['seconds'] if solver_exits else supervisor['stop_observed_at']
        during=[v for v in exits if enters[v['id']]['sequence']>solver[0]['sequence']
            and enters[v['id']]['since']+v['seconds']<=stop]
        row=dict(cell=cell,completed=cell in complete,full_plan_digest=digest(full),returned_serializations=len(exits),
            pending_serializations=len(pending),solver_cache_returned_calls=len(during),
            solver_cache_returned_seconds=sum(v['seconds'] for v in during),
            pending_cache_observed_seconds=sum(max(0,stop-v['since']) for v in pending),
            all_cache_plan_and_source_verified=True)
        if cell in complete:
            a=read(RUN/'cache_runtime'/f'{cell}.json');screen=read(RUN/'screen'/f'{cell}.json')
            assert a['normal_return'] and a['plan']==plan and a['serializations']==len(exits) and not pending
            assert a['existing_counters_only'] and a['new_archive_calculations']==0 and a['full_cache_each_check']
            assert not a['fingerprint_cached'] and not a['global_marshal_changed']
            assert screen['row_map_hash']==digest(full)
        else:assert not (RUN/'cache_runtime'/f'{cell}.json').exists()
        rows.append(row)
    assert complete=={v['cell'] for v in rows if v['completed']}
    return rows

'''
            t=t.replace('def main():',extra+'def main():')
            at='    print(dict(guard_review_passed=True'
            t=t.replace(at,"    crows=cache_review(end);verify(e['bindings'],e['external']);deadline(end)\n    write_at(RUN,'cache_review.json',dict(passed=True,cells=crows,new_solver_calls=0,\n        new_parameter_points=0,independent_event_aggregation=True,full_JSON_plan_digest_verified=True))\n"+at)
        elif p.name=='finalize.py':
            t=t.replace('EXP_REUSE_RESULTS.md','CACHE_MARSHAL_RESULTS.md').replace('同参指数复用：原18边界有限验证','完整缓存原生序列化：原18边界有限验证')
            t=t.replace('新增变化为已封存同参指数复用；父ABI保护完整容量writer、一次准备期builtin摘要对照及受保护零尾部后端保持',
                        '新增变化为已封存完整有符号缓存的原生序列化；父JSON稳定指数复用、ABI保护完整容量writer、一次准备期builtin摘要对照及受保护零尾部后端保持')
            t=t.replace('主接入262项、独立109项与入口检查继承/执行边界明确披露','新完整缓存适配器及本次入口检查继承/执行边界明确披露')
            at='    seal(out,e)'
            extra='''    cr=read(out/'cache_review.json');assert cr['passed']
    note=['\\n## 完整缓存序列化实际接入\\n',
        '各边界完整JSON计划类型摘要和源码核对，原缓存创建摘要保持。新增计时观察每次完整缓存检查，不抽样、不复用指纹、不改变数值计算。完成边界全部计时事件数与已有构造器计数相同；停止后计数未知。\\n']
    for row in cr['cells']:
        note.append(f"{row['cell']}：solver窗口完整缓存已返回{row['solver_cache_returned_calls']}次，累计{row['solver_cache_returned_seconds']:.6f}秒；pending={row['pending_serializations']}。\\n")
    note.append('父两规模合成降耗13.34%/12.84%只支持该固定缓存工作量，不能直接推断真实总求解收益。真实J未新增独立全列微分，合成全2305列与原实际存储证书保留。')
    with (out/'CACHE_MARSHAL_RESULTS.md').open('a',encoding='utf-8') as f:f.write('\\n'.join(note))
'''
            t=t.replace(at,extra+at)
        with (new/p.name).open('x',encoding='utf-8') as f:f.write(t)
    c=json.loads((BASE/'configs/mainline_exp_reuse_trial_v1_1.json').read_text(encoding='utf-8'))
    c.pop('setup_fix',None)
    c.update(id='MAINLINE-SIGNED-CACHE-MARSHAL-FINITE-TRIAL-v1',
        parent='r20_6g_tsn/artifacts/mainline_signed_cache_marshal_adapter_v1_1/delivery_manifest.json',
        scope='one new complete signed cache marshal compute candidate, original18 and original budgets',
        complete_JSON_plan_digest_roundtrip_required=True,cache_creation_digest_unchanged=True,
        cache_fingerprint_cached=False,cache_observer_stage='signed_cache_binding')
    with (BASE/'configs/mainline_signed_cache_marshal_trial_v1.json').open('x',encoding='utf-8') as f:json.dump(c,f,ensure_ascii=False,indent=2)

if __name__=='__main__':main()
