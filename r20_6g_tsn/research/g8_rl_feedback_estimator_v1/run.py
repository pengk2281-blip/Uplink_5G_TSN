from time import monotonic
ENTRY_STARTED=monotonic()
import os
import threading
import traceback
from .core import *
from .estimators import batch,online_model,sides,residuals,full_check
from .audit import audit_estimator,audit_sides,audit_residuals,audit_full
from .report import output,fmt


def seal(cases,label):
    result=[]
    for s,table,trace in cases:
        p=OUT/'tables'/f'{table["label"]}.json'
        target=OUT/'targets'/f'{table["label"]}.json'
        result.append(dict(label=table['label'],table=p.relative_to(ROOT).as_posix(),table_sha256=sha(p),
            target=target.relative_to(ROOT).as_posix() if target.exists() else None,
            target_sha256=sha(target) if target.exists() else None))
    save(OUT/f'{label}_sealed_before_evaluation.json',dict(tables=result))
    return result


def verify_seals(seals):
    for item in seals:
        assert sha(ROOT/item['table'])==item['table_sha256']
        if item['target']:assert sha(ROOT/item['target'])==item['target_sha256']


def audit_cases(cases,budget):
    for s,table,trace in cases:
        result=audit_estimator(s,table,trace,budget)
        save(OUT/'audits'/f'{table["label"]}.json',result)


def evaluate_cases(cases,bounds,budget,records):
    for s,table,trace in cases:
        record=assess(s,table,bounds[s.k],budget);records.append(record)
        e=record['evaluation']
        print(dict(stage='evaluated',label=table['label'],feasible=e['strictly_feasible'],success=e['success'],
                   gain_pp=float(e['time_gain_pp']),seconds=budget.elapsed()),flush=True)


def deliver(bindings,records,all_residuals,budget,gate,model_stage,failure,stage,seals):
    decision=output(records,all_residuals,budget,gate,model_stage,failure,stage)
    verify_seals(seals)
    for name,h in bindings.items():budget.check();assert sha(ROOT/name)==h,name
    save(OUT/'inputs_unchanged_before_navigation.json',dict(passed=True,binding_count=len(bindings),seconds=budget.elapsed()))
    current=ROOT/'CURRENT_DELIVERY.md';snapshot=OUT/'prior_CURRENT_DELIVERY.md'
    snapshot.write_bytes(current.read_bytes());assert sha(snapshot)==bindings['CURRENT_DELIVERY.md']
    save(OUT/'navigation_snapshot.json',dict(original='CURRENT_DELIVERY.md',sha256=sha(snapshot),snapshot=snapshot.relative_to(ROOT).as_posix()))
    text=current.read_text(encoding='utf-8')
    main=[r for r in records if r['kind']=='B_D' and not r['label'].endswith('C97T0')]
    lead=('\n- **固定日志反馈/估计分离验证：** '
          f'完成={decision["completed"]}，预定经验反向重算B_D达标{sum(r["evaluation"]["success"] for r in main)}/{len(main)}，'
          f'第97标签稳健门={gate.get("label_success")}，模型期望控制执行={model_stage}。'
          '所有诊断逐种子报告，模型信息或旁排序控制不替代主候选结论。'
          f'本轮估计备份{budget.backups}/11830、独立重建{budget.audit_backups}/11830、传播/扫描{budget.passes}/96；'
          '无新增路径或真实训练，旧累计578。题目、场景、H、旧分支/v2停止及G8未通过保持，真实训练不准入。'
          '[完整执行与研究判断](C:/Users/KPP/Desktop/复现/Uplink_5G_TSN/r20_6g_tsn/docs/G8_RL_FEEDBACK_ESTIMATOR_FINDINGS_20261016.md)、'
          '[冻结协议](C:/Users/KPP/Desktop/复现/Uplink_5G_TSN/r20_6g_tsn/docs/G8_RL_FEEDBACK_ESTIMATOR_V1_PROTOCOL.md)。\n')
    assert '## 当前状态\n' in text
    current.write_text(text.replace('## 当前状态\n','## 当前状态\n'+lead,1),encoding='utf-8')
    for name,h in bindings.items():
        budget.check();p=snapshot if name=='CURRENT_DELIVERY.md' else ROOT/name
        assert sha(p)==h,name
    save(OUT/'historical_bindings_verified.json',dict(passed=True,count=len(bindings),navigation_checked_through_snapshot=True))
    final=dict(bindings);final['CURRENT_DELIVERY.md']=sha(current)
    for p in (*OUT.rglob('*'),REPORT):
        if p.is_file():final[p.relative_to(ROOT).as_posix()]=sha(p)
    save(OUT/'delivery_manifest.json',dict(bindings=final,old_scientific_inputs_unchanged=True,
        parent=PLAN.relative_to(ROOT).as_posix(),main_candidate='B_D',no_best_variant_selection=True))
    for name,h in final.items():budget.check();assert sha(ROOT/name)==h,name
    save(OUT/'final_receipt.json',dict(passed=failure is None,completed=decision['completed'],
        manifest_sha256=sha(OUT/'delivery_manifest.json'),verified_binding_count=len(final),**budget.receipt()))


def main():
    assert not OUT.exists() and not REPORT.exists()
    budget=Budget(ENTRY_STARTED);records=[];all_residuals={};gate={};model_stage=False;failure=None;stage='entry'
    bindings={};seals=[]
    def hard_stop():
        save(OUT/'watchdog_stop.json',dict(hard_stop=True,**budget.receipt()));os._exit(124)
    timer=threading.Timer(max(.001,600-budget.elapsed()),hard_stop);timer.daemon=True;timer.start()
    try:
        parent=PLAN/'delivery_manifest.json';receipt=read(PLAN/'receipt.json')
        assert receipt['passed'] and receipt['registered_not_executed'] and receipt['manifest_sha256']==sha(parent)
        registration=read(PLAN/'protocol_registration.json')
        assert registration['protocol_sha256']==sha(PROTO)
        assert (registration['estimator_backups_max'],registration['independent_audit_backups_max'],
                registration['graph_scans_max'],registration['wall_seconds_max'])==(11830,11830,96,600)
        bindings=dict(read(parent)['bindings'])
        assert len(bindings)==7245
        for name,h in bindings.items():budget.check();assert sha(ROOT/name)==h,name
        for p in (parent,PLAN/'receipt.json',*Path(__file__).parent.glob('*.py')):
            bindings[p.relative_to(ROOT).as_posix()]=sha(p)
        save(OUT/'entry.json',dict(bindings=bindings,registration=registration,protocol_sha256=sha(PROTO),
            started_monotonic=budget.started,execution_date='2026-10-16',main_candidate='B_D',
            no_new_paths=True,no_real_training=True,old_stops_preserved=True,
            integrity_scan_reserve='two graph layout checks consume the two reserved passes'))
        stage='preflight';graphs={};bounds={};full={};full_rows={};samples={}
        for k in (1,2):
            scope=read(SOURCE/f'graph{k}_scope.json');cert=read(BASE/'artifacts/g8_rl_certified_diagnostic_v1'/f'graph{k}_gate.json')
            assert sha(ROOT/scope['graph_path'])==scope['graph_sha256']==cert['graph_sha256']
            budget.graph(f'integrity/layout_graph{k}')
            g=Graph(k,ROOT/scope['graph_path'],cert['reference'],cert['reference_policy'],scope['settled'])
            graphs[k]=g;bounds[k]=cert['certified_lower_time']
            ref,_,_=evaluate(g,g.reference,bounds[k],budget,f'preflight/reference{k}')
            assert ref['success'] if k==1 else ref['strictly_feasible']
            assert ref['delta_pp']==ZERO
            full[k]=read(SOURCE/'full'/f'graph{k}_lexicographic.json')
            policy={int(n):a for n,a in full[k]['policy'].items()}
            correct,_,_=evaluate(g,policy,bounds[k],budget,f'preflight/full{k}');assert correct['success']
            full_rows[k]=full_check(g,full[k],budget);save(OUT/f'full_audit{k}.json',audit_full(g,full[k],budget))
            for seed in SEEDS:
                s=Sample(k,seed,g);samples[k,seed]=s;records.append(baseline(s))
        expected_counts=read(PLAN/'evidence_audit.json')['visited_state_action_counts']
        assert {f'{k}_{seed}':len(s.seen) for (k,seed),s in samples.items()}==expected_counts
        assert sum(len(s.seen) for s in samples.values())==1174
        for key,s in samples.items():
            rs=residuals(s,budget);all_residuals[key]=rs
            save(OUT/'audits'/f'residual_g{s.k}_s{s.seed}.json',audit_residuals(s,rs,budget))
        assert budget.passes==26 and budget.backups==budget.audit_backups==0
        save(OUT/'preflight.json',dict(passed=True,existing_paths_reused=768,existing_state_actions=1174,
            reference_full_and_residual_controls_exact=True,graph_passes=budget.passes,seconds=budget.elapsed()))
        print(dict(stage='preflight_passed',**budget.receipt()),flush=True)
        stage='phase1_empirical';empirical=[]
        for s in samples.values():
            table,trace=batch(s,'D',budget);empirical.append((s,table,trace))
        s=samples[2,43];table,trace=batch(s,'D',budget,True);empirical.append((s,table,trace))
        seals.extend(seal(empirical,'phase1_empirical'));audit_cases(empirical,budget)
        evaluate_cases(empirical,bounds,budget,records)
        stage='phase1_side_controls';side_cases=[]
        for seed in SEEDS:
            s=samples[1,seed];table,changes=sides(s,full_rows[1],budget)
            save(OUT/'side_changes'/f'{table["label"]}.json',changes)
            side_cases.append((s,table,changes))
        seals.extend(seal(side_cases,'phase1_side_controls'))
        for s,table,changes in side_cases:save(OUT/'audits'/f'{table["label"]}.json',audit_sides(s,table,full_rows[1],budget))
        evaluate_cases(side_cases,bounds,budget,records)
        main_records=[r for r in records if r['kind']=='B_D' and not r['label'].endswith('C97T0')]
        censored=next(r for r in records if r['label']=='g2_s43_B_D_C97T0')
        original=next(r for r in main_records if (r['plan'],r['seed'])==(2,43))
        joint=len(main_records)==6 and all(r['evaluation']['success'] for r in main_records)
        label=original['evaluation']['success'] and censored['evaluation']['success']
        gate=dict(correctness_passed=True,main_joint_success=joint,label_success=label,
            joint_and_label_success=joint and label,main_success_count=sum(r['evaluation']['success'] for r in main_records),
            side_controls_success=all(r['evaluation']['success'] for r in records if r['kind']=='exact_sides'))
        assert (budget.backups,budget.audit_backups,budget.passes,budget.side_rows,budget.audit_side_rows)==(1440,1440,60,18,18)
        save(OUT/'phase1_gate.json',dict(**gate,**budget.receipt()))
        print(dict(stage='phase1_gate',**gate,**budget.receipt()),flush=True)
        if not gate['joint_and_label_success']:
            stage='phase2_model_feedback';model_stage=True;models=[]
            save(OUT/'phase2_admission.json',dict(admitted=True,reason='phase1_correct_but_joint_or_label_failed',
                gate=gate,not_real_training_admission=True,seconds=budget.elapsed()))
            for s in samples.values():
                table,trace=online_model(s,budget);models.append((s,table,trace))
            for s in samples.values():
                table,trace=batch(s,'M',budget);models.append((s,table,trace))
            seals.extend(seal(models,'phase2_model'));audit_cases(models,budget)
            evaluate_cases(models,bounds,budget,records)
            assert (budget.backups,budget.audit_backups,budget.passes,budget.replays,budget.batch_tables)==(11830,11830,96,6,13)
            assert len(records)==28
        else:
            save(OUT/'phase2_skipped.json',dict(reason='main_joint_and_label_success',unused_budget_void=True))
            assert len(records)==16
        verify_seals(seals)
        stage='completed'
    except BaseException as exc:
        failure=dict(stage=stage,error=repr(exc),traceback=traceback.format_exc(),automatic_retry=False,**budget.receipt())
        save(OUT/'failure.json',failure);print(failure,flush=True)
    try:
        deliver(bindings,records,all_residuals,budget,gate,model_stage,failure,stage,seals)
        print(dict(stage=stage,main_gate=gate,**budget.receipt()),flush=True)
    except BaseException as exc:
        save(OUT/'delivery_failure.json',dict(stage=stage,error=repr(exc),traceback=traceback.format_exc(),automatic_retry=False,**budget.receipt()))
        print(dict(delivery_failure=repr(exc),**budget.receipt()),flush=True)
    finally:timer.cancel()


if __name__=='__main__':main()
