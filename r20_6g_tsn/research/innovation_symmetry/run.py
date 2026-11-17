"""Three teacher replays, all 74 feature-symmetric states, no policy updates."""
from collections import Counter,defaultdict
from hashlib import sha256
import gc
from .common import *
from ..innovation_readiness.run import row_bytes


def peers_of(row):
    b=row_bytes(row['features'][row['target']])
    return [j for j,ok in enumerate(row['mask']) if ok and row_bytes(row['features'][j])==b]


def main():
    freeze()
    import unittest
    from .test_design import StructuralTests
    suite=unittest.defaultTestLoader.loadTestsFromTestCase(StructuralTests)
    result=unittest.TextTestRunner(verbosity=1).run(suite)
    write('design_tests.json',dict(passed=result.wasSuccessful(),tests=result.testsRun,
          errors=len(result.errors),failures=len(result.failures)))
    assert result.wasSuccessful()
    from rl_training.stage8c4n_learning import torch,Learner,pack,phash
    from ..stage8c4n.runtime import run
    from ..stage8c4j.runtime import metrics
    from ..stage8c4h.runtime import guidance
    from ...structured_rl.optimized_opportunity import OptimizedJointOpportunity
    torch.set_num_threads(1)
    c=read(CONFIG);data=torch.load(REPO/c['dataset'],map_location='cpu',weights_only=False)
    scenarios={s['id']:s for s in read(REPO/c['development_traces'])}
    learners={(v,s,k):Learner.load(ROOT/f'artifacts/stage8c4n/{v}/seed{s}/checkpoint{k}.pt')
              for v in c['variants'] for s in c['seeds'] for k in c['checkpoints']}
    hashes={key:phash(l.policy) for key,l in learners.items()}
    old_steps={key:l.optimizer_steps for key,l in learners.items()}
    wanted={sid:[j for j,row in enumerate(data['perconfig'][sid]) if len(peers_of(row))>1]
            for sid in c['train_configs']}
    assert sum(map(len,wanted.values()))==c['expected_rows']==74
    write('selection.json',dict(by_config=wanted,root_count=74,all_E1_symmetric_records=True,
          structural_scores_used_for_selection=False))
    allroots=[];allpol=[];restores=[]
    for sid in c['train_configs']:
        name=sid.split('/')[-1]
        sim,records,elapsed=run(scenarios[sid],'B0')
        assert len(records)==len(data['perconfig'][sid])==2560
        for old,row in zip(data['perconfig'][sid],records):
            compact={k:row[k] for k in ('features','mask','target','weight')}
            assert canonical(old)==canonical(compact),'original teacher input/target did not restore'
        actions=[(r['ctx'].tick,r['action']) for r in records]
        action_pyhash=sha256(str(actions).encode()).hexdigest()
        old4n=read(ROOT/f'artifacts/stage8c4n/teacher/{name}.json')
        old4h=read(ROOT/f'artifacts/stage8c4h/rules/{name}_B4.json')
        assert action_pyhash==old4n['action_hash']
        eventhash=sha256(canonical(sim.log)).hexdigest()
        assert eventhash==old4h['event_hash'] and sha256(canonical(actions)).hexdigest()==old4h['action_hash']
        assert canonical(metrics(sim))==canonical(old4n['metrics'])
        restore=dict(config=sid,decisions=len(records),features_masks_targets_weights_restored=True,
             original_action_hash_restored=True,original_event_hash_restored=True,
             endpoint_restored=True,event_hash=eventhash,full_FLUSH=sim.tail_accounting_tick>=scenarios[sid]['horizon_ticks'])
        assert restore['full_FLUSH'];restores.append(restore)
        calc=OptimizedJointOpportunity(sim.config);roots=[];pols=[]
        for idx in wanted[sid]:
            row=records[idx];view=row['view'];ob=row['obs'];ctx=row['ctx']
            t=row['target'];peers=peers_of(row)
            O=calc.calculate(ob,ctx)
            assert O.action_ids==view.actions and O.H==view.H and O.legal_mask==view.h_mask
            g=guidance(ob,O);cls=classify(t,peers,g,O.X,O.U)
            deadlines={p.packet_id:p.deadline_tick for p in ctx.candidates}
            inside=greedy(peers,view.actions,deadlines)
            key=f'{sid}:{idx}'
            r=dict(root=key,config=sid,record_index=idx,tick=ctx.tick,target=t,teacher_action=view.actions[t],
                   peers=peers,actions=view.actions,mask=view.mask,H=view.H,flow_ids=O.flow_ids,candidate_deadlines=deadlines,
                   X=O.X,U=O.U,delta_X=O.delta_X,delta_U=O.delta_U,time_masks=O.time_masks,
                   guidance=g,region=row['region'],teacher_top_gap=row['gap'],
                   class_EDF_ID_index=inside,class_EDF_ID_matches_teacher=inside==t,
                   feature_rows=row['features'],
                   public_flows=[dict(flow=v.contract.flow_id,Z=v.Z,Y=v.Y,N=v.N,M=v.M,U=v.U,
                          watermark=v.watermark,period=v.contract.period,epsilon=v.contract.epsilon) for v in ob.flows],
                   **cls)
            roots.append(r)
            x,p,m=pack([row])
            for keymodel,l in learners.items():
                with torch.no_grad():
                    logits=l.policy(x,p,m)[0,:len(view.actions)]
                    winners=[j for j,v in enumerate(logits) if v==logits.max()]
                    selected=greedy(winners,view.actions,deadlines)
                    for j in peers:assert float(logits[j])==float(logits[t])
                    prob=float(logits.softmax(-1)[t])
                regret=g[t]-g[selected];assert regret>=0 and view.mask[selected]
                pols.append(dict(root=r['root'],variant=keymodel[0],seed=keymodel[1],checkpoint=keymodel[2],
                     selected=selected,action=view.actions[selected],winner_indices=winners,
                     teacher_probability=prob,teacher_agreement=selected==t,inside_symmetry_class=selected in peers,
                     regret=regret,positive_regret=regret>0,high_regret=regret>F(c['high_regret_threshold']),
                     tie_class_selected=any(j in peers for j in winners)))
        write('configs/'+name+'.json',dict(restoration=restore,roots=roots,policy_choices=pols))
        allroots.extend(roots);allpol.extend(pols)
        print(sid,'restored',len(records),'symmetric',len(roots),'categories',dict(Counter(r['category'] for r in roots)),flush=True)
        del sim,records,calc;gc.collect()
    assert len(allroots)==74 and len(allpol)==74*45
    assert all(phash(l.policy)==hashes[k] and l.optimizer_steps==old_steps[k] for k,l in learners.items())
    grouped=[]
    for keymodel in learners:
        qq=[q for q in allpol if (q['variant'],q['seed'],q['checkpoint'])==keymodel]
        grouped.append(dict(variant=keymodel[0],seed=keymodel[1],checkpoint=keymodel[2],states=len(qq),
             teacher_agreement=sum(q['teacher_agreement'] for q in qq),
             inside_class=sum(q['inside_symmetry_class'] for q in qq),
             positive_regret=sum(q['positive_regret'] for q in qq),high_regret=sum(q['high_regret'] for q in qq),
             inside_class_positive_regret=sum(q['positive_regret'] and q['inside_symmetry_class'] for q in qq),
             outside_class_positive_regret=sum(q['positive_regret'] and not q['inside_symmetry_class'] for q in qq),
             max_regret=max(q['regret'] for q in qq),mean_regret=sum((q['regret'] for q in qq),F(0))/len(qq)))
    analysis=dict(states=74,configs=len(restores),categories=dict(Counter(r['category'] for r in allroots)),
           positive_regret_symmetry_states=sum(r['positive_regret'] for r in allroots),
           high_regret_symmetry_states=sum(r['high_regret'] for r in allroots),
           max_within_class_regret=max(r['max_regret'] for r in allroots),
           class_EDF_ID_matches_teacher=sum(r['class_EDF_ID_matches_teacher'] for r in allroots),
           all_zero_pressure_states=sum(all(v['Z']==0 and (v['Y'] is None or v['Y']==0) for v in r['public_flows']) for r in allroots),
           restorations=restores,policy_summary=grouped)
    write('analysis.json',analysis)
    assert not integrity()
    write('completion.json',dict(complete=True,full_replays=3,environment_steps=sum(r['decisions'] for r in restores),
          roots=74,policy_cells=len(allpol),policy_updates=0,counterfactual_suffixes=0,held_out_reads=0,
          policy_memory_hashes_unchanged=True,input_binding_mismatches=[],G8=False,
          original_No_Go_unchanged=True,diagnostic_not_innovation_certification=True))
    report(analysis)


def report(a):
    lines=['# E2对称候选结构价值审查结果','',
      '全部原teacher数据、动作、物理事件hash与终点恢复；仅三次原development完整回放，零训练。', '',
      f"状态数={a['states']}；分类={a['categories']}；正G regret状态={a['positive_regret_symmetry_states']}；高regret状态={a['high_regret_symmetry_states']}；最大类内regret={a['max_within_class_regret']}。", '',
      f"类内EDF/ID恢复teacher={a['class_EDF_ID_matches_teacher']}/74；全flow Z/Y压力均零的状态={a['all_zero_pressure_states']}/74。", '',
      '## 冻结policy在原teacher状态上的选择','',
      '|方法|seed|checkpoint|teacher一致/74|选择类内/74|正regret|类内正regret|类外正regret|高regret|最大regret|',
      '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for q in a['policy_summary']:
        lines.append('|'+ '|'.join(str(q[k]) for k in ['variant','seed','checkpoint','teacher_agreement','inside_class',
                      'positive_regret','inside_class_positive_regret','outside_class_positive_regret','high_regret','max_regret'])+'|')
    lines+=['','## 解释范围','',
      '向量不同且G相同的候选不是完整系统/长期等价；它们只是在当前冻结teacher标量目标上平局。必须保存完整X/U和债务权重，不凭teacher单标签判其余动作错误。', '',
      '若类内无G差且EDF/ID恢复teacher，则本次74条记录不能支持有害表示缺口；单标签CE仍可能有对称概率下界，该监督现象不等于部署行为损失。', '',
      'policy选择类外并产生regret，不能归因于类内特征相同。这里是原teacher分布上的开放环诊断，没有备选动作的完整终点，不认证SLA收益、student闭环收益或RL必要性。', '',
      'G8=false；旧No-Go保留；不创建V3、不进入8C-5。本结果只用于明确后续创新点实验问题，不能自动开放新架构/训练。', '',
      '复核入口：python -m r20_6g_tsn.research.innovation_symmetry.review；首次核查可封存新证据，封存后使用--verify只读。']
    p=OUT/'RESULTS.md'
    if p.exists():raise FileExistsError(p)
    p.write_text('\n'.join(lines)+'\n',encoding='utf-8')


if __name__=='__main__':main()
