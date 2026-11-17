"""No new parameter search: full finite risk checks for frozen diagnostic probes."""
import gzip
import json
import os
from pathlib import Path
from fractions import Fraction as F
from time import monotonic
import numpy as np
import torch
from .mainline_full_coverage_trial_v1.common import ROOT, BASE, read, sha, verify, write_at, save_at, seal, deadline
from .mainline_behavior_contract_review_20261008.common import load_metadata
from .mainline_behavior_repair_design_v1.numeric_spec import compare, binary_weight_risks
from .mainline_behavior_repair_trial_v1.review import directions, scalar
from .mainline_behavior_repair_trial_v1.resource_guard import working_set

OUT=BASE/'artifacts/mainline_explicit_correction_probe_risk_audit_v1'
CONFIG=BASE/'configs/mainline_explicit_correction_probe_risk_audit_v1.json'
PROTO=BASE/'docs/MAINLINE_EXPLICIT_CORRECTION_PROBE_RISK_AUDIT_V1_PROTOCOL.md'


def controls():
    m=dict(mask=[True,True],guidance=['1','0'],actions=[0,1],deadlines={})
    checks=[]
    for name,a,b,status in [('increase',[1.,0.],[0.,1.],'CERTIFIED_INCREASE'),
                            ('decrease',[0.,1.],[1.,0.],'CERTIFIED_NONINCREASE'),
                            ('constant shift',[1.,0.],[2.,1.],'IDENTITY')]:
        primary=compare(a,b,m['guidance'],m['mask']);independent=directions(a,b,m)
        assert all(p['status']==status for p in primary.values()) and set(independent.values())=={status}
        wa=torch.tensor(a,dtype=torch.float64).softmax(0).numpy();wb=torch.tensor(b,dtype=torch.float64).softmax(0).numpy()
        r0=binary_weight_risks(wa,m['guidance'],m['mask']);r1=binary_weight_risks(wb,m['guidance'],m['mask'])
        assert scalar(a,wa,m)[2:]==(r0['expected'],r0['high'])
        assert scalar(b,wb,m)[2:]==(r1['expected'],r1['high'])
        assert all((r1[k]>r0[k])==(status=='CERTIFIED_INCREASE') for k in r0)
        checks.append(name)
    tied={**m,'guidance':['1','1']}
    assert all(q['status']=='IDENTITY' for q in compare([1.,0.],[0.,1.],tied['guidance'],tied['mask']).values())
    checks.append('all teacher scores tied')
    invalid={**m,'mask':[True,False]}
    try:compare([0.,1.],[0.,1.],invalid['guidance'],invalid['mask'])
    except ValueError:checks.append('masked finite logit rejected')
    else:raise AssertionError('masked control must reject')
    return dict(passed=True,count=len(checks),checks=checks)


def limit(cfg,end):
    deadline(end)
    if working_set(os.getpid())>cfg['worker_memory_bytes']:raise MemoryError('risk audit memory cap')
    if sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file())>cfg['output_bytes']:raise MemoryError('risk audit output cap')


def main():
    if OUT.exists():raise FileExistsError('one frozen risk audit; no overwrite/retry')
    begin=monotonic();cfg=read(CONFIG);end=begin+cfg['execute_seconds'];torch.set_num_threads(cfg['torch_threads'])
    parent=ROOT/cfg['parent'];pm=read(parent/'delivery_manifest.json');verify(pm['bindings'],pm['external'])
    assert read(parent/'decision.json')['status']=='EXPLICIT_CORRECTION_TARGET_DIAGNOSTIC_PASSED'
    files=[CONFIG,PROTO,Path(__file__).resolve(),parent/'delivery_manifest.json']
    entry=dict(bindings={**pm['bindings'],**{p.relative_to(ROOT).as_posix():sha(p) for p in files}},external=pm['external'],
               stage='FROZEN_PROBE_FULL_RISK_AUDIT',authorization=cfg['authorization'],new_model_forward_calls=0,new_solver_calls=0)
    write_at(OUT,'entry.json',entry);write_at(OUT,'controls.json',controls())
    data=read(parent/'analysis.json');meta,_=load_metadata();assert len(meta)==7680
    routed=[r['cell'] for r in data['cells'] if r['probe'] and r['probe']['necessary_checked_gates_passed']]
    assert routed==cfg['expected_routed_cells'];results=[]
    for source in data['cells']:
        limit(cfg,end);cell=source['cell']
        if cell not in routed:
            results.append(dict(cell=cell,status='REJECTED_BY_PARENT_NECESSARY_CONDITION',risk_states_checked=0));continue
        with np.load(parent/'arrays'/f'{cell}.npz',allow_pickle=False) as f:old=f['logits_before'];new=f['logits_probe']
        bw=torch.from_numpy(old).softmax(-1).numpy();aw=torch.from_numpy(new).softmax(-1).numpy()
        save_at(OUT,'weights/'+cell+'.npz',dict(before=bw,after=aw))
        counts=dict(expected_increase=0,high_increase=0,binary_expected_increase=0,binary_high_increase=0,unresolved=0)
        examples=[];path=OUT/'states'/f'{cell}.jsonl.gz';path.parent.mkdir(parents=True,exist_ok=True)
        with path.open('xb') as raw,gzip.GzipFile(fileobj=raw,mode='wb',mtime=0) as stream:
            for i,m in enumerate(meta):
                if i%64==0:limit(cfg,end)
                n=len(m['mask']);d=compare(old[i,:n].tolist(),new[i,:n].tolist(),m['guidance'],m['mask'])
                b=binary_weight_risks(bw[i,:n],m['guidance'],m['mask']);a=binary_weight_risks(aw[i,:n],m['guidance'],m['mask'])
                c=dict(expected_increase=int(d['expected']['status']=='CERTIFIED_INCREASE'),
                       high_increase=int(d['high']['status']=='CERTIFIED_INCREASE'),
                       binary_expected_increase=int(a['expected']>b['expected']),binary_high_increase=int(a['high']>b['high']),
                       unresolved=int(any(q['status']=='UNRESOLVED_REJECT' for q in d.values())))
                if m['critical']:
                    for k in counts:counts[k]+=c[k]
                    if any(c.values()) and len(examples)<20:examples.append(dict(global_index=i,config=m['config'],record_index=m['record_index'],violations=c,
                        binary_expected_change=str(a['expected']-b['expected']),binary_high_change=str(a['high']-b['high'])))
                row=dict(global_index=i,input_hash=m['input_hash'],critical=m['critical'],directions=d,
                         binary_before={k:str(v) for k,v in b.items()},binary_after={k:str(v) for k,v in a.items()})
                stream.write((json.dumps(row,ensure_ascii=False,separators=(',',':'))+'\n').encode())
        status='RISK_REJECTED' if any(counts.values()) else 'FINITE_RISKS_PASSED_CONSTRUCTOR_UNREVIEWED'
        row=dict(cell=cell,status=status,risk_states_checked=len(meta),counts=counts,first_counterexamples=examples,
                 probe_corrected=source['probe']['counts']['corrected'],full_update_certificate='NOT_ISSUED')
        write_at(OUT,'cells/'+cell+'.json',row);results.append(row)
        print(cell,status,counts,flush=True)
    write_at(OUT,'analysis.json',dict(cells=results,routed_cells=routed,reported_boundaries=len(results),risk_states_checked=len(routed)*7680,
                                  new_parameter_positions=0,new_model_forward_calls=0,new_J_calls=0,new_solver_calls=0,seconds=monotonic()-begin))
    # Another endpoint/weight expression, all recorded rows checked.
    reviewstart=monotonic();reviewend=reviewstart+cfg['review_seconds'];reviewed=[]
    for cell in routed:
        with np.load(parent/'arrays'/f'{cell}.npz',allow_pickle=False) as f:old=f['logits_before'];new=f['logits_probe']
        with np.load(OUT/'weights'/f'{cell}.npz',allow_pickle=False) as f:bw=f['before'];aw=f['after']
        assert np.array_equal(bw,torch.from_numpy(old).softmax(-1).numpy()) and np.array_equal(aw,torch.from_numpy(new).softmax(-1).numpy())
        totals=dict.fromkeys(counts,0);seen=0
        with gzip.open(OUT/'states'/f'{cell}.jsonl.gz','rt',encoding='utf-8') as stream:
            for i,line in enumerate(stream):
                if i%64==0:deadline(reviewend);limit(cfg,end)
                row=json.loads(line);m=meta[i];seen+=1
                assert row['global_index']==i and row['input_hash']==m['input_hash'] and row['critical']==m['critical']
                before=scalar(old[i],bw[i],m);after=scalar(new[i],aw[i],m);d=directions(old[i],new[i],m)
                assert row['binary_before']==dict(expected=str(before[2]),high=str(before[3]))
                assert row['binary_after']==dict(expected=str(after[2]),high=str(after[3]))
                assert {k:q['status'] for k,q in row['directions'].items()}==d
                if m['critical']:
                    totals['expected_increase']+=d['expected']=='CERTIFIED_INCREASE';totals['high_increase']+=d['high']=='CERTIFIED_INCREASE'
                    totals['binary_expected_increase']+=after[2]>before[2];totals['binary_high_increase']+=after[3]>before[3]
                    totals['unresolved']+=any(v=='UNRESOLVED_REJECT' for v in d.values())
        assert seen==7680 and totals==read(OUT/'cells'/f'{cell}.json')['counts']
        reviewed.append(dict(cell=cell,states_verified=seen,independent_endpoint_and_binary_weight_formulas=True))
    write_at(OUT,'review.json',dict(passed=True,cells=reviewed,states_verified=4*7680,seconds=monotonic()-reviewstart))
    lines=['# 固定纠错探针的逐状态风险结果','',
           '**原18个诊断点全部报告；14个已由必要条件拒绝，另外4个逐状态风险全部复核。** 本次没有新增参数点、模型前向、Jacobian或求解。','',
           '|边界|探针纠错|理想期望风险增加|理想高风险增加|二进制期望风险增加|二进制高风险增加|未决|结果|',
           '|---|---:|---:|---:|---:|---:|---:|---|']
    for r in results:
        if not r['risk_states_checked']:continue
        c=r['counts'];lines.append(f"|{r['cell']}|{r['probe_corrected']}|{c['expected_increase']}|{c['high_increase']}|{c['binary_expected_increase']}|{c['binary_high_increase']}|{c['unresolved']}|{r['status']}|")
    lines.extend(['','**局部纠错、原policy目标下降及全状态贪心不退化，仍不足以保证采样风险安全。** 增加的风险意味着部分原错误动作在随机采样中的权重变大；即使最可能动作仍正确，原逐状态安全门槛也应拒绝。该负面结果只否定这些固定方向点，不证明显式目标与原安全约束共同不可行。','',
                  '主复核和独立端点/Fraction实现核对全部30720状态一致。原80/160位精度、1/20阈值及零增长门槛保持，无容忍放宽。具体反例和精确二进制风险变化见各cells文件，全量理想区间见states压缩日志。','',
                  '下一步必须把显式纠错目标与所有原安全约束联合求解；单独推高某个教师动作会牵动共享参数下其他状态的采样分布。目标选择须考虑原半径内的导数需求，不能只依据最小logit间隔。新接入须先检验目标行、全部2305列导数、原完整门槛及stored证书，再单独登记18边界求解。原全覆盖可靠纠错仍为7/18；训练/窗口等保持关闭。',''])
    (OUT/'RESULTS.md').write_text('\n'.join(lines),encoding='utf-8')
    verify(entry['bindings'],entry['external']);limit(cfg,end)
    write_at(OUT,'decision.json',dict(status='FROZEN_CORRECTION_PROBE_RISK_AUDIT_PASSED',reported_boundaries=18,risk_reviewed_boundaries=4,
                                    risk_rejected=sum(r.get('status')=='RISK_REJECTED' for r in results),
                                    full_update_certificates_issued=0,reliable_correction_verified=False,joint_feasibility='UNKNOWN',training_permission=False))
    seal(OUT,entry);m=read(OUT/'delivery_manifest.json');verify(m['bindings'],m['external'])
    print('FROZEN_CORRECTION_PROBE_RISK_AUDIT_PASSED',flush=True)


if __name__=='__main__':main()
