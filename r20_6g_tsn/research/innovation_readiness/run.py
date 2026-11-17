"""Inspect immutable teacher inputs and all old checkpoints without updates."""
from collections import Counter, defaultdict
from datetime import datetime, timezone
from hashlib import sha256
from math import log
from pathlib import Path
import json
import struct

REPO = Path(__file__).resolve().parents[3]
ROOT = REPO / 'r20_6g_tsn'
OUT = ROOT / 'artifacts/innovation_readiness_diagnostic'
CONFIG = ROOT / 'configs/innovation_readiness_diagnostic.json'
PROTOCOL = ROOT / 'docs/INNOVATION_READINESS_DIAGNOSTIC_PROTOCOL.md'


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def write(name, data):
    path = OUT / name
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    path.write_text(json.dumps(data, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def row_bytes(row):
    return struct.pack('<'+'d'*len(row), *row)


def stratum(row, name):
    multi = sum(row['mask']) > 1
    return name == 'all' or name == 'multi_legal' and multi or name == 'multi_legal_weight1' and multi and row['weight'] == 1 or name == 'multi_legal_weight0.1' and multi and row['weight'] == .1


def representation(rows):
    groups = defaultdict(Counter)
    duplicates = []
    violations = []
    ce_bound = 0.
    for idx, row in enumerate(rows):
        target = row['target']
        if target >= len(row['mask']) or not row['mask'][target]:
            violations.append(idx)
            continue
        encoded = tuple(row_bytes(r) for r in row['features'])
        key = encoded, tuple(row['mask'])
        groups[key][target] += 1
        same = [j for j, r in enumerate(encoded) if row['mask'][j] and r == encoded[target]]
        if len(same) > 1:
            duplicates.append(dict(row=idx, target=target, equivalent_legal_indices=same,
                                   teacher_probability_upper_bound=1/len(same)))
            ce_bound += log(len(same))
    bad = [c for c in groups.values() if len(c)>1]
    unavoidable = sum(sum(c.values())-max(c.values()) for c in bad)
    return dict(rows=len(rows), target_mask_violations=violations, unique_exact_inputs=len(groups),
                conflicting_input_groups=len(bad), conflicting_rows=sum(sum(c.values()) for c in bad),
                empirical_point_label_errors_lower_bound=unavoidable,
                empirical_point_label_error_rate_lower_bound=unavoidable/len(rows) if rows else None,
                duplicate_target_feature_count=len(duplicates), duplicate_target_feature_examples=duplicates[:10],
                mean_point_label_CE_symmetry_lower_bound=ce_bound/len(rows) if rows else None)


def check_toys():
    # Same full input with two targets requires at least one point-label error;
    # its tied candidate inputs additionally limit each probability to 1/2.
    aa = dict(features=[[1.],[1.]], mask=[True, True], target=0, weight=1.)
    bb = dict(aa, target=1)
    rr = representation([aa, aa, bb])
    assert rr['empirical_point_label_errors_lower_bound'] == 1
    assert rr['duplicate_target_feature_count'] == 3
    assert abs(rr['mean_point_label_CE_symmetry_lower_bound']-log(2)) < 1e-12
    cc = dict(features=[[1.],[2.]], mask=[True,False], target=0, weight=1.)
    assert representation([cc])['duplicate_target_feature_count'] == 0
    assert representation([dict(cc,target=1)])['target_mask_violations'] == [0]
    return dict(passed=True, checks=['contradictory_exact_inputs', 'shared_feature_probability_bound', 'mask_legality'])


def evaluate(policy, rows, pack, torch, batch_size, names):
    collected = []
    with torch.no_grad():
        for start in range(0,len(rows),batch_size):
            sub = rows[start:start+batch_size]
            x,p,m = pack(sub)
            logits = policy(x,p,m)
            targets = torch.tensor([r['target'] for r in sub])
            losses = torch.nn.functional.cross_entropy(logits,targets,reduction='none')
            probs = logits.softmax(-1)
            for j,row in enumerate(sub):
                # Deliberately no deployment EDF/ID tie-break: metadata is absent.
                winners = (logits[j] == logits[j].max()).nonzero().flatten().tolist()
                collected.append(dict(ce=float(losses[j]), target_probability=float(probs[j,row['target']]),
                                      strict=int(winners==[row['target']]), coverage=int(row['target'] in winners),
                                      tie=int(len(winners)>1)))
    result = {}
    for name in names:
        picked = [(r,v) for r,v in zip(rows,collected) if stratum(r,name)]
        n = len(picked)
        result[name] = dict(n=n)
        if n:
            result[name].update(mean_cross_entropy=sum(v['ce'] for r,v in picked)/n,
                mean_weighted_CE=sum(r['weight']*v['ce'] for r,v in picked)/n,
                mean_teacher_probability=sum(v['target_probability'] for r,v in picked)/n,
                strict_top1_agreement=sum(v['strict'] for r,v in picked)/n,
                optimistic_argmax_set_coverage=sum(v['coverage'] for r,v in picked)/n,
                argmax_tie_fraction=sum(v['tie'] for r,v in picked)/n)
    return result


def gradient_norm(policy, rows, pack, torch, batch_size):
    policy.zero_grad(set_to_none=True)
    for start in range(0,len(rows),batch_size):
        sub = rows[start:start+batch_size]
        x,p,m = pack(sub)
        targets = torch.tensor([r['target'] for r in sub])
        weights = torch.tensor([r['weight'] for r in sub],dtype=torch.float64)
        loss = (torch.nn.functional.cross_entropy(policy(x,p,m),targets,reduction='none')*weights).sum()/len(rows)
        loss.backward()
    value = sum(float(q.grad.square().sum()) for q in policy.parameters() if q.grad is not None)**.5
    policy.zero_grad(set_to_none=True)
    return value


def main():
    c = json.loads(CONFIG.read_text(encoding='utf-8'))
    dataset = REPO / c['dataset']
    manifest = REPO / c['dataset_manifest']
    checkpoints = [ROOT/f'artifacts/stage8c4n/{v}/seed{s}/checkpoint{k}.pt'
                   for v in c['variants'] for s in c['seeds'] for k in c['checkpoints']]
    sources = [CONFIG,PROTOCOL,Path(__file__),Path(__file__).parent/'__init__.py',
               REPO/'rl_training/stage8c4n_learning.py',ROOT/'research/stage8c4n/structure.py',
               ROOT/'structured_rl/observer.py',ROOT/'structured_rl/optimized_opportunity.py',
               ROOT/'model/event_engine.py',dataset,manifest]+checkpoints
    protected = {p.relative_to(REPO).as_posix():sha(p) for p in sources}
    write('entry.json',dict(config=c, frozen_before_numeric_load=True,
        utc=datetime.now(timezone.utc).isoformat(), bindings=protected,
        policy_updates=0, environment_steps=0, held_out_reads=0, G8=False))
    write('toy_checks.json',check_toys())
    from rl_training.stage8c4n_learning import torch, Learner, pack, phash
    torch.set_num_threads(c['threads'])
    data = torch.load(dataset,map_location='cpu',weights_only=False)
    dm = json.loads(manifest.read_text(encoding='utf-8'))
    assert dm['sha'] == protected[c['dataset']]
    assert dm['configs'] == list(data['perconfig']) and len(data['demos']) == dm['states'] == 7680
    reprs = {sid:representation(rows) for sid,rows in data['perconfig'].items()}
    reprs['all_train'] = representation(data['demos'])
    assert all(not r['target_mask_violations'] for r in reprs.values())
    write('representation.json',reprs)
    outputs = []
    for v in c['variants']:
        for s in c['seeds']:
            for k in c['checkpoints']:
                learner = Learner.load(ROOT/f'artifacts/stage8c4n/{v}/seed{s}/checkpoint{k}.pt')
                before = phash(learner.policy)
                start_steps = learner.optimizer_steps
                result = {sid:evaluate(learner.policy,rows,pack,torch,c['batch_size'],c['strata'])
                          for sid,rows in data['perconfig'].items()}
                result['all_train'] = evaluate(learner.policy,data['demos'],pack,torch,c['batch_size'],c['strata'])
                gn = gradient_norm(learner.policy,data['demos'],pack,torch,c['batch_size'])
                assert before == phash(learner.policy) and start_steps == learner.optimizer_steps
                q = dict(variant=v,seed=s,checkpoint=k,metrics=result,teacher_CE_gradient_norm=gn,
                         policy_hash_unchanged=True,optimizer_steps_added=0)
                outputs.append(q)
                print(v,s,k,'multi pT',round(result['all_train']['multi_legal'].get('mean_teacher_probability',0),6),flush=True)
    assert len(outputs) == 45
    write('checkpoint_diagnosis.json',outputs)
    mismatch = [p for p,h in protected.items() if sha(REPO/p)!=h]
    assert not mismatch
    write('completion.json',dict(complete=True,cells=len(outputs),teacher_states=7680,
          input_binding_mismatches=mismatch,policy_updates=0,environment_steps=0,held_out_reads=0,
          original_No_Go_unchanged=True,G8=False,diagnostic_not_innovation_certification=True))
    report(c,reprs,outputs)


def report(c,reprs,outputs):
    rr = reprs['all_train']
    lines = ['# 实验优先：第一轮冻结方法诊断结果','',
        '本轮完成离线诊断，未启动新policy训练。原No-Go与G8=false不改变；论文写作暂缓。', '',
        f"静态teacher训练数据{rr['rows']}条；标签mask违规{len(rr['target_mask_violations'])}；精确不同输入{rr['unique_exact_inputs']}；矛盾输入组{rr['conflicting_input_groups']}；共享相同target特征的状态{rr['duplicate_target_feature_count']}。", '',
        '精确输入无冲突不证明公开Observation充分；本诊断没有近邻冲突搜索或未知分布标签。', '',
        '|方法|seed|checkpoint|多动作窗口数|teacher平均概率|CE|原加权CE|strict top1|乐观argmax覆盖|tie比例|全训练CE梯度范数|',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in outputs:
        m = r['metrics']['all_train']['multi_legal']
        lines.append('|'+ '|'.join([r['variant'],str(r['seed']),str(r['checkpoint']),str(m['n'])]+[
            f'{m[k]:.6f}' for k in ['mean_teacher_probability','mean_cross_entropy','mean_weighted_CE',
            'strict_top1_agreement','optimistic_argmax_set_coverage','argmax_tie_fraction']]+[f"{r['teacher_CE_gradient_norm']:.6f}"])+ '|')
    lines += ['', '## 如何用于后续实验', '',
        '这些数据区分标签/表示的可观察问题与冻结checkpoint拟合程度，不能独立识别样本不足、优化瓶颈或模型表达能力。B3只受VQ teacher指导，B3F不受teacher指导；对full teacher的拟合诊断不等于这些方法的训练目标优劣。', '',
        '零初始化的全部logit相同，乐观argmax覆盖可能100%；strict top1和teacher概率须同时报告。运行时EDF/ID tie-break未在本诊断重建，不能将strict top1当部署错误率。', '',
        'BC与RL的CE区别不等于系统性能差异。增加训练、新teacher、新网络或新的不确定环境都未获得本诊断准入。必须先明确缺口对应的科学假设、已有覆盖和模型来源，再设计后续实验。', '',
        '下一步实验准备应针对：结构耦合是否具有新信息；VQ显式指导是否有独立作用；student能否正确表达结构标签。已有4L/4N相同问题先去重，避免把旧实验重复作为新创新。', '',
        '全部45个原checkpoint保留，不做best选择；每配置及权重分层数值见checkpoint_diagnosis.json。输入/源码与协议绑定见entry.json，零更新与哈希核查见completion.json。']
    path = OUT/'RESULTS.md'
    if path.exists():raise FileExistsError(path)
    path.write_text('\n'.join(lines)+'\n',encoding='utf-8')


if __name__ == '__main__':
    main()
