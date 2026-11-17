"""Seal a design-only delivery; deliberately no solver/learner imports."""
import argparse
import hashlib
import json
from pathlib import Path
from time import monotonic
from .checks import main as design_checks

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT/'r20_6g_tsn'
OUT = BASE/'artifacts/mainline_behavior_repair_design_v1'
CONFIG = BASE/'configs/mainline_behavior_repair_design_v1.json'
PROTO = BASE/'docs/MAINLINE_BEHAVIOR_REPAIR_DESIGN_V1.md'


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def write(name, value):
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT/name).open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')


def check_bindings(bindings, deadline=None):
    for path, expected in bindings.items():
        if deadline is not None and monotonic() >= deadline:
            raise TimeoutError('design delivery hash-check deadline')
        if not (ROOT/path).is_file() or sha(ROOT/path) != expected:
            raise AssertionError('binding changed: '+path)


def main(verify=False):
    if verify:
        manifest = read(OUT/'delivery_manifest.json')
        check_bindings(manifest['bindings'])
        print(dict(read_only=True, mismatches=0, bindings=len(manifest['bindings']),
                   status=read(OUT/'decision.json')['status'], design_complete=True,
                   real_candidate_feasibility='UNKNOWN', training_permission=False, G8_original=False))
        return
    if OUT.exists():
        raise FileExistsError('preserve completed design delivery')
    start = monotonic()
    config = read(CONFIG)
    deadline = start + config['this_delivery']['design_check_seconds']
    source = ROOT/config['source_review']
    bindings = dict(read(source)['bindings'])
    bindings[source.relative_to(ROOT).as_posix()] = sha(source)
    files = [CONFIG, PROTO, *Path(__file__).parent.glob('*.py')]
    bindings.update({p.relative_to(ROOT).as_posix():sha(p) for p in files})
    check_bindings(bindings, deadline)
    write('entry.json', dict(config=config, authorization_scope='repair design and data-free checks only',
                             bindings=bindings, mutable_navigation_excluded='CURRENT_DELIVERY.md'))
    report = design_checks()
    write('design_checks.json', report)
    check_bindings(bindings, deadline)
    seconds = monotonic()-start
    assert seconds < config['this_delivery']['design_check_seconds']
    decision = dict(status='DESIGN_COMPLETE_DATA_FREE_CHECKS_PASSED_REAL_FEASIBILITY_UNKNOWN',
                    design_complete=True, design_frozen=True, adopted_for_execution=False,
                    checks=report['checks'], design_check_seconds=report['seconds'], total_seconds=seconds,
                    bounded_candidate_constructor_specified=True, candidate_constructor_implemented=False,
                    numerical_interval_reference_implemented=True, independent_rational_fixture_check_passed=True,
                    transaction_reference_implemented=True, real_learner_transaction_adapter_implemented=False,
                    shared_parameter_feasibility='UNKNOWN', finite_real_correction='NOT_TESTED',
                    old_acceptance_changed=False, original_learner_modified=False,
                    original_and_historical_bound_files_unchanged=True,
                    counts=config['this_delivery'], historical4N_binding_exception_preserved=True,
                    training_permission=False, G8_original=False, G8_claims_closure=True,
                    Learning_Benefit=False, Amortization_Benefit=False, Closed_loop_Benefit=False,
                    RL_independent_necessity=False, V3=False, Stage8C5_allowed=False)
    write('decision.json', decision)
    lines = ['# 原结构指导更新接口修复：设计交付', '',
             '**设计完成并冻结；真实共享参数可行性、有限纠错及闭环效果仍未知。**', '',
             '唯一变更位置：原Adam提议之后、policy/value提交之前。保持原6G-TSN环境、Z/Y-H-O、teacher、PPO/CE、网络、reward/critic及数据。', '',
             '候选构造采用一次冻结SLSQP调用，在原2305参数上寻找满足行为约束且接近原Adam的有限位移；不是重复旧LP或结果驱动缩步。求解器成功不等于通过安全证书。', '',
             '安全项：全量逐状态greedy G-regret不增；原critical理想softmax及实际二进制名义权重的期望regret/高regret概率不增；原policy完整目标与B4 value目标分别不升；实际位移在原Adam半径内且至少5%。', '',
             '安全进展还要求入口错误集合的两种期望regret总和均严格下降。40个原计划位置内必须实际纠正入口错误且greedy regret总和下降；全部拒绝、只有分布进展或超时均不算修复成功。', '',
             '事务规格覆盖policy、value、两套Adam、grad/buffer/模式、全部RNG和提交计数。固定采样计划不因拒绝重抽；拒绝保持学习payload，外部审计游标和失败记录保留。', '',
             f"无研究数据检查{report['checks']}项通过，耗时{report['seconds']:.3f}秒；全部来源绑定与设计封存准备{seconds:.3f}秒。", '',
             '区间参考实现以独立256项有理Taylor余项复核80/160位exp和风险区间；包括margin全改善但风险上升、精确平局、最优集合、近零未决、实际位移舍入为零、policy/value互不抵偿及固定窗口失败反例。', '',
             '事务测试仅针对不可变字节payload的规格状态机。真实Learner张量/优化器原子适配、候选solver与全部18边界验证尚未实现或执行，不能把参考实现称为原方法已修复。', '',
             '本轮真实policy前向、gradient、solver、参数提议、optimizer.step、环境、teacher/O、checkpoint和认证开发语义读取均为0。旧No-Go、旧超时和历史4N绑定例外不变。', '',
             '后续依赖：实现构造器及真实事务适配 → 固定18边界一次有限行为证书 → 经准入验证原40位置纠错窗口 → 原development闭环与BC/B6对照。后续执行未获本设计交付自动许可。', '',
             '**G8_original=false、G8_claims_closure=true；训练关闭，无V3、正式8C-5。学习、摊销、闭环收益及RL独立必要性继续false。**', '',
             '[完整修复设计](../../docs/MAINLINE_BEHAVIOR_REPAIR_DESIGN_V1.md)、[机器可读规格](../../configs/mainline_behavior_repair_design_v1.json)、design_checks.json、decision.json及delivery_manifest.json。', '',
             '只读核查：`python -m r20_6g_tsn.research.mainline_behavior_repair_design_v1.deliver --verify`。', '']
    with (OUT/'RESULTS.md').open('x', encoding='utf-8') as stream:
        stream.write('\n'.join(lines))
    own = [p for p in OUT.rglob('*') if p.is_file()]
    write('delivery_manifest.json', dict(bindings={**bindings, **{p.relative_to(ROOT).as_posix():sha(p) for p in own}},
                                         original_sources_and_No_Go_preserved=True,
                                         navigation_not_a_certificate='CURRENT_DELIVERY.md', training_permission=False))
    print(dict(status=decision['status'], checks=report['checks'], seconds=seconds,
               bindings=len(read(OUT/'delivery_manifest.json')['bindings']), real_updates=0))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--verify', action='store_true')
    main(parser.parse_args().verify)
