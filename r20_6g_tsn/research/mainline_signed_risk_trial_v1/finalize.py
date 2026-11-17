import argparse
from unittest.mock import patch
from .common import *
from ..mainline_constraint_representation_trial_v1 import finalize as inherited

def supplement(out,e):
    s=read(out/'signed_review.json');assert s['passed'];d=read(out/'decision.json');ex=read(out/'execution.json')
    lines=['# 有符号风险差分：原18边界有限验证','',f"**{d['status']}；完成{d['completed']}/18，SAFE_CORRECTION={d['finite_correction_cells']}。**",'',
        '已冻结的同一数值修复只改变概率风险的差分与导数数值表示。原teacher G、VQ/H/O、CE/PPO/BC/B6、架构、loss/reward/critic、全部保护条件及求解预算保持。旧已停止试验不恢复。', '',
        '原raw solver、旧完整浮点门槛、有符号完整门槛和实际存储证书分别记录。两道代理通过后才允许原7680状态证书；拒绝/不收敛不能当作实际纠错失败或全局不可行证明。', '',
        '|边界|旧完整门槛|新最终门槛|最后缓存是否最终点|结果|','|---|---|---|---|---|']
    for row in s['cells']:
        if row['completed']:
            c=read(out/'cells'/f"{row['cell']}.json");sg=c['signed_risk_screen']
            lines.append(f"|{row['cell']}|{row['full_proxy_status']}|{sg['status'] if sg else '未运行'}|{row.get('cached_point_is_final','N/A')}|{c['status']}|")
    lines.extend(['',f"新增接口实际缓存风险行独立复核{s['full_cache_risk_rows']}条；完整缓存风险值、实际参数构造、全状态forward/weights、精确G及系数逐项核对，旧完整代理逐位核对。风险缓存可能是最后callback而非最终x；仅显式绑定一致才能称最终点。",'',
        '原独立7680状态certificate、输入/梯度/Adam moments与live快照沿用独立审查；新代理复核共享Decimal.exp内核及原独立标量实现，不能称全新独立实现。研究过程中全部J元素未重新独立核对，父合成全列检查与最终实际证书的证据范围分别保留。', '',
        '额外全状态前向、区间差分与风险J工作在counts及全量原观察日志中计数，未宣称成本不变或稳定提速。停止算术见stop_arithmetic.json；原完整浮点验收见RESULTS.md，数值修复解释以本文件和本轮协议为准。', '',
        f"执行含准备{ex['seconds']:.3f}秒，停止原因{ex['stop_reason']}，尝试1、重试0。未完成边界不补齐；超时后内存回退未知，不以文件哈希替代。无实际训练/发布/checkpoint保存、环境重放、新O查询或held-out语义开发读取。", '',
        '固定范围可靠纠错要求18/18 SAFE_CORRECTION，不能以部分边界或静态风险改善替代。当前结果不建立闭环SLA、学习、摊销、泛化或RL独立必要性，也不证明全局可行/不可行。', '',
        '**本登记关闭，不续跑、不重试、增预算或根据结果调margin/倍率/loss。G8_original=false、G8_claims_closure=true；训练/40位置窗口、V3及8C-5关闭。** 原4N绑定例外和全部旧No-Go保留。',''])
    with (out/'SIGNED_RISK_RESULTS.md').open('x',encoding='utf-8') as f:f.write('\n'.join(lines))
    seal(out,e)

def main():
    with patch.object(inherited,'RUN',RUN),patch.object(inherited,'seal',supplement):inherited.trial()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--verify',action='store_true');a=p.parse_args()
    if a.verify:
        m=read(RUN/'delivery_manifest.json');verify(m['bindings'],m['external']);print(dict(bindings=len(m['bindings']),mismatches=0))
    else:main()
