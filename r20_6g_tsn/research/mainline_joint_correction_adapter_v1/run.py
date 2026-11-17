"""One sealed synthetic registration; research remains separately registered."""
from .common import *


def main():
    c,e=freeze()
    try:
        from .checks import main as checks
        checks(c,e)
        verify(e['bindings'],e['external']);manifest(OUT,e,'primary_manifest.json')
        from .review import main as review
        review(c,e)
        verify(e['bindings'],e['external'])
        p=read(OUT/'implementation_checks.json');r=read(OUT/'review.json')
        lines=['# 显式纠错与原安全约束联合接入预检','',
               '**联合构造器已完成合成接入与独立导数复核；本登记没有真实研究求解。** 原行为保护、逐状态风险、原policy目标及范数约束全部保留，新目标作为额外约束共同求解。','',
               '目标选择按原位置各非最优动作线性位移需求的最大值排序，再以global_index打破平局。它考虑导数大小，却仍不是联合或非线性可行性证明；只有新的正式18边界求解与完整stored证书才能判断实际效果。','',
               f"主预检{p['checks']}项、独立复核{r['checks']}项通过。六个B4/B5/B6×zero/nonzero输入、12个固定点的所有旧代理/有符号/内缩值及全部2305列导数，映射回原顺序后逐位保持。独立四状态输入的联合全行自动微分最大差{r['maximum_independent_J_error']:.6g}。数值容差只用于交叉实现核对，不放宽安全门槛。",'',
               '目标要求实际stored最优动作对所有合法非最优动作保留正margin。目标margin和原内缩保护各计一次，缓存不重复减margin；原完整代理、有符号全行和最终存储门槛保持。目标、选择表、函数和旧完整缓存篡改拒绝，错误stored动作不会进入原证书，生产工厂与上下文恢复检查通过。','',
               '研究checkpoint读取、研究前向/J/参数点、求解器及编译数值调用、训练/提交/保存/环境重放/新O/held-out开发均0。本结果不新增正式纠错通过点，可靠纠错仍以旧7/18为准；原训练/40位置窗口、8C-5/V3保持关闭。','',
               '下一步：另行登记原18边界、各一次的联合目标有限验证，保持原顺序、原180秒求解/300秒阶段、20次迭代、64参数评价/24次求解J和完整安全门槛；目标选择新增导数扫描明确计入完整阶段与解析动作计数。孤立资源停止仍核对清理后继续其余边界，禁止按结果重选目标或重复求解。','']
        (OUT/'RESULTS.md').write_text('\n'.join(lines),encoding='utf-8')
        write_at(OUT,'decision.json',dict(status='JOINT_CORRECTION_ADAPTER_PREFLIGHT_PASSED_RESEARCH_NOT_EXECUTED',
                                        synthetic_checks=p['checks'],independent_checks=r['checks'],research_trial_registration_allowed=True,
                                        reliable_correction_verified=False,training_permission=False,joint_feasibility='UNKNOWN'))
        seal(OUT,e);m=read(OUT/'delivery_manifest.json');verify(m['bindings'],m['external'])
        print(dict(status='JOINT_CORRECTION_ADAPTER_PREFLIGHT_PASSED_RESEARCH_NOT_EXECUTED',checks=p['checks'],review=r['checks']),flush=True)
    except BaseException as error:
        write_at(OUT,'failure.json',dict(status='JOINT_PREFLIGHT_FAILED',error=repr(error),no_scientific_retry=True,research_executed=False))
        seal(OUT,e);raise


if __name__=='__main__':main()
