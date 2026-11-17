import argparse
from .common import *


def main(verify_only=False):
    if verify_only:
        m=read(OUT/'delivery_manifest.json');verify(m['bindings'],m['external'])
        print(dict(read_only=True,bindings=len(m['bindings']),mismatches=0,status=read(OUT/'decision.json')['status']));return
    entry=read(OUT/'entry.json');verify(entry['bindings'],entry['external'])
    p=read(OUT/'implementation_checks.json');r=read(OUT/'review.json');assert p['passed'] and r['passed']
    assert not (OUT/'implementation_failure.json').exists() and not (OUT/'review_failure.json').exists()
    d=dict(status='APPEND_ONLY_OBSERVATION_INTERFACE_PASSED_RESEARCH_RUNNER_NOT_ADAPTED',
        implementation_checks=p['checks'],independent_checks=r['checks'],synthetic_concurrent_generations=200,
        real_clock_120_watchdog_verified=True,watchdog_elapsed=r['real_clock_watchdog_elapsed'],
        unique_change='append-only status journal and incremental supervisor; original Recorder preserved',
        old_sources_modified=False,frozen_runner_adapted=False,future_finite_trial_authorized=False,
        research_solver_calls=0,research_checkpoint_reads=0,research_network_calls=0,research_updates=0,
        reliable_correction_verified=False,shared_parameter_feasibility='UNKNOWN',
        actual_previous_incident_holder_identified=False,training_permission=False,window_permission=False,
        G8_original=False,G8_claims_closure=True,Learning_Benefit=False,Amortization_Benefit=False,
        Closed_loop_Benefit=False,RL_independent_necessity=False,V3=False,Stage8C5_allowed=False)
    write('decision.json',d)
    stop=read(OUT/'child_blocked.json')
    lines=['# 原更新修复：追加式观察接口结果','',
        '**追加式事件/状态记录及有界监督检查通过；研究求解未执行，尚未接入原18边界入口。**','',
        '原.tmp→.json替换出错、仅改读取共享标志的候选失败均保留。本轮只修复计时记录接口：状态快照只追加，监督器读取完整记录，不替换已打开的目标文件。原Recorder、TimedConstructor及科学方法/安全门槛不改。','',
        '## 并发与完整性结果','',
        f"主检查{p['checks']}项，独立复核{r['checks']}项通过。普通Python读句柄持续打开时，200代配对并发追加全部成功；序号、事件与计数一一对应，原文件完整前缀保持。新旧sink的207条原事件、208条完整状态及Recorder汇总一致；额外状态可以链接同一事件，未重新定义事件或科学计数。",'',
        '独立复核未调用主状态解析器，逐条重算全部状态、事件父子关系/排他时间和200代绑定。损坏完整行、序号断裂、计数下降、solver起点变化、退出后重启、截断和超长记录均拒绝；短写使logger终止并禁止继续，旧目录不复用。部分尾行不会被当成完整状态，补全后只接纳一次。','',
        '## 真实时钟的合成停止核对','',
        f"合成child只记录新鲜solver/阻塞backend开始，留下未换行的inactive片段后等待，不运行SciPy或研究网络。监督器在solver开始后{r['real_clock_watchdog_elapsed']:.6f}秒的第一次到期检查终止自身child，上限仍为原120秒；采样/调度迟延{r['watchdog_scheduling_overshoot']:.6f}秒单独公开。不能把采样监督表述为连续实时精确终止。",'',
        f"最后完整状态仍保留active起点和未返回的合成backend，尾部{stop['journal']['partial_tail_bytes']}字节未完整inactive记录没有取消计时。每0.1秒采样最大工作集{stop['sampled_peak_working_set_bytes']/2**20:.2f}MiB，低于原2GiB；该值不是连续精确峰值。",'',
        '另有正常、注入错误和完整损坏日志三个实际合成child：正常结束的最终完整状态可读；错误不算成功；损坏日志触发停止。内存/输出/cell预算分支用原常数核对，没有分配2GiB或制造256MiB文件。','',
        '## 结果含义与下一步','',
        '这解除本机固定合成条件下的追加式观察接口阻断，不识别此前实际占用进程，不证明所有系统故障均已排除。记录起点本身未完整写入时，kernel不能在写入返回前启动，外层cell上限继续有效；未公开内部时间不作测量结论。flush提供进程间可见性，不宣称断电耐久。','',
        '下一步仅将这一个已检查的接口绑定到新、独立登记的原有限试验入口，并进行数据无关适配核对。原18边界、全保护合同、原Adam起点、SLSQP及120秒上限必须完整继承；旧已停止目录和源文件不改、不续跑。当前未适配、未授权或执行新的研究有限试验；训练窗口不开放。','',
        f"父{entry['parent_count']}项绑定及外部依赖前后保持，输出封存。历史4N绑定例外及全部旧No-Go继续披露。本轮研究checkpoint读取、网络前向/导数、solver、更新、teacher查询与环境重放均为0；四个child为纯I/O/时间合成检查。",'',
        '**可靠纠错、共享参数可行性和研究求解后端耗时仍未知。** G8_original=false、G8_claims_closure=true；四项收益false，训练、40位置窗口、V3、认证开发访问及正式8C-5关闭。','',
        '只读验证：`python -m r20_6g_tsn.research.mainline_behavior_repair_append_log_v1.finalize --verify`。','']
    with (OUT/'RESULTS.md').open('x',encoding='utf-8') as f:f.write('\n'.join(lines))
    files=sorted(p for p in OUT.rglob('*') if p.is_file())
    write('delivery_manifest.json',dict(bindings={**entry['bindings'],**{p.relative_to(ROOT).as_posix():sha(p) for p in files}},
        external=entry['external'],navigation_excluded='CURRENT_DELIVERY.md'))
    assert sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file())<=read(CONFIG)['output_bytes']
    print(dict(status=d['status'],checks=p['checks']+r['checks'],bindings=len(read(OUT/'delivery_manifest.json')['bindings']),research_solver_calls=0))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--verify',action='store_true');main(p.parse_args().verify)
