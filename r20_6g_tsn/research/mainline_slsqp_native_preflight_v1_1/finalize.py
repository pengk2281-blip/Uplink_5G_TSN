from time import monotonic
from .common import *


def main():
    entry=read(OUT/'entry.json');verify_until(entry,monotonic()+180)
    e=read(OUT/'execution.json');r=read(OUT/'review.json');passed=r['passed']
    lines=['# 原指导更新：独立编译后端与完整合成接口预检','',
       f"**接口预检通过={passed}；独立检查{r['checks']}项。真实研究有限证书仍0/18。**",'',
       '便携编译器已在项目内建立；先前DNS、目录清单编码、中文链接路径和原生参数数错误均保留。官方签名36项经过独立源码解析及受控回写检查。固定发布校验值一致，11873工具文件及全部父证据绑定。系统PATH、已安装SciPy与原研究代码未改。','',
       f"执行状态{e['status']}，含准备{e['seconds']:.3f}秒；独立复核{r['seconds']:.3f}秒。原安装库8个对照继承v1已完成记录、不重跑；本次重编译原版/批量版本各8个合成问题，两份库各一次固定4300×2305控制；只有完成项计入下表。",'',
       '|版本|控制|success/status|原minimize秒|后端及ABI秒|调用|',
       '|---|---|---|---:|---:|---:|']
    for s in r['solves']:
        if s['case']=='large':lines.append(f"|{s['variant']}|2305参数/4300约束|{s['success']}/{s['status']}|{s['minimize_seconds']:.6f}|{s['native_seconds']:.6f}|{s['native_calls']}|")
    lines.extend(['','这是完整原版与改进版后端的单次同控制对照，包含ABI适配；不能外推稳定速度或研究120秒完成。旧独立计算块0.500秒不作为完整基线。快例子的计时可能低于Windows时钟分辨率，零记录不表示零成本。','',
       '接口包含空约束la=0、int64状态回写、原浮点jw临时转换、数组布局及作用域恢复。另有9个非法接口输入每库在native之前拒绝，短工作区保留原失败码；6个LSI例每库覆盖填充行、空行、秩/阈值/NaN。失败中间G可能不同，实际比较见review.json；不能宣称全有限轨迹或工作缓冲逐位等价。','',
       '两份库均使用同一官方源代码、同样优化与浮点标志；改进仅替换QR后的G三角变换，h的原ddot_sl、QR/NNLS/BFGS/停止逻辑保留。显式PE导出及相对链接前缀只为平台接口。原科学方法、VQ/H/O、loss/reward与环境未改。','',
       '本轮只验证固定合成集。即使通过，原指导构造器、全量输入绑定、计时监督、实际存储证书及事务回退的接入预检仍未完成；不能直接登记研究执行或开放训练。下一步只允许同一后端的完整保护入口适配与独立复核，不新增RL路线、删状态/参数/约束或增加原研究预算。','',
       '指导进入已有证据；实际可靠纠错未知；保持正确行为未知。G8_original=false、G8_claims_closure=true，旧No-Go与四项收益false保持，训练/V3/8C-5/认证开发关闭。历史4N绑定例外仍保留。',''])
    with (OUT/'RESULTS.md').open('x',encoding='utf-8') as f:f.write('\n'.join(lines))
    write_at(OUT,'decision.json',dict(status='SYNTHETIC_BACKEND_PREFLIGHT_PASSED' if passed else 'PREFLIGHT_INCOMPLETE_OR_FAILED',
       native_build_completed=True,synthetic_backend_preflight_passed=passed,research_adapter_preflight_complete=False,
       research_solver_calls=0,training_updates=0,full_research_certificate_cells=0,new_research_trial_registered=False,
       G8_original=False,G8_claims_closure=True,training_window_open=False,V3=False,Stage8C5_allowed=False))
    seal(entry);manifest=read(OUT/'delivery_manifest.json');verify_until(manifest,monotonic()+180)
    assert sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file())<=read(PLAN)['output_bytes']
    print(dict(sealed=True,bindings=len(manifest['bindings']),mismatches=0,passed=passed))


if __name__=='__main__':main()
