import ctypes
import shutil
from pathlib import Path
from time import monotonic
import scipy.optimize._slsqp as native
from .common import OUT,PLAN,ROOT,read,write_at,verify_until,seal


def main():
    entry=read(OUT/'entry.json');verify_until(entry,monotonic()+120)
    execution=read(OUT/'execution.json');review=read(OUT/'review.json');cfg=read(PLAN)
    commands={s:shutil.which(s) for s in ('gfortran','ifort','ifx','flang','clang','gcc','cl','cmake')}
    locations=['C:/msys64/mingw64/bin/gfortran.exe','C:/msys64/ucrt64/bin/gfortran.exe',
               'C:/rtools45/ucrt64/bin/gfortran.exe','C:/rtools44/x86_64-w64-mingw32.static.posix/bin/gfortran.exe',
               'C:/Program Files (x86)/Intel/oneAPI/compiler','C:/Program Files/Microsoft Visual Studio',
               'C:/Program Files (x86)/Microsoft Visual Studio/Installer/vswhere.exe']
    library=ctypes.WinDLL(native.__file__);kernel=ctypes.WinDLL('kernel32',use_last_error=True)
    kernel.GetProcAddress.argtypes=[ctypes.c_void_p,ctypes.c_char_p];kernel.GetProcAddress.restype=ctypes.c_void_p
    exports={s:bool(kernel.GetProcAddress(library._handle,s.encode())) for s in
             ('slsqp_','lsq_','lsi_','lsei_','ldp_','ddot_sl_','PyInit__slsqp')}
    write_at(OUT,'build_capability.json',dict(PATH_commands=commands,checked_locations={s:Path(s).exists() for s in locations},
         native_exports=exports,compiler_search_exhaustive=False,native_numeric_calls_in_this_inspection=0,
         installed_SciPy_modified=False,compiled_prototype=False))
    a=read(ROOT/'r20_6g_tsn/artifacts/mainline_binding_guard_repair_trial_v1_1/stop_arithmetic.json')['cells'][0]
    returned=sum(v['seconds'] for v in a['backend_returned'])
    # Retain the parent's published pending interval; diagnostic controls cannot reattribute it.
    lines=['# 原VQ指导更新：编译后端成本审查与单一计算原型','',
       '**这是无业务数据的计算诊断，不是新的RL实验，也没有取得实际纠错证书。**','',
       f"执行状态{execution['status']}；独立数值复核通过={review['passed']}，检查{review['checks']}项。执行含准备{execution['total_seconds_including_preparation']:.3f}秒；独立复核{review['seconds']:.3f}秒。父3736项绑定继承，原18边界及研究预算不变。",'',
       '|参数n|约束m|原minimize秒|编译后端返回秒|后端调用|已知零最优点|',
       '|---:|---:|---:|---:|---:|---|']
    for c in review['controls']:
        lines.append(f"|{c['n']}|{c['m']}|{c['minimize_seconds']:.6f}|{c['native']['returned_seconds']:.6f}|{c['native']['native_calls']}|通过|")
    lines.extend(['','四组各一次，未做速度统计或结果选择。它们的起点已是严格可行的全局最优点，因此无需学习也可能承担完整密集计算成本；不能从这些数值外推真实约束的收敛或内部子程序耗时。', '',
       f'父实际试验12次完整返回的后端区间独立求和为{returned:.6f}秒；第13次未返回。父记录后端总观察112.671秒、首到期观察120.031秒。当前研究完整证书仍0/18，未生成或更新真实策略。','',
       '[原版本官方源码](https://raw.githubusercontent.com/scipy/scipy/v1.15.3/scipy/optimize/slsqp/slsqp_optmz.f)937～944行的三角变换可表达为X E=G和h\'=h-X f。一次变换需m n(n-1)/2个标量乘积；n=2305、m=4300时约114.18亿。此为源代码操作计数，不是内部计时或全SLSQP复杂度。','',
       '## 原型核查','',
       '独立原型使用已有BLAS的右侧上三角求解，小型真值由另一份Fraction通用消元计算。它只实现QR之后的三角变换；没有实现QR、LDP/NNLS、BFGS、线搜索及全部SLSQP状态机。'] )
    for q in review['prototype']:
        if q['id']=='large':
            lines.extend(['',f"固定4300×2305矩阵单次原型用时{q['transform_seconds']:.6f}秒；独立矩阵后向误差{q['matrix_backward_error']:.6g}，h后向误差{q['h_backward_error']:.6g}。未运行原Fortran该子程序作为时间对照，不能宣称该子程序提速倍率或真实120秒内完成。"])
        elif q['id']=='cancellation':
            lines.extend(['',f"取消误差反例：精确解{q['exact_cancellation_solution']}；原标量与批量输出逐位相同={q['bitwise_scalar_vs_batched']}；各输出真值差见review.json。即使数学变换相同，浮点轨迹仍可能改变，不能按位等价接入。"])
    lines.extend(['','## 对作用链的意义','',
       '指导进入策略已有原证据；可靠纠错和保持正确行为仍未知。当前新证据用于解释计算阻断，不证明指导本身有效或无效。无候选就不能对纠错/行为保持作正负验收，也不能把零起点数值对照当作研究策略改进。','',
       '当前未发现可用Fortran编译器，安装模块也未导出LSI等内部符号；检查范围见build_capability.json，不宣称系统全面不存在编译工具。本原型未接入求解器、未改SciPy，没有新研究试验。','',
       '下一步仅解决同一SLSQP计算实现的编译与完整接口验证：建立独立后端构建，明确允许浮点轨迹变化，保留全部状态/参数/完整代理和原最终证书。完成这一步之前，不应再次运行原18边界；不得通过缩小保护集合、提高预算或改RL方法绕过当前阻断。','',
       'G8_original=false；G8_claims_closure=true。原四项收益false、全部No-Go、40位置训练窗口关闭、V3/8C-5和认证开发封存保持。历史4N绑定例外保留，未宣称全部历史封存一致。',''])
    with (OUT/'RESULTS.md').open('x',encoding='utf-8') as f:f.write('\n'.join(lines))
    write_at(OUT,'decision.json',dict(status='BACKEND_DIAGNOSTIC_COMPLETED' if review['passed'] else 'DIAGNOSTIC_INCOMPLETE',
        complete_backend_repair=False,prototype_only=True,real_finite_correction='UNKNOWN',
        real_reliable_behavior_preservation='UNKNOWN',old_trial_resumed=False,new_research_trial_registered=False,
        backend_compiler_blocking=True,conditional_step='independent backend build and full safety preflight',
        G8_claims_closure=True,**cfg['closed']))
    seal(entry);manifest=read(OUT/'delivery_manifest.json');verify_until(manifest,monotonic()+120)
    assert sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file())<=cfg['output_bytes']
    print(dict(bindings=len(manifest['bindings']),mismatches=0,sealed=True,research_solver_calls=0))


if __name__=='__main__':main()
