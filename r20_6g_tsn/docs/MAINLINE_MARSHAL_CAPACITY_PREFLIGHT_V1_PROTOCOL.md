# 原marshal2完整遍历：固定初始容量候选预检

2026-10-11。依据字段诊断及独立复核，两个控制的完整/字段编码比例1.245572、1.454462通过事前1.20定位门槛。本轮验证唯一容量候选；旧前缀复制与Python分块仍No-Go，旧研究试验不恢复。

## 唯一计算改变

获取CPython v3.10.20官方marshal.c与LICENSE，保存URL、大小和SHA256。仅提取writer和WriteObjectToString部分，版本固定为原2：w_ref和引用表初始化按原version<3的不可达分支简化；不修改w_object、类型编码、整数/浮点/Unicode/容器遍历、深度、增长规则、最终缩短和失败检查。编译同一个独立扩展，其中reference从原50字节开始，candidate从固定128MiB开始。两者共同适配代码完全相同，只有传入初始容量不同；原builtin仍是第三方数值/语义参考。

固定128MiB在已知两个合成输出约44.262/79.385MiB上避免中途容量增长；若输出超出容量，继续执行原w_reserve规则。不用结果调整容量。该容量会增加小输入峰值，必须公开。不得改变解释器、全局marshal、原binding函数、构造器或数值求解。候选只是独立模块，不安装到Python环境。

保持一个原marshal.dumps审计事件（相同根对象和version=2）、一次完整GIL保护遍历、Windows原1000深度、完整输出字节和失败类别/文本。任何与本机builtin不一致即关闭候选。资源耗尽路径不能宣称完全同等：预分配会提前申请较大内存；实际内存限额触发即拒绝，本候选不能自动提高原研究预算。

## 预检和判据

固定普通类型、长整数边界、符号零/非有限浮点、NaN位型、复杂数、UTF8/代理字符、Unicode与bytes边界、list/tuple/dict顺序、共享树、set/frozenset、code object、缓冲对象、未知对象和1000深度边界。要求原builtin、native reference、native candidate输出逐字节一致，失败类别及文本一致。数值token及全部22个完整basis字段变更检查继承，但重新对三路径实际计算核对；末张量字节/末metadata变化继续改变摘要。

独立子进程分别用同一hook测试原builtin/reference/candidate：记录审计数量、根对象、版本，验证首事件修改metadata后生成同一输出，hook抛异常时相同传播。源码拒绝Py_BEGIN_ALLOW_THREADS，遍历期间不主动释放GIL；不把此源码检查冒充所有并发行为形式证明。

两个原纯合成完整basis控制各固定5组三路径测量，顺序循环builtin/reference/candidate、reference/candidate/builtin、candidate/builtin/reference。包括完整full_fields/token、序列化、原prefix拼接与SHA256；不叠加旧prefix候选。事前成本门槛：candidate中位数同时≤0.90×builtin和≤0.90×native reference，两个规模全部通过。否则成本No-Go，不重测、改容量、改门槛或接入。

另外单次tracemalloc测三路径完整序列化（不计时），记录输入外可追踪峰值，公开预分配开销；不当作进程峰值或研究运行预测。独立复核构造不同标量/树/数值token，用builtin完整字节核对两native路径，复核主三路径记录、全部计时中位数和判定，性能不重测。

## 来源、依赖与停止

只用已封存本地GCC编译器、当前Python3.10.20头文件、import library及DLL；额外完整绑定全部头文件与Python依赖。官方源获取各限20秒、1MiB；编译一次、限30秒、无可见窗口，失败不换编译器重试。获取后封存输入，编译前独立绑定源生成合同；编译参数-O2且禁止fast-math与浮点收缩。主阶段300秒、复核300秒、hook子进程20秒；内存2GiB、输出64MiB；重试0。

原builtin并非已证明与上游源码逐位相同的Anaconda二进制，native reference与builtin对照正是适配门槛；有限案例不是全部支持对象域的形式证明。获取、编译、loader、输出或复核失败保持原失败，不改封存代码。即使通过也仅有独立接入预检条件，不登记真实18边界研究求解。

无研究checkpoint读取、研究网络/参数点/求解、训练、环境重放、新O和held-out语义开发读取。G8_original=false、G8_claims_closure=true；训练/窗口、8C-5/V3及全部旧No-Go保持。
