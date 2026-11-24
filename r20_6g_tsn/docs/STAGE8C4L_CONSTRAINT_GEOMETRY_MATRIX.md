# 混合流Constraint Geometry Matrix（4L）

| Flow/constraint | VQ及单位 | 可见exposure | Margin | Sensitivity | H | Joint O effect |
|---|---|---|---|---|---|---|
| A average deadline | Z；packet-equivalent | 已释放N；投影仅加当前q | ε−M/N，N=0未知 | 新增结果1/(N+1)；当前cohort替换1/(N+q) | last-success / retry-reserve合法性 | −ΔO.X/(N+q)，正部截断 |
| A communication availability | Y；tick-equivalent | 已报告watermark；watermark→now未知duration区间；当前O公共end | η−U/watermark，零水位未知 | 每tick 1/T* | 报文的服务路径，非设备安全状态 | ΔO.U/T*；time mask与gap共同区间 |
| B average deadline | Z；packet-equivalent | 同A average，最终短会话40/80未知 | ε=.2−M/N | 同A average | 同一冻结H，无B专用松弛 | 同一共同O动作行，不拼per-flow容量 |

压力转换：z=Z/(1packet)、y=Y/业务周期；P2把它们乘到无量纲PCI。选择1packet与1period为明确单位基准，不代表标准统一utility，也不证明不同SLA重要性在业务上相同。该规范选择已在结果前登记，无后验固定系数搜索。

Z记录被反射递推保存的历史超额；margin描述当前总体比例信用；S来自N说明一次结果有多大比例影响。给定完整N/M时margin和S当然可计算，因此本轮不是创造新观测信息，而是改变对已知信息的目标映射。Z单值不能恢复margin和N；margin单值不能恢复S；同样历史统计亦不能恢复不同共同O机会。

## Prefix与recoverability的反例

当前公开N=1、M=1、Z=.8。未来若只再成功一包，终点miss=.5；若再成功99包，终点miss=.01。两种未来在此刻公开状态可完全相同。P2不会硬mask这个flow，但positive prefix-surrogate可能倾向保护它；它无法仅凭当前观测保证这种倾向不损害更接近最终SLA边界的常开flow。

有限共同O行(1,0)、(0,1)对两flow各需.8服务时，独立最大值拼成(1,1)会错误宣称可恢复；共同convex区域x1+x2=1不可能同时达到(.8,.8)。必须比较同一个动作/共同混合。联合recoverability最多能闭合**当前cohort均值**，并不能替代未知未来session total/activation。高sensitivity不等于short优先，也不等于最后机会；最终last opportunity仍由H独立处理。

## 无法由均值O恢复的目标

单包失败概率.1、ε=.2：对均值取positive excess为0；逐随机分支positive excess期望为.08。只有mean O无法区分所有拥有相同mean的随机分布。P2必须标记surrogate，不能冒称精确概率SLA优化。阈值满足数更依赖分布/边界；JS、JE和债务drift不同不是Z递推错误。
