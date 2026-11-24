# SLA曝光敏感度：数学与信息权限

## 三种敏感度

已释放状态N>0、M、p=M/N，新增一份已确定结果e∈{0,1}：p_e=(M+e)/(N+1)。
相对当前p的增量为(e−p)/(N+1)，miss与on-time两分支之间差为1/(N+1)。
替换同一个已经计入分母的历史miss而保持N固定才是1/N；不能混淆新增结果与替换结果。
N=0时当前比率N/A，首次结果的分支差为1，不能伪造0 miss rate为真实观测。

S1是这组当前经验比率的有限差分，不仅是一个1/N数字。
S2在显式已知最终合同总量D下为1/D；只能比较相同最终分母的miss/on-time结果。当前FlowContract无D或session结束字段，全部7点在线S2=N/A。
public period不蕴含已知会话终点；evaluator中40/80/320等总数只能用于离线结果与反例。

S3：对同一个新增结果，on-time满足而miss违反当且仅当 M≤ε(N+1)<M+1。
continuous excess的分支差为[(M+1)/(N+1)−ε]^+−[M/(N+1)−ε]^+，范围[0,1/(N+1)]。
threshold差为上述跨界区间指示；它是诊断量，不是reward、VQ或policy更新。
margin ε−M/N表示距边界位置；S1表示单位结果的变化幅度；S3需要两者联合。
相同margin、不同N对应不同敏感度；相同Z也不能恢复N或margin（反射债务保留路径信息）。

## 三类目标与不能推出的结论

J_Z=ΣZ_i²/2：packet-equivalent动态债务势；一阶漂移得到raw Z×服务，非线性项和更新顺序仍需区分。
J_M=mean_i[(M_i/N_i)−ε_i]^+：连续比率超额；J_S=mean_i 1{M_i/N_i≤ε_i}：离散满足比例。
最小J_Z、最小J_M、最大J_S的最优动作可相反。这是目标几何差异，不是经典VQ递推错误。
数学结构不同不推出任何规则性能优势，更不推出原创性或长期队列稳定。

## 唯一B6诊断控制律的来源

对当前public已生成、尚未进入已释放deadline watermark的packet数量q，冻结d=max(1,N+q)。
选势函数 L_d=Σ Z_i²/(2d_i)+Σ_A(Y_i/T_i)²/2，原始Z/Y递推完全不变。
同一个有限已知packet集合、相同分母更新下，动作之间期望g_Z差为−ΔO^X；Y增量差为ΔO^U。
保留势函数的一阶动作相关项得到 G6=Σ (Z_i/d_i)ΔO^X_ai−Σ_A(Y_i/T_i²)ΔO^U_ai。
Z和服务以packet计数为无量纲计数，d也为计数；Y/T以时间单位消除tick尺度。时间项仍保持既有合同归一化。
q不是未来arrival或最终session长度；packet deadline≤watermark的不再计q；不猜pending结果。
此规则只检验曝光条件化是否有控制价值，未声称精确优化J_M/J_S、未声称完整Lyapunov上界最小化。
被忽略的平方增量、动态d项、有限窗口之后arrival、threshold几何均是明确剩余限制。

## 红队检查

只按1/N优先会错误偏向尚安全的新flow；只按margin优先也不能区分单位资源跨界幅度。
高Z但全部O动作对该flow服务无差异时，其贡献为共同偏置，不应改变排序。
future总包数相同或不同，只要public N/M/q相同，B6输入和动作必须相同。
已有Y不可用/未知mask继续生效；任何G6不能解除H保护。已发生业务损失不能由后续成功“抹除”。
