# Stage 8C-4K：曝光敏感度与FNT因果诊断结论

《面向6G-TSN混合流的虚拟队列引导强化学习调度研究》。G1～G7=true，G8=false。
本轮没有policy训练、V3、认证集读取。旧算法/合同/场景/checkpoint保持冻结。

## 28项正式回答

1. Current exposure是已释放deadline结果N；known contract exposure是业务在启动时明示总量D；future真值不可用。

2. 当前所有A/B合同都没有总session曝光字段，在线S2全部N/A；40/80/320只在离线结果中使用。

3. 新增结果success/miss分支差1/(N+1)，各自相对当前比例变化为(e−p)/(N+1)；固定N替换才是1/N。S3以M≤ε(N+1)<M+1判断跨界。

4. Z与敏感度非冗余：相同反射Z和比率可以具有不同N；完整精确历史反例已保存。

5. Margin描述距边界的位置，敏感度描述单位结果变化；二者联合才能判断一次服务是否跨界。

6. margin+H保护短流/当前较高miss-ratio流，因果根DAW解决比例N/A（未确认DAW）；完整闭环改善不能逐根相加。

7. Constraint Geometry Gap成立：packet漂移、连续超额、threshold满足数最优动作可相反。

8. 有限会话配置存在曝光相关分配缺口，计数{'short_competition': 607, 'long_chosen': 372, 'short_chosen': 235, 'long_raw_Z_strictly_higher': 256, 'long_Z_tie': 116}；不能提升为对所有高曝光flow的普遍偏置定理。

9. 短暂启动等待存在，但本轮没有支持会话尺度startup lag。

10. 预登记lag=0/18；早期窗口未获最大Z是另一个统计，不与lag混同。

11. E2最强；E1弱；E3值得合同审查，尚未更改业务信息或验证其额外增量。

12. 宽框ALW=1，与4J较窄框2个ALW不能当作同抽样框的趋势比较。

13. DAW=0，均经过三条既有CRN和完整B4续跑。

14. DER确认下界F=0.00000%、B=0.00000%；名义HT估计见调查表，非总体精确值。

15. DAW配置数=0，重复类型=[]；未标注窗口保留未知。

16. 同吞吐三CRN全相同且改善分布DAW=0。

17. DAW无类型可统计；唯一ALW是Class A/B重传、联合机会与曝光冲突，没有确认重复的短会话DAW。

18. B6解决原B4根DAW比例N/A（未确认DAW）；局部B6选择后的残余DAW=0。

19. B6在六个短会话点三CRN降低worst和excess；不稳定提高满足比例，不稳定优于margin+H。

20. 短流18/18改善，F常开B仍满足平均SLA；B出现2次常开满足→违反，不能宣称无代价。

21. 完整B6仍有SLA违约和红队gap，但没有确认重复的安全单动作剩余DAW；B6完整轨迹/续策略下的残差认证未做。

22. 原B4唯一ALW的worst变化可控；没有确认重复的SLA分布可控残差，不能反推全部债务不可控。

23. 固定合法信息LOconfiguration probe结果见调查artifact；原B4与B6局部剩余分别评估，RL准入={'Need': False, 'Freedom': True, 'Controllability': False, 'Predictability': False, 'Scale': None, 'Repetition': False, 'Relevance': False}。

24. 尚未认证真正RL Learning Region，Scale及新规则闭环残差证据不完备。

25. 优先Route S：控制目标几何与曝光条件化引导审查；暂不走Route R，不继续搜索网络。

26. 不允许建立V3；本轮约束明确禁止，科学准入也未闭合。

27. 第二创新点可推进为曝光/SLA敏感度条件化的VQ/H/O结构引导研究；不是新VQ或已验证RL增量，原创性尚需近邻审查。

28. G8=false，G1～G7独立凭证与全部历史保护复核。

## 证据与限制

17920完整结构窗口、2808多动作框、387根、2466后缀；28个完整规则诊断回放（7原规则复核+21唯一B6）。
新增34项，本轮fresh 375全部通过，inventory 934；没有运行含policy训练的全部inventory。
预登记协议/推导、全部旧文件保护、G1～G7正式核查及receipt见artifacts/stage8c4k/review.json。
第一次B4复核断言混用内存Fraction和JSON字符串已做序列化比较修正；未改变调度、抽样或验收门槛。
三CRN方向性结果不等于跨seed统计独立认证；B4自然根不等于B6轨迹；有限期可行见证不等于每个随机样本都保证SLA。

主要报告：FNT_DISTRIBUTIONAL_ACTIONABILITY.md、SENSITIVITY_GUIDANCE_DIAGNOSTIC.md、
VQ_STARTUP_LAG_REVIEW.md、CONSTRAINT_GEOMETRY_GAP.md、STAGE8C4K_EXPOSURE_BOUND.md。
