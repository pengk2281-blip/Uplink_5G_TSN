# 联合机会精确算法：Stage 8C-4G成本闭合

## 结论与计时口径

计算路径属于C-O2：存在无损精确算法加速，学习近似未通过。保持原四机会、
最多八候选、十六已知活跃packet范围；六机会仅为诊断扩展，不修改生产合同。
727个已有/合成状态及24个扩展配置，X/U/差值/H/mask均为Fraction完全一致。
新算法在research目录，未替换历史production、checkpoint或G4。

所有主计时同一CPU、Torch一线程、batch=1、预热一次；扩展五次、开发三次中位数。
内存独立测量。开发总平均为逐状态中位数的平均；没有将不同F/horizon口径混写。
旧第一版profile保留，当前使用带calendar_optimized后缀结果；第一版内部profile
曾在tracemalloc下采集，因此不用其内部比例解释正常运行时间。

## 原算法瓶颈（exclusive cProfile，不重复累加嵌套耗时）

8 flow、6机会、两尝试的分类如下。cProfile会放大时长，不能把其秒数直接解释
为原321ms的组成；比例说明相同工作负载的热点。完整函数/调用数在complexity.json。

|分类|独占时间比例|
|---|---|
|runtime_other|15.55%|
|exact_rational_arithmetic|27.84%|
|H_retry_scanning|34.14%|
|candidate_enumeration|0.93%|
|terminal_service_time_integral|0.83%|
|TB_rollout_state_control|1.48%|
|vector_assembly|2.27%|
|state_calendar_setup|0.01%|
|CQF_queries|16.94%|

H的maximum扫描、重复CQF查询、重复Fraction创建与gcd是主要热点。
retry路径判断包含在H扫描；TB状态构造与后续策略迭代另计。
Python builtins/pdu/calendar生成等未强行归到子树，保留runtime_other。
不存在声称精确分离所有Python开销的完美成本模型。

## 无损改进

1. 公开UL日历从当前周期生成；ID、资源和时刻与从零生成后过滤完全相同。
   此问题在长绝对运行时间尤其明显。727状态因果输入也完全相同。
2. 每个日历机会的CQF交付、下一次retry ready及payload容量一次计算。
3. 缓存H(k,packet,attempt,ready,acked)，不再反复完整扫描相同HARQ条件。
4. 保留原follow/forced状态缓存，不宣称本来不存在的相同子树命中。
5. p=r/q时，每层用整数概率分子，idle乘q，终端统一除q^depth。
   这是精确有理数运算重排，没有Monte Carlo或float代替teacher。
6. 所有H_skip=0的终端边界可单独用两分支解析服务及时间积分。

没有实施经验branch剪枝、候选合并、修改续策略或忽略失败分支。
最重状态仍有1070 branches/1071 nodes；缓存和数值重排并没有消除指数扩展。

|F|机会深度|旧精确O ms|优化精确O ms|加速|branches|
|---|---|---|---|---|---|
|2|2|1.010|0.317|3.18×|14|
|2|4|2.049|0.474|4.32×|44|
|2|6|2.118|0.589|3.60×|48|
|4|2|2.883|0.471|6.12×|26|
|4|4|11.299|0.953|11.85×|134|
|4|6|28.767|2.785|10.33×|476|
|6|2|5.797|0.738|7.86×|38|
|6|4|26.625|1.657|16.06×|194|
|6|6|168.275|9.838|17.11×|818|
|8|2|18.285|1.704|10.73×|50|
|8|4|92.215|4.227|21.82×|254|
|8|6|348.257|14.413|24.16×|1070|

## 完整开发接口与优化exact强基线

包括H/features、解析边界、bounds、graph、模型、residual local推演及fallback。
不是单独forward与完整exact的错位比较。两模型各自配对重新计时。

|模型|旧exact均值ms|优化exact均值ms|完整hybrid均值ms|相对优化exact节省|
|---|---|---|---|---|
|full|0.9172|0.6077|0.7985|-31.39%|
|residual|0.8948|0.5925|0.9289|-56.78%|

hybrid未达到原20%门槛。新精确算法在大状态上明显加速，但4机会8-flow仍毫秒级，
不能宣称真实RAN实时部署。C-O2是计算方法证据，不是policy训练许可。
