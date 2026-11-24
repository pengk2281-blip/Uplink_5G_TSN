# Stage 8C-Final-RL：最后一次条件性必要性审查协议

2026-10-07。G1～G7=true，G8=false。仅审查N1规模性、N2跨配置、N3长期状态依赖协调；不进行策略更新。4N最终checkpoint6、三seed42/7/19、架构/特征/奖励/H/O/VQ/内核全部冻结。此轮由用户明确授权，补充有限诊断，不撤销任何历史No-Go，也不创建V3。

## 证据层级

L1：当前模型存在动作依赖转移、延迟反馈和长期债务，因此RL是合理候选；公开状态并非被证明为充分Markov状态，高维不自动构成必要性。
L2：学习统一状态—动作映射有研究合理性；只有系统性能和成本验收通过才能写部署收益。可研究价值不等于本轮学习已经成功。
L3：三条路线至少一条通过并排除规则/BC等效解释才支持条件性新增价值。
L4：不证明、不宣称绝对不可替代。有限扫描不可能证明某行为不存在统一解析表达式；本轮只审查已冻结规则与对照覆盖范围。

## N1规模性

扫描N=2/4/8，A比例1/4、1/2、3/4，A数为max(1,min(N−1,round(N·比例)))，去重后7点，不据结果删点。固定64个A周期（128ms）加完整FLUSH。原dev-normal A0/B0模板复制成不同flow/packet ID，协议、合同、周期、deadline、payload、相位和模板TB tape不变。复制产生相关TB outcomes，不能当独立无线样本。资源不随N增加，负载与规模混杂显式披露；不声称纯计算因果分解。

teacher与B1/B3/B4/B5各三冻结seed跑完整闭环。逐config/seed NI沿用4N五margin。超过8候选/16已知包或9动作槽位则报告不支持，不扩大O预算或网络。只测支持范围，不能外推大规模。

同teacher public states均匀选16个非空窗口，同等warmup、三次实测，teacher=observer刷新+exact O+rule，student=同一observer刷新+H/dominance/features/tensor/network/selection。另报纯forward；不能用纯forward代替部署时延。参数与输入结构固定；规则分支用冻结源AST条件/循环/条件表达式计数，配置常量逐项列出，不能称软件分支执行次数为人工复杂度。O nodes/branches单列。

N1通过要求：teacher随2→8流的平均计算时延至少2倍；B4所有点、seed满足NI；最大规模三个mix均达到mean speedup≥3、P95≥2；BC不能同等满足这些指标；冻结规则不能同等解决。固定网络参数量本身不构成优势。

## N2泛化

复用4N预注册：train normal/joint/stress，validation phase/availability/recovery，按完整配置划分，checkpoint6，不选择最好checkpoint。重算teacher/B1/B3/B4/B5 train/validation gap、配对差与NI；这些是已知结果的复核，不冒充新的前瞻泛化实验。

N2需规则真实需要重设计，B4无需人工调整且在至少两个validation配置对teacher和BC所有seed减少平均SLA excess≥0.001，其他指标满足NI。合同数值随配置变动属于输入，不算规则重设计。如果同一个F(Z,Y,H,O)原样跨六配置，按用户标准N2 No-Go。

## N3自然状态对与CRN

先在六development配置teacher轨迹普查，以当前已知packets相对generation/deadline/ready、attempt/ACK/pending、CQF相位、候选索引、H/legal及exact O的局部ΔX/ΔU（按flow位置规范化）为key。ID/绝对时间规范化；没有主动改债务。相同key但公开全局Z/Y/T向量L1差≥0.5形成候选。每配置按最早tick选前两个不同key；每key只取第一状态及第一个满足债务差的后续状态，选择不看teacher/student动作或未来回报。未找到足够对时记覆盖不足，不增预算或改变相似性。

每对两状态都来自真实历史，历史/未来traffic并非受控完全一致，所以不是“只有债务变化”的因果实验。每状态离线fork两个共同H-legal非idle动作，CRN0/1复用4H tape生成法，已开始attempt前缀固定，续策略统一冻结teacher至完整FLUSH。最大12对、96后缀；不访问held-out、不向policy泄漏未来。

稳定winner要求同一状态两个CRN对平均SLA excess同向差≥0.001，并在五指标NI内。两状态winner相反为switch。重复需每配置≥2对、至少2配置；switch若teacher已正确切换或BC已等效覆盖，不算RL新增必要性。候选通过后用公开normalized全局债务向量做leave-one-config-out nearest-centroid标签预测（≥80%，每fold双类且≥2配置）；这仅检验可预测性，不训练scheduler。无合格跨配置标签则N/A。有限两动作/固定续策略不能称全局最优行为，不能证明无法解析表达。

## Guidance Compression

在六teacher轨迹全部UL统计A_raw=候选+idle，A_H=H保护集合，A_dom=4N保守解析dominance后的集合，A_G=该集合内距最高结构score≤1/20的reasonable集合。Z/Y与O共同组成G，不伪造独立VQ删除层；集合嵌套严格检查。报总动作槽位、非空窗口多候选率、平均log2集合大小、region频率。每配置raw→reasonable动作槽位减少≥25%才写有限普查显著压缩（描述性规模，不作随机显著性）；DFR不等于ELR。沿用4H/I/J/K/L已经公布的DFR/ELR/FNT边界，不重新定义为RL学习区。

同一teacher公开状态上比较冻结B1/B3/B4/B5 action entropy、H非法概率、last-opportunity、O joint disagreement、债务敏感性。自然状态对比较policy是否响应债务；响应本身不是正确性或RL增量。4N训练违规直接引用真实探索统计，不用greedy eval零违规代替。

## 完整性和收尾

执行前entry保护4N当前字节及旧protected凭证，记录发现的旧manifest不一致。4N N2_tests在旧review生成之后再次写入，hash不一致；不得重写旧清单或宣称旧seal完全一致。当前通过测试内容和原review分开绑定，无法重构旧文件字节。新证据单独封存。门槛、场景、runner在执行前绑定；只允许明确披露的工程修复，不能改研究定义。

最终交付RL_PROBLEM_SUITABILITY、31项最终报告、三个创新点与摘要/结论措辞、三个route证据、测试与哈希manifest。所有route不通过时保持G8=false、不进入8C-5、不建V3；停止新增必要性理由和RL角色搜索。
