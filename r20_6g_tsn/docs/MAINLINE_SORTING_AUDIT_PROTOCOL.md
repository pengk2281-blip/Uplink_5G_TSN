# 原VQ引导PPO封存结果的排序损害定位协议

2026-10-08。执行已接受下一步方案的第一项与后续缺口判定。研究对象仍是原6G-TSN、Z/Y-H-O、teacher指导PPO及BC/B6对照。为posthoc诊断；旧18边界汇总已知，不伪称未知结果的正向预注册。

## 固定范围

18个B4/B5/B6×seed42/7/19×checkpoint0/3单元，每个全7680条原teacher状态，共138240条。仅读取既有前后logits，不重新forward、不求导、不计算O、不重放环境、不运行优化器、不保存checkpoint。使用原E6动作元数据、原E5已保存精确债务及ΔX/ΔU、原E2全部74条特征对称记录。

原teacher_data.pt只含普通数值与容器，使用拒绝class及persistent ID的反序列化读取；不导入torch或Learner。将全部原features/mask/target/weight逐行与E6 input_hash绑定，再核对18份封存张量。精确债务和O分解直接来自原封存，不从变换特征反推。flow顺序按原公开observer的flow ID排序，并与原E2记录交叉核对。

## 指标与分层

- 原最大logit选择，精确平局按deadline/packet ID；不使用动作平局容忍。
- 单标签及G标量最优集合分别核对。G-regret、增加量、逐flow的ZΔX与−YΔU/T²分解使用Fraction精确计算，分解总和必须等于regret。
- 记录原/后动作、零→正/正→零、原`1/20`高regret进入/退出；H/mask/last/retry/dominance违规分别统计。
- CE使用稳定的masked logsumexp，报告原teacher概率、teacher严格领先候选数、精确logit平局数及teacher对后选择的margin。指导改善与部署argmax分开。
- 对CE变化保留浮点原值及raw方向；工程容忍内另记numerically_unresolved，不把它当作改善或下降证明。工程容忍不应用于动作、G、teacher最优集合或科学成功门槛。
- 原配置、单/多合法、原critical/region、last/retry、teacher多最优、行为转移、CE可辨识方向及flow选择分层；全量保留，无结果筛选。均值、分母及CE改善/恶化贡献总和同时报告；空组为N/A。
- 每行关联原features、公开动作/合同、精确债务和O向量；不加载接收器未来真值、失败磁带或认证数据。旧记录可能重复，不作为独立统计样本。

## 复核及停止

执行与复核分别600秒上限，一次尝试，不追加模型、seed、探针或数据。输入不一致、非有限合法logit、非法选择、计数不一致或超时停止并登记失败。新增目录独立写入，旧凭证不改。

独立复核从原teacher记录、metadata、scores和logits重新计算所有选择、G及逐flow分解、概率、CE、转移与分层；不直接采信执行汇总。数值复算沿用abs1e-10/rel1e-8；离散动作和精确结构值须完全一致。全部18个旧行为汇总必须复现。合成边界检查包括idle、精确平局、teacher多最优、单候选、合法性、CE下降但排序恶化、regret不变的动作改变及精确债务项。

## 后续决定

完成后区分：合法性失败、teacher等价标签、H合法域内G排序、平均拟合聚合以及已有moment。单独回答已证明的局部机制、未证明的全程/闭环因果和是否存在足够依据的唯一修复；不由诊断直接认证收益。

若局部目标—动作失配已能严格确认，不为再次确认这一事实重放2160更新。若要归因完整训练失败，则完整原协议观测仍是必要缺口；该适配层尚未实现，训练停止锁保持。新loss/权重/初始化/mask/优化器改变不因本诊断而获得许可。旧E2标签反例、E5-A1 No-Go、4N历史绑定例外及所有收益false保持。

输出：逐状态输入索引与138240行定位、18单元分层汇总、独立复核、可修复性决定和来源清单。原G8=false，限缩结项G8_claims_closure=true；不创建V3、不进入正式8C-5。
