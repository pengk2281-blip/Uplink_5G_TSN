# Optimized Exact-O正式冻结合同（8C-4H）

正式选择C-O2；C-O1监督Full/Residual/graph/fallback停止主线优化，保留负结果。
优化仅作为方法计算支撑，不作为课题主要创新或真实RAN实时合规证据。

## 输入与权限

输入为不可变Observation、Context、公开ModelConfig及冻结stage8c3c设置。
仅已生成packet、当前ready/ACK与已释放feedback、公开UL日历、已知deadline/
CQF规则、已释放receiver状态。Z/Y不决定O坐标，仅在O之后形成guidance。
pending packet不猜结果，time安全mask保留。禁止trace/未来TB、arrival、report/DP Q。

## 输出和scope

OpportunityView：action_ids(root候选+idle)、legal_mask、flow_ids、Fraction
X/U/delta_X/delta_U、H、time_masks、depth、pending IDs及诊断nodes/branches/time。
四UL机会；H可看同一公开完整合法日历但<=128；最多8候选、16已知active、10000
rollout nodes。超预算/未知scope明确拒绝，禁止静默截断。六机会仅诊断，不作正式接口。
外部background/gateway竞争及反馈/CQF重叠不在冻结scope，仍明确拒绝。

## 续策略与时序

根动作固定，后续使用原H-protected EDF，deadline后packet ID定tie。
H last-success优先、last-retry-reserve其次，其余保留packet+idle。
成功合法性是optimistic CQF交付<=deadline；retry按end+decode+feedback+preparation。
CQF采用严格下一gate，U按相同已知deadline/及时恢复事件排序和end积分。
time缺失是mask，不是假称Class B物理不可用为0。

## 精确算术与cache

p=r/q公开iid概率，整数分子按每层q统一尺度，最终Fraction除q^depth；
idle也乘q。不用float概率、Monte Carlo、经验branch pruning。
CQF/ready/PDU常量表和H缓存仅在本次calculate内部；follow/forced/terminal缓存
以当前state和k为键，不跨observation保留隐含真实状态。公开日历从当前周期开始，
与原从0生成后过滤同ID/资源/时刻。缓存miss不改变控制/物理结果。

## 冻结绑定和证据

原reference与Stage8C4G exact.py原文件保持哈希。新optimized_opportunity模块
只绑定此实现和上述官方limits，后续RL不得改O以追求结果。
冻结源哈希记录在artifacts/stage8c4h/optimized_O_freeze.json。
前轮727状态及24扩展配置完全一致，本轮V2首批在线实际状态另作一致性抽查。

此前同CPU计时：180开发状态平均0.608ms；8流/4机会4.23ms；8流/6机会14.41ms。
这些是离线计算支撑；V2真实collection占比另测，不声称实时部署。

V2显式使用原冻结FINAL合同；其中旧Ohat先决条件由本轮用户明确选择C-O2的
授权覆盖，原JSON不回写。本轮仍不训练policy、不访问held-out。
