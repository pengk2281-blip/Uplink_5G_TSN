# Deep Reinforcement Learning-Based Deterministic Routing and Scheduling for Mixed-Criticality Flows

- 作者：Hao Yu, Tarik Taleb, Jiawei Zhang
- 期刊：IEEE Transactions on Industrial Informatics, Vol. 19, No. 8, pp. 8806-8816, Aug. 2023
- DOI：10.1109/TII.2022.3222314
- 出版时间：2022-11-15（在线）
- 许可：CC BY 4.0（Open Access）
- 机构仓库：https://oulurepo.oulu.fi/handle/10024/45985
- 全文状态：**本轮未取得 PDF**；Oulu 仓库 PDF 链接返回 403，IEEE 直链返回 HTML/502。题录与摘要已保存，后续可用机构网络或浏览器重试。

## 摘要（按 IEEE 摘要页整理）

Deterministic networking has drawn attention for deterministic flow scheduling. This article incorporates deep reinforcement learning into cycle specified queuing and forwarding and proposes Deep-DFS, a DRL-based deterministic flow scheduler for the deterministic flow routing and scheduling problem. It introduces delay-aware network representations, action masking and a criticality-aware reward function to make Deep-DFS more scalable and efficient. Simulations report that Deep-DFS schedules more flows than heuristic- and AI-based benchmarks.

## 与本项目的关系

- 直接先例：混合关键流 + 确定性路由/调度 + DRL；与本项目的“critical/non-critical 混合流”高度重叠。
- 对本项目的威胁：如果只做“混合关键流 + DRL 调度”，新颖性不足；需要把差异放在上行、虚拟队列、安全约束或跨域协同上。
- 注意：TII 是工业信息领域顶刊（中科院一区 Top），这篇是强 prior art，引用时不能漏。