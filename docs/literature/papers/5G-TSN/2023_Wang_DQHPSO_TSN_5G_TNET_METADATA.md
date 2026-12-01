# Reinforcement Learning-Based Particle Swarm Optimization for End-to-End Traffic Scheduling in TSN-5G Networks

- 作者：Xiaolong Wang, Haipeng Yao, Tianle Mai, Song Guo, Yunjie Liu
- 期刊：IEEE/ACM Transactions on Networking, Vol. 31, No. 6, pp. 3254-3268, Dec. 2023
- DOI：10.1109/TNET.2023.3276363
- ACM DL：https://dl.acm.org/doi/10.1109/TNET.2023.3276363
- IEEE Xplore：https://xplorestaging.ieee.org/document/10136614
- 全文状态：**未取得 PDF**；ACM DL / IEEE Xplore 均需订阅或机构权限。

## 摘要（按 ACM/IEEE 摘要页整理）

The paper proposes an integrated TSN and 5G industrial network architecture in which the 5G system acts as a logical TSN-capable bridge, and designs DQHPSO, a Double Q-learning based hierarchical particle swarm optimization algorithm, for end-to-end traffic scheduling in TSN-5G networks. DQHPSO uses a level-based population structure and Double Q-learning to adjust the number of levels, aiming to escape local optima and improve search efficiency. Simulations report a higher scheduling success ratio for time-triggered flows than benchmark algorithms.

## 与本项目的关系

- 直接先例：TSN-5G 端到端流量调度 + RL 辅助搜索；不是纯 DRL，但属于同一问题族。
- 对本项目的威胁：不能把“用 RL 解决 TSN-5G 端到端调度”当作新问题；创新必须在约束建模、在线决策结构或验证协议上。
- 注意：TNET 是通信网络方向的高水平期刊，本文是强 prior art。