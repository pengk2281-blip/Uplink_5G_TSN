# End-to-end Flow Scheduling Optimization for Industrial 5G and TSN Integrated Networks

- 作者：Houling Liu, Mingyan Li, Fuqiang Gu, Qihao Li, Weiting Zhang, Songtao Guo
- 会议：GLOBECOM 2024 - 2024 IEEE Global Communications Conference
- 时间/地点：2024-12-08 至 2024-12-12，南非开普敦
- DOI：10.1109/GLOBECOM52923.2024.10901200
- IEEE Xplore：https://xplorestaging.ieee.org/document/10901200
- 全文状态：**未取得 PDF**；IEEE Xplore 仅可读摘要，全文需订阅或机构权限。

## 摘要（按 IEEE 摘要页整理）

The integration of 5G and TSN is a promising approach for deterministic forwarding with extremely low latency and high flexibility in IIoT. Because the protocol stacks differ, the 5G system normally acts as a logical bridge for TSN, performing hold-and-forward at base stations. This paper proposes GF-CQF, an architecture combining 5G grant-free access with TSN cyclic queuing and forwarding, and formulates distributed flow scheduling under GF-CQF. To handle 5G channel uncertainty, it proposes FDRS, a feature-aware decentralized real-time scheduling policy based on multi-agent reinforcement learning. Each base-station agent adaptively allocates TSN injection slots according to dynamic 5G transmission performance and TSN resource state to avoid TSN queue overflow and satisfy flow delay constraints. Simulations report superior scheduling under limited TSN queue resources.

## 与本项目的关系

- 直接先例：5G-TSN 端到端混合流调度、TSN 注入时隙分配、MARL 处理 5G 信道不确定性。
- 对本项目的威胁：如果本项目只讲“上行混合流 + MARL 分配无线/TSN 资源”，很容易被视为 GF-CQF/FDRS 的同类工作；需要把差异落在虚拟队列、安全约束、信用分配或可证伪的盲测上。
- 注意：GLOBECOM 是 IEEE 旗舰会议，但本文是会议论文，不是期刊长文。