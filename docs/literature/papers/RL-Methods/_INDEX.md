# RL-Methods/ 索引

本目录收录**通用强化学习安全、字典序多目标、信用分配与训练—部署解耦**文献，不绑定 5G/6G/TSN 具体场景。用途是给本项目的“安全约束、虚拟队列、信用分配、训练—部署分离”提供 prior-art 与方法对照，避免把通用 RL 机制误称为领域首创。

| 文件 | 题录/主题 | 与本项目的关系 |
|---|---|---|
| `2018_Alshiekh_Safe_RL_via_Shielding.pdf` | Alshiekh et al., "Safe Reinforcement Learning via Shielding", AAAI 2018 | 用 shield 在训练/执行期拦截违规动作；**安全机制先例**，但不是队列级约束 |
| `2025_Cai_Guardian_Decoupling_Exploration_Safety.pdf` | Cai, Zhang, Yang, Wang, "Guardian: Decoupling Exploration from Safety in Reinforcement Learning", arXiv 2510.22859 | 把探索策略与安全执行解耦；**训练—部署解耦先例** |
| `2026_Provably_Safe_Offline_to_Online_RL_Decoupling.pdf` | Cai, Zhang, Wang, "Provably Safe Offline-to-Online RL: Decoupling Learning from Data-Driven Safety Enforcement", ACL 2026 | RLPD-GX：learner + projection guardian；给出 guarded Bellman operator 收敛论证；**可证安全 + 解耦的强先例**。注意：与上一行 Guardian 摘要几乎相同，是同一工作的 arXiv/ACL 版本，不应当作两项独立 prior art |
| `2026_Yang_LexiSafe_Offline_Safe_RL.pdf` | Yang, Jiang, Koirala, Liu, Fleming, Sarkar, "LexiSafe: Offline Safe Reinforcement Learning with Lexicographic Safety-Reward Hierarchy", arXiv 2602.17312 | 字典序安全约束下的离线安全 RL；**Lex-BBF 的直接近邻** |
| `2022_Skalse_Lexicographic_Multi_Objective_RL.pdf` | Skalse et al., "Lexicographic Multi-Objective Reinforcement Learning", arXiv 2212.13769 | 字典序多目标 RL 的形式化与算法；**Lex-BBF 的概念来源之一** |
| `2020_Giuseppi_Chance_Constrained_Lexicographic_DRL.pdf` | Giuseppi et al., "Chance-Constrained Control with Lexicographic Deep Reinforcement Learning", arXiv 2010.09468 | 机会约束 + 字典序 DRL；**安全约束排序先例** |
| `2021_Model_Free_Learning_Safe_Yet_Effective_Controllers.pdf` | "Model-Free Learning of Safe yet Effective Controllers", arXiv 2103.14600 | 无模型地学习“安全且有效”的控制器；**安全—性能权衡先例** |
| `2026_Xie_ACPO_Asymmetric_Credit_Policy_Optimization.pdf` | Xie, You, Li, Gong, Chen, Cheng, Jiang, Zheng, Liu, Chen, Mu, "ACPO: Asymmetric Credit Policy Optimization via Mode-Local Entropy Surrogate", arXiv 2607.03126 | 非对称信用分配；**AsymCredit 的通用 RL 先例**，但非 5G-TSN 领域信用设计 |

## 使用边界

- 这些论文证明“安全 RL”“字典序约束”“训练—部署解耦”“非对称信用”在通用 RL 中已有成熟先例。
- 本项目可以主张的是：在 **6G-TSN 上行混合流** 中如何把这些机制组合成可执行、可盲测、可解释的调度器；不能主张这些组件本身是首次提出。
- 引用时优先引原始方法论文，不用二手综述替代。