# Stage 8C-4F 执行索引

1. 入口历史状态：Stage8C4E review；G1～G7=true，G8=false。
2. 训练前门槛：[STAGE8C4F_PROTOCOL.md](STAGE8C4F_PROTOCOL.md)。
3. 结果与边界：[STAGE8C4F_APPROXIMATION_AND_RESOLUTION.md](STAGE8C4F_APPROXIMATION_AND_RESOLUTION.md)。
4. 前瞻合同：`configs/STAGE8C4F_PROSPECTIVE_DEV_V2_FINAL.json`；未生成/未训练。
5. 原始证据：`artifacts/stage8c4f/`：
   - entry/supervised_entry/pre_fit_serialization_repair：保护、登记与工程修复；
   - dataset/comparison/models：180+464+64因果样本、99组拟合与完整分组指标；
   - mechanism/externality_audit/analytic_corner_audit/conflict_set_audit：反例、解析角落与完整冲突union；
   - timing/label_free_timing/scaling/candidate_scaling：无label推理时延、flow/horizon/attempt/候选扩展；
   - resolution/prospective_v2_*：旧分辨率与新的配置版本历史；
   - tests_initial/tests：首次测试工程问题与209项最终回归；
   - review/evidence_manifest：正式4F判断与文件hash。

运行范围：supervised approximation ONLY，无PPO/正式policy更新，无认证集语义访问。
本轮研究已完成；C-O next-policy gate = No-Go；G8=false。
下一步只可继续离线机会结构/保序验证，不进入Stage8C-5或held-out。
历史总索引与凭证不改写，此文件为独立后继执行记录。
