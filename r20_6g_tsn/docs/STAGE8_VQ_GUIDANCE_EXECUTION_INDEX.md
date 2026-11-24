# 阶段8本轮完成索引

G1～G7=true；G8=false。本轮技术验证完成。原DOCS_EXECUTION_INDEX、MIGRATION_PROGRESS及上一轮完成索引为已冻结历史，本文件登记后续证据，不重写历史。

- [结果与研究判断](STAGE8_VQ_GUIDANCE_RESULTS.md)
- [训练前合同](STAGE8_VQ_GUIDANCE_CONTRACT.md)
- [来源审查](STAGE8_VQ_GUIDANCE_SOURCE_AUDIT.md)
- artifacts/stage8_vq_guidance/review.json：正式本轮技术凭证，G8=false
- precommit.json / counterfactuals.json / go_tests.json：训练前Go与31项测试
- training/：18个last checkpoint、seed/config/hash/log绑定
- evaluation/：104case×18policy=1872主回放；36次加载一致性核查
- analysis.json / supplementary.json / policy_probes.json：主终点、描述性指标、反事实
- clock_audit.json：离线逐transition时钟和实际drift界独立核查
- ordinary_tests.txt / formal_tests.txt / regression.json：两套478项回归
- completion_manifest.json：结果/来源/凭证/日志哈希链

重放入口：python -m r20_6g_tsn.experiments.stage8_vq_guidance evaluate；重验：python -m r20_6g_tsn.verification.validate_stage8_vq_guidance。train为一次性入口，已启动标记禁止再次追加。
正式83场景、旧checkpoint及题目不变；没有shadow、后续阶段或新的系数搜索。研究停止条件按预登记合同执行。
