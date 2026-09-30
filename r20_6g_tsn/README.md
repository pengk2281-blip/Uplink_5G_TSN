# Rel-20 / Towards 6G-TSN独立工作目录

本目录用于在已固化的5G-TSN研究基础上开展迁移。当前完成的是差异梳理、来源登记及最小业务定义继承，尚未形成6G无线仿真器。

## 当前内容

- `inherited/flow_types.py`：原业务类型、期限和优先级定义；无numpy、torch或旧无线核心依赖。
- `inherited/provenance.json`：复制内容的原路径、提交、校验与继承边界。
- `configs/migration_profile.json`：候选研究场景、参数依据、尚未确定的无线参数及模型启动条件。
- `MIGRATION_R16_TO_R20.md`：每项假设的去留、原因、来源和代码影响。
- `docs/SOURCE_REGISTER.md`：本地标准全文提取和官方状态核查。
- `check_migration.py`：检查资料、独立性、定义及参数缺口；通过仅表示准备材料完整。

```powershell
python run.py migration
python -m unittest discover -s r20_6g_tsn/tests -v
python -m r20_6g_tsn.check_migration --strict-ready
```

最后一个命令在未解决无线参数及时间尺度定义前返回2，避免把准备状态误认为可训练状态。检查不加载复现核心、检查点或PPO。

## 下一步

先统一物理slot、无线调度间隔、CQF服务周期与事件时间戳，再确定上行资源与成功概率模型。此后分别提交无线模型改动、状态/动作映射和虚拟队列反馈试验，保持与迁移清单编号对应。现阶段不复制整个旧项目，不扩展到其他6G热点技术。
