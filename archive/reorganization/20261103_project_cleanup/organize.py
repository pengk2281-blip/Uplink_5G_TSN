"""Authorized navigation cleanup; frozen source and artifacts stay in place."""
from pathlib import Path
import json
import os
import re
import zipfile

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent


def historical_copy(name):
    with zipfile.ZipFile(OUT/'recovery_snapshot.zip') as z:raw=z.read(name)
    def rebase(m):
        target=m.group(2)
        if target.startswith(('#','/','<')) or re.match(r'^[A-Za-z][A-Za-z0-9+.-]*:',target):return m.group(0)
        path,sep,anchor=target.partition('#')
        if not path:return m.group(0)
        resolved=(ROOT/path).resolve()
        try:resolved.relative_to(ROOT)
        except ValueError:return m.group(0)
        return m.group(1)+os.path.relpath(resolved,OUT).replace('\\','/')+(sep+anchor if sep else '')+m.group(3)
    text=re.sub(r'(\[[^\]\n]*\]\()([^\)\n]+)(\))',rebase,raw.decode('utf-8-sig'))
    note=f'# 历史记录：{name}（截至2026-11-03整理前）\n\n本页只保存历史，原文中的“当前”“最新”“禁止/允许”等按记录当时解释，不代表当前状态或新增授权。当前入口见[根状态页](../../../ACTIVE_RESEARCH_STATE.md)。本阅读副本只增加说明并重定位相对链接；原始字节保存在同目录 recovery_snapshot.zip，哈希见 preservation_manifest.json。\n\n---\n\n'
    (OUT/(Path(name).stem+'.history.md')).write_text(note+text,encoding='utf-8')


DOCS={
'README.md':'''# 无线TSN调度研究

当前题目为《面向6G-TSN混合流的虚拟队列引导强化学习调度研究》。当前工作是K-J1显式时序与共同因果模型上的有限学习诊断；原论文复现和较早迁移阶段保留为独立历史。

## 从这里开始

1. [THESIS_GOALS.md](THESIS_GOALS.md)：唯一目标正文与决策边界，不替代实验协议。
2. [ACTIVE_RESEARCH_STATE.md](ACTIVE_RESEARCH_STATE.md)：当前任务、准确入口、实时凭证和下一步边界。
3. [无线核心地图](r20_6g_tsn/README.md)：场景、环境、菜单、学习器、VQ和测试的职责。
4. [CURRENT_DELIVERY.md](CURRENT_DELIVERY.md)：主要交付及历史入口。

`goals.md`仅是历史指针，旧正文哈希约束仍按所属冻结协议解释。

## 目录职责

| 目录 | 用途 |
|---|---|
| `r20_6g_tsn/research/` | 当前无线模块及冻结历史实验包；当前必读范围见核心地图 |
| `r20_6g_tsn/artifacts/` | 协议、执行脚本、冻结凭证与结果；含仍被依赖的文件，不能当缓存批量删除 |
| `r20_6g_tsn/configs/`、`model/`、`tests/` | 配置、公共组件与针对性验证；准确版本以冻结清单为准 |
| `r20_6g_tsn/docs/` | 当前协议说明和历史材料，不能仅凭文件名中的“当前”判断版本 |
| `reproduction/` | 原5G-TSN论文复现 |
| `extensions/legacy_5g/`、`artifacts/legacy_5g/` | 既有5G扩展及证据 |
| `rl_training/`、`baseline_training/` | 较早阶段实现，不是当前学习入口 |
| `docs/` | 开题材料、文献、报告与模板 |
| `archive/` | 历史材料、整理凭证与恢复说明 |
| `r20_6g_tsn/research_runtime/`、`tmp/` | 外部工具与来源材料；部分被历史代码引用，不能整体删除 |

## 命令的实际含义

| 命令 | 作用 |
|---|---|
| `python run.py --help` | 查看旧统一入口，不启动实验 |
| `python run.py reproduction --help` | 原论文复现入口 |
| `python run.py train ...` | 原论文复现训练，**不是当前K-J1训练** |
| `python run.py tests` | 根目录旧模型测试，**不是当前无线全套验证** |
| `python run.py migration` | 较早迁移记录检查，**不是当前训练准入结论** |

当前执行脚本及协议见状态页。阅读入口不构成重启已停止实验、追加训练或使用确认集的授权。

## 保存与整理

2026-11-03整理保持算法、数据隔离、判据和冻结输入原字节；历史状态移到明确的历史阅读页，实验目录保持原路径。恢复包、Git快照及归档边界见[整理记录](archive/reorganization/20261103_project_cleanup/README.md)。

所有结果须按所属模型和协议解释；现有研究不是完整3GPP一致性认证或真实工业部署验证。
''',
'r20_6g_tsn/README.md':'''# 当前无线研究入口与核心地图

更新：2026-11-03。当前已有显式应用/组包时序、协议驱动新传/重传、共同因果接口、完整端到端结算和有限PPO诊断。这是在明确理想条件下的研究模型，不是完整3GPP协议栈或工业校准模型。

任务状态只从[根状态页](../ACTIVE_RESEARCH_STATE.md)进入；目标见[THESIS_GOALS.md](../THESIS_GOALS.md)，交付见[CURRENT_DELIVERY.md](../CURRENT_DELIVERY.md)。

## 当前执行入口

- [冻结协议](artifacts/kj1_scenario_learning_efficiency_v2_1_20261103/diagnostic_protocol.json)：身份、数据隔离、8训练/6评价、判据和预算。
- [冻结清单](artifacts/kj1_scenario_learning_efficiency_v2_1_20261103/freeze_manifest.json)：413项准确输入，其中35个为research模块。
- [诊断执行脚本](artifacts/kj1_scenario_learning_efficiency_v2_1_20261103/diagnostic.py)与[监督脚本](artifacts/kj1_scenario_learning_efficiency_v2_1_20261103/supervise.py)：既有受控入口，不自动重启。
- [执行说明](artifacts/kj1_scenario_learning_efficiency_run_v2_1_20261103/README.md)与[实时进度](artifacts/kj1_scenario_learning_efficiency_run_v2_1_20261103/run/progress.json)：最终结果以该目录生成的run/FINAL_REVIEW.json为准。

## 按职责阅读代码

| 职责 | 先读文件 |
|---|---|
| 业务、应用可用/组包与端点合同 | [scenario_contract_v2](research/standard_nr_kj1_scenario_contract_v2.py)、[causal_contract_v1](research/standard_nr_kj1_causal_contract_v1.py) |
| HARQ与无线时序 | [explicit_timing_v3](research/standard_nr_kj1_explicit_timing_v3.py)，它仍依赖V2/V1，不能按版本号删除前身 |
| 共同公开状态、规则与完整交付 | [scenario_common_e1](research/kj1_scenario_common_e1_v1.py) |
| 动作、24维特征与学习桥接 | [learning_bridge](research/kj1_scenario_learning_bridge_v1.py) |
| 等价菜单计算与SR索引 | [efficiency_v2](research/kj1_scenario_learning_efficiency_v2.py)，经V1接入桥接 |
| 候选概率与PPO | [shared_distribution](research/standard_nr_kj1_shared_distribution_v1.py)、[shared_ppo](research/standard_nr_kj1_shared_ppo_v1.py)、[网络](research/standard_nr_kj1_rl_learner_v1.py) |
| 公开承载服务债务VQ | [persistent_service_vq](research/kj1_persistent_service_vq_v1.py) |

本表是阅读地图，不是可裁剪依赖清单。完整依赖和证据以冻结清单为准，其余历史模块暂未逐一认定可删除。

## 必读证据与验证

- [学习语义及适用范围](docs/KJ1_CURRENT_LEARNING_SEMANTICS_REVIEW_20261103.md)
- [共同非学习比较](docs/KJ1_SCENARIO_COMMON_E1_V1_20261102.md)
- [效率优化与等价性](docs/KJ1_SCENARIO_LEARNING_EFFICIENCY_V2_20261103.md)
- [桥接测试](tests/test_kj1_scenario_learning_bridge_v1.py)、[语义回归](tests/test_kj1_current_learning_semantics_v1.py)、[效率V2测试](tests/test_kj1_scenario_learning_efficiency_v2.py)

测试通过不等于业务收益成立。当前理想接收、已报告需求动作域的结论不能外推到完整无线恢复问题。

## 历史材料

[旧迁移索引](docs/DOCS_EXECUTION_INDEX.md)、[旧阶段进度](docs/MIGRATION_PROGRESS.md)、[迁移准备清单](MIGRATION_R16_TO_R20.md)保留原位原文。它们的“当前”“唯一主线”和G阶段状态只对当时版本有效，不覆盖根状态页绑定的新协议。

[来源登记](docs/SOURCE_REGISTER.md)及[原始评估资料](docs/assessment_20260930/README.md)仍按所属冻结版本使用。旧migration检查不替代当前学习准入或结果判定。
''',
'ACTIVE_RESEARCH_STATE.md':'''# 当前研究状态

更新：2026-11-03 10:04（北京时间）。本页仅保留当前任务；之后的状态优先读取下列实时凭证。目标与授权边界见[THESIS_GOALS.md](THESIS_GOALS.md)。

## 当前任务

科学身份：`KJ1_SCENARIO_VQ_PPO_DIAGNOSTIC_V1`。执行后继为效率V2入口修正版，模型、信息权限、数据隔离、主要终点、LAST和预算保持原登记。

**最近核验：任务未结束。** 8个训练回合已完成，共14116次优化器更新；2个规则评价回合及无VQ相位0评价已保存，正在执行无VQ相位1920评价。心跳和仿真进度持续推进，尚无最终结算。部分评价不能认定算法收益。

- [实时进度](r20_6g_tsn/artifacts/kj1_scenario_learning_efficiency_run_v2_1_20261103/run/progress.json)
- [监督心跳](r20_6g_tsn/artifacts/kj1_scenario_learning_efficiency_run_v2_1_20261103/supervisor_progress.json)
- [执行说明](r20_6g_tsn/artifacts/kj1_scenario_learning_efficiency_run_v2_1_20261103/README.md)
- [冻结协议](r20_6g_tsn/artifacts/kj1_scenario_learning_efficiency_v2_1_20261103/diagnostic_protocol.json)与[413项冻结输入](r20_6g_tsn/artifacts/kj1_scenario_learning_efficiency_v2_1_20261103/freeze_manifest.json)
- 执行目录：`r20_6g_tsn/artifacts/kj1_scenario_learning_efficiency_run_v2_1_20261103/`。结束凭证为该目录的`run/FINAL_REVIEW.json`及监督退出记录；不存在时不能宣称正常结束。

## 已完成与待判断

- 菜单/环境等价优化与实际前缀核验通过。原两倍余量成本公式投影6522.23秒，小于7200秒累计帽；仅表示成本准入。
- 使用显式应用/组包、缓冲/NDI实际语义和公共FIFO预测；只在理想接收、已报告需求的新授权子域诊断。
- 计划共8训练、6评价；11500消息分母、逐类结算、7200秒累计帽、120秒结算余量保持。无自动重启、追加预算或解封确认集。
- 完整评价后按原协议检查VQ相对DEADLINE的两相位增益、周期保护及相对无VQ关系；通过也至多是继续开发的E1信号。

## 本轮整理与历史

当前入口与历史记录分离，算法和冻结证据原位保留。源码、文档及当前冻结输入已建立逐文件验证的本地恢复包；Git保全和归档边界见[整理说明](archive/reorganization/20261103_project_cleanup/README.md)。本轮不启动科研实验、不改变研究判据。

- [当前核心地图](r20_6g_tsn/README.md)
- [主要交付与历史索引](CURRENT_DELIVERY.md)
- [整理前完整状态历史](archive/reorganization/20261103_project_cleanup/ACTIVE_RESEARCH_STATE.history.md)

旧停止、失败费用和未知尾部按所属协议保留；历史措辞不自动覆盖当前已授权任务。
''',
'CURRENT_DELIVERY.md':'''# 主要交付与历史索引

更新：2026-11-03。当前状态见[ACTIVE_RESEARCH_STATE.md](ACTIVE_RESEARCH_STATE.md)，目标见[THESIS_GOALS.md](THESIS_GOALS.md)。本页不重复维护逐次运行流水。

## 当前模型的直接证据

| 交付 | 证据与边界 |
|---|---|
| 显式时序、协议HARQ与学习适配 | [语义复核](r20_6g_tsn/docs/KJ1_CURRENT_LEARNING_SEMANTICS_REVIEW_20261103.md)；技术正确性不等于收益 |
| 共同非学习完整比较 | [共同执行报告](r20_6g_tsn/docs/KJ1_SCENARIO_COMMON_E1_V1_20261102.md)；理想条件、两相位、完整端点，不是部署认证 |
| 菜单和环境等价优化 | [效率V2报告](r20_6g_tsn/docs/KJ1_SCENARIO_LEARNING_EFFICIENCY_V2_20261103.md)及[开训凭证](r20_6g_tsn/artifacts/kj1_scenario_learning_efficiency_run_v2_1_20261103/TRAINING_STARTED.json) |
| 新学习诊断 | [执行目录](r20_6g_tsn/artifacts/kj1_scenario_learning_efficiency_run_v2_1_20261103/README.md)；待完整评价结算，实时状态见根状态页所列凭证 |

## 旧模型结果与历史

- [旧BC校准成对包最终结果](r20_6g_tsn/artifacts/kj1_bc_calibrated_pair_v1_20261102/FINAL_REVIEW.json)：旧模型完整交付BC3137、无VQ3229、有VQ3276、规则4517；只作该版本历史描述，不当作当前成绩或跨版本因果增益。
- [完整交付历史](archive/reorganization/20261103_project_cleanup/CURRENT_DELIVERY.history.md)：保留旧停止、授权、费用、结算及证据路径。
- [完整状态历史](archive/reorganization/20261103_project_cleanup/ACTIVE_RESEARCH_STATE.history.md)：保留模型修订和学习准备过程。
- [早期迁移索引](r20_6g_tsn/docs/DOCS_EXECUTION_INDEX.md)：历史G阶段口径，不能替代当前协议。
- [整理与恢复说明](archive/reorganization/20261103_project_cleanup/README.md)：原始文件字节、阅读副本及Git保全边界。

旧实验不因归档而重新获得运行权限；源、模型、动作和评价改变后的结果不得直接比较为算法提升。
'''
}


def main():
    for name in ('ACTIVE_RESEARCH_STATE.md','CURRENT_DELIVERY.md'):historical_copy(name)
    for name,text in DOCS.items():(ROOT/name).write_text(text,encoding='utf-8')
    (ROOT/'.gitattributes').write_text('# Preserve scientific source/evidence bytes across Windows checkouts.\n# Text remains diffable; disable automatic CRLF/LF conversion.\n* -text\n',encoding='utf-8')
    ignore=ROOT/'.gitignore'
    text=ignore.read_text(encoding='utf-8').replace('# Regenerable products; existing tracked research evidence stays tracked.', '# Large products are stored separately; ignored does NOT mean disposable.\n# Checkpoints/traces/logs may be scientific evidence. Preserve recovery copies.\n# Existing tracked research evidence stays tracked.')
    text+='\n# Verified local recovery package and temporary snapshot index.\narchive/reorganization/20261103_project_cleanup/recovery_snapshot.zip\narchive/reorganization/20261103_project_cleanup/snapshot.index*\narchive/reorganization/20261103_project_cleanup/git_paths.nul\n'
    ignore.write_text(text,encoding='utf-8')
    summary={'method':'Logical archival only; no scientific artifact/source/runtime directory moved or deleted.','groups':[]}
    for directory in sorted((ROOT/'r20_6g_tsn/artifacts').iterdir()):
        if not directory.is_dir():continue
        count=size=0
        for current,dirs,names in os.walk(directory):
            for name in names:
                try:s=(Path(current)/name).stat().st_size
                except OSError:continue
                count+=1;size+=s
        role='historical_or_unclassified__retain_in_place'
        if directory.name=='kj1_scenario_learning_efficiency_run_v2_1_20261103':role='current_run__do_not_move'
        elif directory.name=='kj1_scenario_learning_efficiency_v2_1_20261103':role='current_prepared_entry__frozen'
        summary['groups'].append({'path':directory.relative_to(ROOT).as_posix(),'files':count,'bytes':size,'role':role})
    (OUT/'artifact_catalog.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print('Navigation, historical reading copies and metadata-only artifact catalog written.')


if __name__=='__main__':main()
