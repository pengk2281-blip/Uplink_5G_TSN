# Tools Directory Index & Architecture Guide (工具脚本索引与架构说明)

> **导读说明**：
> 本目录包含了项目在**原论文逆向复现（R0~R150）**、**机制提出与门禁验证（R170~R193）** 以及 **Q1 顶刊理论加固** 全过程中积累的脚本。
> 为保持历史门禁与自动化测试脚本的绝对兼容性，脚本物理路径保持原样，在此提供清晰的**功能四级分类导航**：

---

## 一、 顶刊核心生产与论文生成工具 (Core Production & Gates)
*写论文、复跑门禁与复现核心图表首选以下工具：*

1. **erify_manuscript_numbers.py**
   - **作用**：论文数据 G0 级最强门禁脚本。自动对齐权威日志 JSON 与论文草稿正文，逐位核验 443 项数值 Token（必须为 0 diffs PASS）。
2. **q1_analytical_numerical_validation.py**
   - **作用**：面向 IEEE JSAC/TWC/TII 的 Q1 五大理论支柱验证探针（含闭式碰撞推导、SNC 尾部时延界、瑞利衰落+PCE 复合信道、零信令 Pareto 优化）。数据落盘至 logs/q1_analytical_numerical_validation.json。
3. **paper_d13_figures.py & paper_d13_fig_main_result.py**
   - **作用**：生成论文核心主结果图（Fig. 12、Fig. 13、Fig. 14），产出至 igures/paper_d13/。
4. **paper_fedf_fig15.py**
   - **作用**：生成论文 Fig. 15（f-EDF 桥接两层修复瀑布图与容量证书图）。
5. **
epro_time_table.py**
   - **作用**：统计并生成全证据链各阶段机器复现耗时附录表（logs/repro_time_table.md）。

---

## 二、 核心机制正交门禁测试脚本 (Mechanism & Protocol Gates)
*用于回归验证各个核心机制的边界鲁棒性（R170~R193）：*

- **到达均衡机制族 (ABP / DBP)**：
  - perturb_arrival_balance_gate.py: 300 子帧到达均衡主门禁
  - perturb_arrival_balance_gate_1000sf.py: 1000 子帧大规模稳定门禁
  - perturb_arrival_balance_dual_gate.py: 双均衡 DBP 构造门禁
  - perturb_arrival_balance_churn_index_gate.py: 设备动态加入/退出（Churn）零重写门禁
  - perturb_arrival_balance_ksweep_gate.py: 任意 K（2~32）结构泛化门禁
  - perturb_balance_coverage_gate.py: 部分部署执行覆盖率（240 格网格）门禁
- **网关鲜度感知批调度 (f-EDF)**：
  - perturb_gb_edf_probe.py: 网关鲜度调度发现探针
  - perturb_fedf_extension_gate.py: f-EDF 双因子正交叠加门禁
  - 
190_fedf_optimality_verify.py: f-EDF 离线二分匹配最优性与容量证书证明
  - 
191_fedf_stacking_fullgrid.py: 1000 子帧全网格叠加增益验证
- **认知层格点分类器**：
  - perturb_phi_estimator_gate.py: 100ms 周期流占比与相位谱快速估计门禁
  - perturb_phi_estimator_robustness_gate.py: 观测损坏与丢包下的估计器鲁棒性门禁

---

## 三、 原论文图表逆向工程工具 (Historical Reverse-Engineering, R0~R150)
*早期从原 IEEE TCCN 论文 PDF 及栅格图中逆向提取曲线与像素坐标的专用工具（保留作为审计证据）：*

- p70_fig10_*.py（OCR、字符定位、像素提取、刻度解析等共 20 余个脚本）
- p71_fig9_*.py（Fig. 9 曲线提取与数字化重构工具）
- p74_fig9_legend.py, p76_legend_pixels.py（图例样式与颜色拾取）
- p99_fig*.py（Fig. 8, 11, 12 曲线逆向比对工具）

---

## 四、 历史演进排查与阶段性诊断探针 (Historical Forensic Probes)
*中间迭代排查特定假象和信道特性的探针（保留作为实验记录）：*

- 
66_, 
67_, 
102_, 
110_, 
142_ 等系列探针
- _p*、_r* 临时小测试探针
