"""Generate reviewable migration tables; does not change model configurations."""
import csv
import json
from pathlib import Path

OUT = Path(__file__).parent
ROOT = OUT.parents[2]

mapping_headers = ['编号', 'R16原模型项', '当前实现位置', 'R20对应依据', '分类', '是否可直接迁移', '需要修改内容', '参数来源', '风险']
mapping_rows = [
['M01','无线—TSN联合流系统','reproduction/core/simulation_v4.py:CMAEnvironment/FullSimulationV4','S01/S02/S03；未形成最终6G-TSN桥接规范','可以迁移但需要调整','问题可保留，实现不可整包复制','以单aNB无线服务与下游周期服务为研究边界；单列转送时延','研究架构假设，3GPP研究稿提供背景','把研究抽象误称标准接口'],
['M02','三类流和1/2/5 ms期限','reproduction/core/system_model_v3.py:FlowType/FlowConfig/FLOW_CONFIGS；r20_6g_tsn/inherited/flow_types.py','S00原论文应用配置，S04不是同一端到端预算','可以直接保留','业务类型和期限配置可保留','新增报文大小、周期、绝对期限，保持应用目标独立','文献常用建模值','将应用期限等同1 ms无线KPI'],
['M03','Beta/Poisson大规模到达','reproduction/core/simulation_v4.py:FlowGenerator._generate_beta_flows/_generate_poisson_flows/_create_flow','S04 InF；到达分布无唯一标准值','可以迁移但需要调整','到达生成器机制可复用','按bit/s和资源供给归一；加入周期相位与突发背景','文献值及研究假设','仅按设备数比较，负载不等价'],
['M04','μ=2，60 kHz','reproduction/core/system_model_v3.py:SystemParameters','S01 §5.2：sub-6 TDD 30 kHz；S05 NR定义','与R16强绑定，需要重新建模','不能将60 kHz直接称6GR当前选定SCS','候选4 GHz TDD/30 kHz，记录研究版本','3GPP明确给出（研究稿范围）','忽略频段/双工条件'],
['M05','8个旧tick/1 ms与tti再折半','reproduction/core/system_model_v3.py:SystemParameters.__post_init__','S01 §5.2；S05表4.3.2-1','当前项目中可能已经不合理或失效','不可','分离NR物理slot、无线调度间隔、CQF周期和仿真事件时基','可由3GPP已有范围推导','单位混用，不是全部历史时延已错的证明'],
['M06','7符号mini-slot','reproduction/core/system_model_v3.py:mini_slot_symbols','S01 §5.6.2：PUSCH可变起点、符号数继续研究','可以迁移但需要调整','仅能作为明确假设的传输时长选择','按符号边界描述PUSCH；不保留固定7符号为6G要求','合理研究假设','最小粒度不等于任意包可在1符号完成'],
['M07','4 RB×16 CTU/RB','reproduction/core/system_model_v3.py:total_rb/ctu_per_rb；mcg_gf_noma_v3.py:_build_ctu_pool','S01 §5.2 RB=12子载波；§5.6.2 PUSCH','与R16强绑定，需要重新建模','不能迁移CTU计数','用RB×符号可用资源；显式控制参考信号、控制与保护开销','RB定义有依据，预算为研究假设','把PRB数量直接当成功报文容量'],
['M08','MCG/signalling/GB固定8段帧','reproduction/core/system_model_v3.py:FrameStructure.get_cg_configurations/assign_cg_to_flow','S01帧结构起点；S02 §6.2.1','与R16强绑定，需要重新建模','不可','构建可用UL符号日历；CG资源周期和相位独立定义','研究假设＋稿中资源定义','固定空闲/GB段被当作Rel-20规定'],
['M09','MCG-GF-NOMA与CTU碰撞','reproduction/core/mcg_gf_noma_v3.py:GBEnhancedMCGGFNOMA/MCGGFNOMANoGB/SCGGFNOMA','S02 configured/dynamic grant；CBUL仍在研究','与R16强绑定，需要重新建模','不可','主模型采用显式配置资源服务；竞争接入作为后续可选情景','原论文机制仅供复现','错误推出Rel-20采用GF-NOMA'],
['M10','SIC及GF/GB失败分支','reproduction/core/system_model_v3.py:SICDecoder；mcg_gf_noma_v3.py:_decode_ctu_assignments','未取得原论文SIC/CTU组合是6GR机制的证据','R20目前尚无明确标准依据','主模型不继承','新无线成功过程不用旧SIC；旧分支保留在reproduction','当前未知（就6GR原组合而言）','把论文机制等同R16标准机制'],
['M11','Configured grant与多CG','reproduction/core/system_model_v3.py:FrameStructure（CG配置字典）；cmappo_v3.py:num_agents','S02 §6.2.1潜在多CG支持、一UE每cell每时刻只用一个active CG','可以迁移但需要调整','只可迁移配置服务思想','先单UE选择单机会；多CG作为受限配置集合，不机械保留4智能体','3GPP研究稿方向＋研究假设','多个active被误解为多个同时发送'],
['M12','Grant-based补偿/轮询','reproduction/core/mcg_gf_noma_v3.py:_process_gb_retransmission_shared','S02 dynamic grant，不等于原保护带补偿','与R16强绑定，需要重新建模','不可','需要时单列SR/BSR/调度/确认等待；初版可限定配置服务','具体等待参数当前未知','无成本补偿导致过度乐观'],
['M13','固定RTT=4 slots元数据','reproduction/core/system_model_v3.py:rtt_slots；mcg_gf_noma_v3.py:_gb_result_latency_slots','S01 §5.6.3仅支持异步自适应HARQ方向','当前项目中可能已经不合理或失效','不可','旧rtt_slots未驱动时延；新模型显式确认事件和重传允许窗口','当前未知，声明研究假设','改值无效果；把盲重复写成HARQ'],
['M14','固定−3 dB解码阈值','reproduction/core/system_model_v3.py:ChannelModel/SICDecoder','S01 §5.6.2；具体MCS–BLER曲线未取得','可以迁移但需要调整','不可原样用于HRLLC保证','先可追溯链路抽象；正式阶段采用MCS/TBS/BLER表或已验证简化曲线','文献建模值或研究假设','SINR过阈值不等于1−10^-5期限可靠性'],
['M15','−132 dBm总噪声','reproduction/core/system_model_v3.py:noise_power_dbm/noise_psd_dbm_hz','原论文数值解释；新带宽需物理噪声模型','当前项目中可能已经不合理或失效','不可','新配置按带宽、温度、NF计算；复现读法保持','热噪声物理关系＋NF待补','旧值低于290 K对应带宽热噪声'],
['M16','2.5 GHz/d^-4/1 km','reproduction/core/system_model_v3.py:ChannelModel.calculate_path_loss/generate_channel_gain','S04 §4.13 InF；S01评价假设','可以迁移但需要调整','不能仅替换载频','选定InF子场景、几何和LOS/NLOS处理，再确定模型、功率和噪声','3GPP评价场景＋补充信道文献','旧校准值随6G标签继续使用'],
['M17','HARQ过程数、ACK时延、重传组合','新目录尚无实现；旧实现GF/GB repetition','S01异步自适应方向；S02部分CBUL候选不采用HARQ retransmission','R20目前尚无明确标准依据','不能唯一确定','选择明确策略并做ACK等待/尝试次数敏感性；暂不建全协议栈','当前未知＋研究假设','全部尝试独立或无限次误增可靠性'],
['M18','CQF周期性批服务','reproduction/core/simulation_v4.py:TSNNetwork；reproduction/fig910.py:_simulate_tsn_scheduler','IEEE CQF及S00/P01/P02，是TSN侧机制','可以直接保留','服务研究对象可保留，代码需校验','独立CQF时钟、批容量、相位、排队与完成事件；不声称完整合规实现','原文建模值＋IEEE机制','同名CQF不保证双队列/容量语义一致'],
['M19','训练与评估TSN推进不一致','reproduction/core/simulation_v4.py:CMAEnvironment.step/_advance_tsn_cycles；fig910.py','不是Rel-20规定，是当前实现语义问题','当前项目中可能已经不合理或失效','不可','新模型训练评估共用一套事件推进器，理论估计与实际完成分开统计','代码实证','仅调整SCS掩盖训练目标错位'],
['M20','AoS/失期门控','reproduction/core/simulation_v4.py:paper_aos_gate_allows/AoSScheduler；fig910.py:gateway_aos_slots/_is_stale_by_deadline','S00 AoS是Age of Synchronization；S02报告能力不保证下游信息全可知','可以迁移但需要调整','定义可保留，换算需重写','AoS统一为生成至决策的物理时间；另列同步误差；剩余期限减完整下游等待','文献定义＋研究假设','AoS误写为AoI或时钟偏差'],
['M21','应用QoS与URLLC','reproduction/core/system_model_v3.py:FLOW_CONFIGS；simulation_v4.py:reward_mode','S04 §5.1.7、§5.1.10（不同口径）','可以迁移但需要调整','应用期限可保留','区分空载无线延迟、无线期限可靠性与负载下端到端交付','3GPP明确给出（研究需求）＋应用假设','无线1 ms被当作所有端到端目标'],
['M22','5QI/PDB/PER映射','当前无可验证Rel-20映射表','S02 §6.4 QoS flow granularity，动态QoS研究','R20目前尚无明确标准依据','不可唯一迁移','先自定义流级应用约束并标出处，暂不实现未定6G5QI表','当前未知','自造新5QI值'],
['M23','真实业务队列','reproduction/core/system_model_v3.py:Flow/Device；simulation_v4.py:TSNNetwork.flow_progress','跨代通用；无线传输和流包关系需调整','可以迁移但需要调整','数据对象不可整包复制','新增唯一packet_id、size_bytes、绝对期限、事件记录、重传去重','合理研究假设','一个Flow=一个包的隐含假设漏掉容量'],
['M24','报文影子/虚拟CQF推演','extensions/legacy_5g/tools/r222*、r224*；docs/design/legacy_5g','P01矩阵、P02虚拟推演已有；新稿没有规定此算法','可以迁移但需要调整','研究机制可继续，未验证完成','统一到达、释放、最后服务和期限；未知入队不能当真值','科研设想，非标准迁移','把预测虚拟队列等同约束债务队列'],
['M25','经典长期约束虚拟队列','新目录未实现，旧固定惩罚不等同该模型','Lyapunov型方法已是通用方法；无6GR标准要求','可以迁移但需要调整','仅条件性研究方向','若采用须定义违约事件、目标、递推和稳定性条件；不强行追加','合理研究假设＋基础方法','单纯添加变量被称长期保证'],
['M26','PPO/CTDE算法主体','reproduction/core/cmappo_v3.py:ActorCritic/CMAAgent/MultiAgentDDQN','P03 CMA-PPO已使用RL；标准不规定论文学习器','可以直接保留','学习框架思路可保留','保持优化主体；新环境闭合后定义新输入输出，重新训练','文献算法及训练超参','直接复用旧checkpoint或把PPO当创新'],
['M27','20维碰撞/成功历史状态','reproduction/core/simulation_v4.py:_compute_observations；cmappo_v3.py:PPOConfig.state_dim','S02报告方向；没有CTU碰撞资源的新主模型','与R16强绑定，需要重新建模','不可','资源占用、排队、剩余期限和有限历史；先确定可观测时点','研究假设，状态接口需验证','CTU状态在新环境失去含义'],
['M28','N_CTU/N_r/N_GB动作','reproduction/core/cmappo_v3.py:ActorCritic/decode_action；mcg_gf_noma_v3.py:project_cg_action_configs','S01 PUSCH；S02 grant方向和单CG发送约束','与R16强绑定，需要重新建模','不可','用受限资源机会分配动作；资源可行投影、冲突掩码；MCS联合优化暂缓','研究假设＋已知资源定义','改变动作维数后仍复用权重'],
['M29','理论e2e计数reward','reproduction/core/simulation_v4.py:CMAEnvironment._reward_from_results/_paper_e2e_successful_flows','旧论文读法不是6G实际交付证明','可以迁移但需要调整','不能作为新真实交付评价','由完成事件计按期交付；末尾drain；辅助反馈与评价分离','科研目标和代码实证','延迟reward信用分配、丢包分母偏移'],
['M30','固定影子惩罚与可靠性调节','extensions/legacy_5g/tools/r222*、r224*:_install_shaping','P01/P02已有预测+学习；调节可信度为待验证贡献','可以迁移但需要调整','仅研究方向可继承','分别定义预测误差、校准置信与影响强度；实现等状态消融','研究假设','未独立校准却声称可信度/保证'],
['M31','PPO折扣与训练周期','reproduction/core/cmappo_v3.py:PPOConfig；entrypoints/train_cmappo_aligned.py','原论文Table III，不是Rel-20参数','可以迁移但需要调整','算法可保留，不是全部超参不动','明确决策间隔变化是否需按物理时间调折扣；新环境重新调参','文献超参＋研究假设','不同实际时间窗下不公平比较'],
['M32','FDRS/Joint Flow baseline','本地P01/P03全文；当前无完整FDRS原算法复现','P01 FDRS是QMIX/DRQN流注入；P03是CMA-PPO无线调度','可以迁移但需要调整','不能称一键同动作baseline','分原场景复现、同新环境适配、矩阵特征消融三层；分别命名','论文原方法＋适配假设','控制对象/信息/资源权限不公平'],
['M33','平均/最大时延、吞吐、资源利用率','reproduction/fig910.py；reproduction/results.py/scoring.py','通用指标；S04无线KPI需单独统计','可以直接保留','指标可保留，分母和起点需统一','生成至完成与网关至完成分开；按期/错误/溢出/尾包全统计','指标定义和研究假设','TSN时延误当端到端时延，幸存者偏差'],
['M34','离线可达值/失期分解/敏感性','docs/design与迁移报告；新环境优化尚未定义','方法验证工具，无现成普适上界','可以迁移但需要调整','分析手段可保留','小场景同约束MILP/枚举；完整未来信息最优才是该确定实例参考；证明另列','研究方法假设','启发式离线值被当上界、实验分组被称理论创新'],
['M35','时间同步与TSN桥接接口','当前未实现真实6G同步/桥接；旧AoS非同步误差','S03架构，S04目标；未取得最终6G-TSN接口依据','R20目前尚无明确标准依据','不可宣称标准级迁移完成','使用显式时间误差与转送延迟的服务抽象；不研究修改标准接口','当前未知＋研究假设','把理想全局时钟写成标准已保证'],
]

parameter_headers = ['编号','参数名称','R16当前值或实现','R20是否有明确值','证据/资料来源','来源分类','补充途径与候选研究假设','影响/校验','优先级']
parameter_rows = [
['P01','研究架构','5G无线+透明桥+TSN','aNB/Na/Xa研究结构有依据；最终TSN接口未定','S03 V0.7.0 §5.2.3/5.3','3GPP明确给出','单aNB+显式无线到TSN转送段是研究范围选择','不推出核心网零时延，也不更改桥接协议','必补边界'],
['P02','InF子场景与几何','1 km圆形覆盖，旧d^-4','S04列SL/DL/SH/DH/HH及评价几何','S04 §4.13；所选子场景信道模型需补源','3GPP明确给出','选择一个子场景并获取对应路径损耗、LOS概率；单小区注明范围','距离和遮挡主导BLER；非完整全场景KPI验证','必补'],
['P03','载频','2.5 GHz，复现校准假设','评价表有4/7/30 GHz等，不是统一工作频段','S04 §4.13；S01评价表','3GPP明确给出','4 GHz/InF-DL边界已登记；几何、信道与容量仍待补证','与信道、天线、带宽联合选择','可先冻结候选'],
['P04','SCS与双工','60 kHz/μ2','sub-6 TDD30 kHz，FDD15 kHz（研究稿）','S01 §5.2','3GPP明确给出','候选4 GHz TDD30 kHz，不宣称所有6G场景均30k','改变物理slot和资源宽度','可先冻结候选'],
['P05','物理slot','代码tick0.125 ms；NR μ2 slot0.25 ms','30k的NR起点可推导0.5 ms','S01 §5.2；S05表4.3.2-1','可以由3GPP已有范围推导','分别记录physical_slot、decision_interval、transmission_symbols','0.5 ms不是新算法必须0.5 ms决策','必补时基'],
['P06','mini-slot/TTI','7符号；tti_duration_ms0.0625且未驱动核心时延','可变起点/符号粒度有依据；传输符号数未统一定值','S01 §5.6.2','合理研究假设','首版可选固定合法符号窗口但标假设；准确用NR起点符号边界','禁止把1符号粒度当1符号完成32字节的保证','必补'],
['P07','帧与子帧','10 ms/1 ms，8旧tick/subframe','研究起点10 ms/1 ms/14符号slot','S01 §5.2','3GPP明确给出','保留框架长度，重建符号资源日历；不继承旧8段结构','物理框架和仿真tick分离','可先冻结'],
['P08','RB子载波数与宽度','12；720 kHz/RB','12；30 kHz时360 kHz/RB','S01 §5.2','可以由3GPP已有范围推导','12×SCS计算占用宽度；系统带宽另含保护','不得据此直接推出TBS或最大PRB数','可先冻结'],
['P09','系统/分配带宽','仅4RB资源，无一致全带宽预算','评价表有100 MHz等；无唯一项目配置','S01 PUSCH评价表；S04聚合DL+UL带宽目标','合理研究假设','选窄资源子集或表中评价带宽；记录可用UL份额、控制开销','大带宽抹平调度瓶颈；100MHz不是通用Rel-20值','必补'],
['P10','可用RB×symbol预算','4RB×16CTU，64CTU','RB定义有；每周期可用预算未定','S01 §5.2/5.6.2','合理研究假设','给出UL日历与可调度RB集合；按符号资源归一负载','资源争用与算法收益依赖预算','必补'],
['P11','UE发射功率','23 dBm','部分评价表采用23 dBm，不是所有设备强制值','S01具体评价表；旧Table III','3GPP明确给出','与所选评价行绑定；功率控制和最大功率分开','必须按总功率和分配带宽定义SINR','必补口径'],
['P12','NF/热噪声','−132 dBm被解释为RB总噪声','未选定对应评价配置NF','物理kTB关系；S01所选评价表待锁定','当前未知','按N0+10log10(B)+NF；NF取得文献/表后冻结，暂做显式假设扫描','720kHz下290K热噪声约−115.43dBm，旧值不可继承','必补'],
['P13','信道/LOS/阴影/移动','d^-4；阴影0；旧采样逻辑','InF分类与速度评价有；执行曲线未选','S04 §4.13；补充TR38.901/作者模型需核版','当前未知','锁定InF子类；文献替代模型须单独注明，禁止校准匹配曲线充当来源','相关衰落影响重传、置信校准','必补'],
['P14','MCS/CQI表与CQI延迟','固定−3 dB门限；无完整CQI映射','研究机制有；本项目没有已核实的6GR表/报告时序','S01 §5.6.2','当前未知','首版可固定MCS及显式链路误码抽象；正式版补作者开放BLER曲线/链路仿真','CSI过时会改变无线预测可信度','必补'],
['P15','TBS/编码/参考信号开销','每Flow无统一size，不计算TBS','MCS/TBS调整是研究方向；未取得本场景可执行TBS方案','S01/S02','当前未知','先固定packet_size，统一编码效率和开销作为假设，注明非完整6GR PHY','MCS、RB、symbols、TBS不能独立随意设置','必补'],
['P16','packet error/BLER','阈值+碰撞/SIC，非校准概率模型','没有通用BLER曲线','S01评价设置；相关作者链路模型待补','当前未知','构造可复核概率或经验表并扫信道相关性；正式曲线前仅做算法假设实验','不得据门限通过声称1e-5可靠性','必补'],
['P17','Configured-grant周期/相位','4CG，固定start offset0..3','CG支持；具体配置范围/时序未最终给定','S02 §6.2.1及附录','合理研究假设','按业务周期构造资源机会；先单CG或受限机会集合；相位扫描','多个active但一个UE每cell同时只发一个CG','必补'],
['P18','竞争上行/共享CG','旧GF-NOMA随机CTU','CBUL/shared CG是研究候选，完整碰撞/重传机制未定','S02附录RAN2#132/#133讨论','当前未知','首版主模型暂不采用；后续明确假设后才比较','竞争重试不必等同HARQ重传','暂缓'],
['P19','dynamic grant控制等待','旧GB阶段特殊等待','支持方向明确，SR/BSR/授权处理数值未知','S02 §6.2.1','当前未知','仅需要该模式时补报告/授权延迟；初版限配置服务也可','无等待的动态授权会偏向baseline','暂缓或显式假设'],
['P20','HARQ确认/处理时延','rtt_slots4未接入；GB时延由帧位置派生','异步自适应支持，统一ACK RTT未明确','S01 §5.6.3','当前未知','定义tx_end、decode、feedback_ready、next_allowed_retry时间；取得来源前标假设','重传可能已越过应用最后机会','必补'],
['P21','重传次数与独立性','GF1..4、GB0..3等原动作','未确定本项目统一max tries/process count','S01 HARQ；S02部分CBUL不用HARQ retransmission','合理研究假设','首版限制最大尝试，独立/相关错误作对照；不把p^n当实测可靠性','确认等待、相关失效决定尾概率','必补'],
['P22','无线user-plane latency目标','未区分空载与拥塞端到端','IC4 ms；HRLLC1 ms（空载active小IP包口径）','S04 §5.1.7','3GPP明确给出','独立无线服务参考KPI；不直接分配所有业务相同端到端期限','无线与TSN排队不能双重忽略','必补口径'],
['P23','无线期限可靠性目标','解码成功或理论e2e成功','InF边缘32字节L2 PDU/1 ms/1−10^-5','S04 §5.1.10','3GPP明确给出','仅在匹配场景/包长/测量边界下引用；普通仿真另报CI','统计不足不声称达到HRLLC目标','必补口径'],
['P24','应用报文大小','Flow无统一payload/size字段','32byte是特定L2测试包，20byte是示例应用','S04 §5.1.10；所选工业业务文献待补','合理研究假设','区分application bytes/L2 PDU/无线TB；首版选小包并扫大小','包长直接改变容量、成功概率','必补'],
['P25','应用期限与周期','1/2/5 ms deadline；周期尚未统一','无本项目统一6GR工业期限/周期表','S00 Table III；业务资料','文献常用建模值','保留deadline，周期与相位作为独立流配置；区分期限≠周期','1ms应用deadline不能全部消耗于1ms无线预算','必补'],
['P26','5QI/PDB/PER','未建立Rel-20参数表','QoS方向有，具体6G工业映射未核实','S02 §6.4','当前未知','直接定义应用期限与违约容限；不编造6G5QI编号','避免错误标准归因','暂缓'],
['P27','CQF周期/相位','125 us；隐含对齐旧无线tick','不是3GPP无线参数，无统一R20值','S00/P01/P02；IEEE CQF','文献常用建模值','125us可作继承研究配置，但CQF独立时钟；扫相位/周期关系','跨域时钟错位正是问题来源之一','必补'],
['P28','网关批服务/缓存容量','queue_size3兼作多种容量；7交换机','无R20统一值','旧论文与现有实现','合理研究假设','分buffer_capacity、packets_per_cycle、link_bit_rate；固定包长时定义换算','队列满和服务慢不可混为同一参数','必补'],
['P29','转送/核心网/处理时延','TSN processing0；5G到TSN含旧slot假设','aNB非集中式不保证CN/转送时延为零','S03 §5.2.3/5.3；P06','当前未知','显式转送延迟常数/分布，理想0仅作消融；数据路径边界说明','直接影响下游释放槽与deadline余量','必补'],
['P30','同步/时间戳误差','理想全局时间，AoS不是clock offset','未取得本模型最终6GR-TSN同步保证','S03；时间同步相关资料待补','当前未知','误差上限/分布为研究假设；不必实现完整gPTP','可能导致局部状态不可辨识和释放判断误差','必补'],
['P31','背景流/容量扰动','Beta/Poisson及先导hash thinning/gating','没有唯一标准值','R222/R224只是实验机制','合理研究假设','分开随机入队、容量波动、传送误差；给随机种子、范围和敏感性','预测可靠性必须在独立扰动轨迹校准','必补'],
['P32','状态报告粒度/延迟','20维CTU历史；AoS多在门控','支持buffer/delay reporting，不保证下游真值','S02 §6.2.1','合理研究假设','记录决策可观测集、报告周期、丢失/延迟；禁止未来标签泄漏','信息权限不等导致假收益','必补'],
['P33','预测可靠性与反馈系数','固定惩罚λ；调节规则未定稿','属于论文机制，不是R20参数','现有设计与先导试验','合理研究假设','校准误差/概率信号与乘权规则分开；训练/校准/验证轨迹隔离','任意减弱惩罚不能说明可信度有效','创新阶段'],
['P34','长期约束虚拟队列','当前无明确定义；影子队列主要预测服务','无3GPP统一定义，也不需要其标准规定','基础队列控制方法；本课题待选择','合理研究假设','只有选定违约变量x与目标ε后才可写Z_next=max(0,Z+x−ε)；不要默认已实现','长期均值满足不等于每包硬期限或最大时延保证','条件性暂缓'],
['P35','RL超参数/agent/action/state','lr.001/gamma.9/clip.1；4agent；20state；CTU/repetition/GB动作','不属于3GPP参数','S00/P03；cmappo_v3.PPOConfig','文献常用建模值','先迁移环境，再按新动作状态重训；时间折扣一致性单列','不能复用旧策略权重声称迁移后性能','RL适配阶段'],
['P36','可靠性样本量与置信水平','旧实验规模不足稀有事件论证','标准目标不是项目实测置信结论','二项分布零失败单侧置信界','合理研究假设','95%单侧、独立零失败需至少299572样本才使失败概率上界≤1e-5；相关轨迹按有效样本/批次处理','仅报0失败或最大观察时延不构成保证','验证阶段'],
]

def write_table(name, headers, rows):
    assert all(len(row) == len(headers) for row in rows), name + ': invalid row width'
    with (OUT / (name+'.csv')).open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.writer(f); writer.writerow(headers); writer.writerows(rows)
    records = [dict(zip(headers, row)) for row in rows]
    (OUT / (name+'.json')).write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding='utf-8')
    lines = ['| ' + ' | '.join(headers) + ' |', '|' + '|'.join(['---']*len(headers)) + '|']
    lines += ['| ' + ' | '.join(str(s).replace('|','／').replace('\n','<br>') for s in row) + ' |' for row in rows]
    return '\n'.join(lines)

mapping = write_table('迁移映射表_20260930', mapping_headers, mapping_rows)
parameters = write_table('参数缺口表_20260930', parameter_headers, parameter_rows)
(ROOT / 'r20_6g_tsn/docs/R16到Rel20_逐项迁移映射表_20260930.md').write_text('# R16→Rel-20逐项迁移映射表\n\n'+mapping+'\n', encoding='utf-8')
(ROOT / 'r20_6g_tsn/docs/R20建模参数缺口清单_20260930.md').write_text('''# R20 / Towards 6G-TSN建模参数缺口清单

核查日期：2026-09-30。对照代码基线：65df790。此表用于模型冻结前审查，未将候选值写入运行配置。

## 1. 使用规则

“3GPP明确给出”在本表中也可能指**TR研究稿中的明确陈述或评价设置**，不表示已冻结的6G规范；具体性质必须结合来源阅读。“可以由3GPP已有范围推导”保留所依赖的NR起点和选择条件。候选研究假设可以用于限定范围的算法实验，但不能改标为标准值。当前未知不等于无法研究，须先补证或明确简化边界。

来源编号S00～S05及P01～P06见[完整评估报告](R16到Rel20_迁移可行性评估与执行方案_20260930.md)的证据目录。S01/S02已与官方同版本文本核对；S03采用补读的V0.7.0。本地原稿与官方归档的校验记录见[证据目录](assessment_20260930/)。

## 2. 完整参数清单

'''+parameters+'''

## 3. 首版必须闭合的参数组

1. 时间与资源：物理slot、调度间隔、符号日历、可用RB×symbol、CG周期/相位，禁止以同一个slot变量承担无线与CQF时基。
2. 业务与服务：报文大小、周期、期限、无线到网关转送时间、CQF周期/相位、缓存与批容量。报文数容量只在固定包长条件下有效。
3. 成功与重传：链路失败概率的来源、确认等待、尝试上限、错误相关性和期限内允许的最后一次尝试。没有BLER曲线时只能先开展明示假设的算法研究。
4. 信息与评价：决策时观测集合、报告延迟、时间误差、实际完成事件、每类失败及统计分母。独立校准不能使用验证标签。

## 4. 建议冻结顺序

先冻结4 GHz/TDD/30 kHz这一候选研究配置及其引用条件，再冻结报文大小与业务负载，随后定义资源日历和CQF服务，最后补链路与确认模型。不能先选择100 MHz并直接用若干RB计成功报文数，也不能将所有1/2/5 ms应用流都套用1 ms无线预算。

CG是明确支持的研究方向；原MCG-GF-NOMA、CTU/SIC和旧GB帧划分不进入新主模型。动态授权、竞争共享CG、多CG联合优化和MCS联合动作均可暂缓，避免最小模型过大。

## 5. 暂不确定的数值

本轮不为NF、CG周期、ACK RTT、重传次数、背景负载、同步误差或反馈系数填入无来源的“R20推荐值”。正式配置应为每项记录value、unit、evidence_type、source、version、clause、assumption_reason及sensitivity_range；研究假设允许数值明确，但须与论文结论的适用范围同时说明。
''', encoding='utf-8')
print(json.dumps({'mapping_rows':len(mapping_rows),'parameter_rows':len(parameter_rows)}, ensure_ascii=False))
