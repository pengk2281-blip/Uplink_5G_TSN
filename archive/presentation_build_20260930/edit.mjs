import fs from 'node:fs/promises';
import path from 'node:path';
import crypto from 'node:crypto';
import {pathToFileURL} from 'node:url';
import {FileBlob,PresentationFile} from '@oai/artifact-tool';

const workspaceDir='C:/Users/KPP/Desktop/复现/Uplink_5G_TSN';
const SKILL_DIR='C:/Users/KPP/.codex/plugins/cache/openai-primary-runtime/presentations/26.905.11957/skills/presentations';
const RUNTIME_PYTHON='C:/Users/KPP/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe';
const source=path.join(workspaceDir,'开题汇报/开题/彭坤鹏_开题报告.pptx');
const FINAL_PPTX=path.join(workspaceDir,'开题汇报/开题/彭坤鹏_开题报告_统一修订版_v7_20260928.pptx');
const stagingDir=path.join(workspaceDir,'.codex-ppt-build');
const p=await PresentationFile.importPptx(await FileBlob.load(source));
const sh=(slide,index)=>p.slides.items[slide-1].shapes.items[index];
const put=(slide,index,value)=>{const s=sh(slide,index);const old=s.text.toString();if(!old.trim())throw new Error(`empty ${slide}/${index}`);s.text.set(value);};
const cell=(slide,row,col,value)=>p.slides.items[slide-1].tables.items[0].setCellValue(row,col,value);

// Each content slide retains the source template geometry. Text is shortened to one claim per page.
put(4,3,'5G 接入改变 TSN 网关的到达时刻');
put(4,5,'周期采样与事件告警都受应用截止期约束；\n5G 上行的竞争与时延波动改变报文进入网关的时间；\nTSN 批次服务使集中到达可能转化为下游失期。');
put(4,6,'研究终点：端到端按期交付率。无线成功解码只是其中一个环节，尚需计入网关排队和转发。');

put(5,3,'研究场景：混合流与局部观测');
put(5,5,'业务：周期流与事件流共享 5G 免授权上行资源；\n空口：按无线调度区间配置竞争资源，解码结果在区间结束后确认；\n网关：按服务槽批次转发，报文具有应用截止期；\n信息：基站掌握本地历史与已知服务规则，不读取网关实时队列；\n边界：其他入口流量可形成基站未知入队，并设置零未知入队对照。');

put(7,3,'无线接入方法的关键差别是信息条件');
put(7,5,'本文选择共享免授权接入；配置授权作为先验更充分的参照。');
[
 ['方法类别','可用信息','代表工作','与本文相关的限制'],
 ['配置授权','周期与相位先验','Larrañaga-Zumeta 等[6]','事件突发与先验误差'],
 ['共享免授权','本地竞争与解码历史','Xu 等[7]','无线单段指标不足'],
 ['跨域学习','注入推演或训练反馈','GF-CQF[10]；Zhao 等[11]','局部预测能否改善端到端交付']
].forEach((row,i)=>row.forEach((v,j)=>cell(7,i,j,v)));

put(8,3,'已有跨域学习研究已使用队列推演');
put(8,5,'研究空白：报文级失期预测在混合流、未知入队与模型失配下是否仍有决策价值。');
[
 ['代表工作','主要方法','决策信息','本文需检验的问题'],
 ['DecAge[8]','配置授权偏移与分布式学习','周期及跨域配置','先验有限时的适用性'],
 ['GF-CQF[10]','基站注入队列推演与学习','本地注入、训练反馈','失期估计的时间因果性与误差'],
 ['Zhao 等[11]','免授权接入与网关鲜度调度','多配置授权及联合动作','同条件下辅助信号的独立作用']
].forEach((row,i)=>row.forEach((v,j)=>cell(8,i,j,v)));

put(9,3,'现有研究尚未区分预测价值与决策收益');
put(9,5,'已取得进展：配置授权利用周期先验[6,8]；GF-CQF 已从基站注入量推演队列[10]；上行联合学习已纳入网关鲜度调度[11]；增强 Multi-CQF 已研究周期与突发流共存[17]。\n\n仍需回答：仅凭本地已确认解码记录，报文级虚拟队列能否预测网关失期？预测较准时，空口策略是否真的改善端到端按期交付？');

put(11,3,'核心问题：局部失期预测能否改善端到端决策');
put(11,5,'三个递进的研究目标');
put(11,6,'在周期流与事件流共存的免授权上行—TSN 批服务网络中，基站仅用本地历史和已知网关规则，能否预测解码批次的下游失期风险，并提高端到端按期交付？未知入队与模型失配何时使方法失效？');
put(11,7,'明确空口决策、解码确认与网关服务的时间线；\n设计报文级虚拟队列辅助训练，分别检验预测质量和策略收益；\n用网关离线可达值与分层对照解释损失来源及适用边界。');

put(12,3,'研究路径：建模、辅助反馈、边界检验');
put(12,16,'报文时间线与信息集');
put(12,18,'建立混合流端到端模型，明确局部观测、应用截止期和主要评价终点。');
put(12,8,'虚拟失期反馈');
put(12,7,'按已确认解码记录与已知服务规则重演虚拟网关，形成训练辅助信号。');
put(12,17,'排序分析与同族验证');
put(12,19,'以网关排序和离线匹配解释可挽回损失；通过消融检验收益和失效条件。');

put(13,3,'方法核心：让辅助反馈遵守解码时序');
put(13,4,'决策输入：仅用先前已确认的空口统计、解码记录及已知服务参数；\n空口动作：配置各竞争组 CTU 数量；\n虚拟更新：本区间解码确认后，按转送时延映射到网关服务槽；\n失期估计：逐槽重演报文级队列，保留释放槽和有效期限；\n训练反馈：区间结束后结算预测失期惩罚；\n检验：先测预测质量，再与无辅助信号的同族策略比较。');

put(14,3,'两道难点：时间因果性与预测失配');
put(14,5,'拟采用的方法');
put(14,6,'时间因果性：本区间解码结果不能提前进入本次策略输入；\n预测失配：未知入队、容量偏差和事件突发可能使虚拟风险偏离真实失期。');
put(14,7,'建立可核验的决策—解码—入队时间线；\n以带期限的虚拟队列生成延后结算的辅助反馈；\n分别比较失期预测质量和独立测试轨迹上的按期交付率。');

put(15,3,'网关排序用于识别可挽回的服务损失');
put(15,4,'给定入队样本\n报文具有释放槽、应用截止期和网关服务容量。');
put(15,5,'在线排序\n按有效到期槽 e=min(d,r+W) 选择已释放的单位报文。');
put(15,6,'离线参照\n用“报文—可服务槽”最大匹配求给定样本的可达值。');
put(15,7,'有效到期排序的最优性须满足明确的作业与服务条件；若鲜度窗口重复应用截止期，规则退化为普通 EDF。');

put(16,6,'方法基础');
put(16,7,'研究依据');
put(16,9,'方法贡献');
put(16,3,'初步仿真模型可核验混合流时间戳；POMDP、队列演化与最大匹配提供分析工具。');
put(16,4,'构建遵守解码时序、保留报文期限的局部虚拟队列，以预测失期辅助空口训练。新增价值须由预测质量、同族收益及失配边界共同支持。');
put(16,8,'网关排序与离线匹配解释服务顺序损失；双因素对照检验两层方法是否互补。');
for(const index of [3,4,8]){
 for(const para of sh(16,index).text.paragraphs.items){
  para.paragraphStyle={...para.paragraphStyle,bulletCharacter:undefined,bulletTypeface:undefined,marginLeft:0,indent:0};
  para.bulletCharacter='';
 }
}

put(18,5,'已有的初步基础');
put(18,6,'开题后拟完成');
put(18,9,'已梳理 5G-TSN 与混合流调度的主要研究路线');
put(18,12,'已建立周期流、事件流及统一时间戳的初步模型');
put(18,15,'已能记录空口解码与网关转发的基础指标');
put(18,18,'报文级虚拟队列及其预测校准');
put(18,21,'同族消融、离线参照与多工况实验');

put(19,3,'现有流量生成结果仅用于核验到达过程；周期相位、事件突发与总负载的控制将在正式实验中统一。');
put(19,4,'现有空口指标可用于检查解码记录和时间戳。图中曲线属于前期诊断，不构成虚拟队列方法的性能结论。');

[
 ['时间','拟完成的研究任务'],
 ['至 2026.11','文献细读、模型与基线评价协议'],
 ['2026.12—2027.01','报文级虚拟队列与辅助训练方法'],
 ['2027.02—2027.03','网关排序条件、反例及离线可达值'],
 ['2027.04—2027.05','多种子消融、混合流与模型失配实验'],
 ['2027.06—2027.09','整理结果，形成学术论文'],
 ['2027.10—2028.04','学位论文撰写、修改与答辩准备']
].forEach((row,i)=>row.forEach((v,j)=>cell(21,i,j,v)));

put(23,3,'[2] Sasiain J, et al. 5G 与 TSN 融合综述. IEEE Commun. Surveys Tuts., 2025. DOI: 10.1109/COMST.2024.3422613.\n[6] Larrañaga-Zumeta A, et al. 5G 配置授权与 TSN 调度. Computer Communications, 2024. DOI: 10.1016/j.comcom.2024.107930.\n[7] Xu C, et al. 免授权 URLLC 时延分析. IEEE Trans. Veh. Technol., 2025. DOI: 10.1109/TVT.2025.3559324.\n[8] Li M, et al. DecAge. IEEE Trans. Netw. Sci. Eng., 2024. DOI: 10.1109/TNSE.2023.3301879.\n[10] Liu H, et al. GF-CQF 跨域调度. IEEE GLOBECOM, 2024. DOI: 10.1109/GLOBECOM52923.2024.10901200.\n[11] Zhao J, et al. 5G-TSN 上行联合调度. IEEE Trans. Cogn. Commun. Netw., 2026. DOI: 10.1109/TCCN.2025.3583193.');
put(24,3,'[17] Yang D, et al. 周期流与突发流 Multi-CQF 调度. IEEE/ACM Trans. Netw., 2023. DOI: 10.1109/TNET.2023.3264583.\n[18] Ma Y, et al. TAS 鲁棒性. IEEE Internet Things J., 2025. DOI: 10.1109/JIOT.2025.3557062.\n[19] Wang J, Wang J. CQF 规划优化. IEEE Trans. Netw. Sci. Eng., 2025. DOI: 10.1109/TNSE.2025.3550174.\n[23] Satka Z, et al. 5G-TSN 原型评价. J. Syst. Archit., 2025. DOI: 10.1016/j.sysarc.2025.103531.\n[24] Wang Z, et al. TSN 可调度性综述. Ad Hoc Networks, 2025. DOI: 10.1016/j.adhoc.2025.103897.\n[25] Guo Y, et al. 动态增量流学习调度. IEEE Internet Things J., 2026. DOI: 10.1109/JIOT.2026.3687203.');
sh(23,3).text.alignment='left';
sh(24,3).text.alignment='left';

const notes={
4:'融合架构与时效度量参见开题报告参考文献[2][4][5]。',
5:'本文研究场景为模型设定，不将无运行期信令概括为所有 3GPP R16 网络的固有限制。',
7:'参见开题报告参考文献[6][7][10][11]。',
8:'参见开题报告参考文献[8][10][11]。',
9:'参见开题报告参考文献[6][8][10][11][17]。',
11:'核心研究问题与开题报告第 1.2、3 节及文献综述第 6 节一致。',
12:'研究路线与开题报告第 4、5 节一致。',
13:'无线侧方法见开题报告第 4.2 节；虚拟队列推演先例见参考文献[10]。',
14:'未知入队与服务失配属于拟检验的边界条件，不是预设结果。',
15:'网关服务参照见开题报告第 4.3、4.5 节；混合流研究参见[17]。',
16:'拟形成的方法贡献以同族消融和独立测试结果为判定依据。',
18:'初步基础仅指现有仿真与文献梳理；正式结果尚未获得。',
19:'图示为前期诊断，不作为方法效果证据。',
23:'条目与开题报告、文献综述的统一参考文献表对应。',
24:'条目与开题报告、文献综述的统一参考文献表对应。'
};
for(let i=4;i<=24;i++)p.slides.items[i-1].speakerNotes.textFrame.setText(notes[i]??'');

const {finalizePresentation}=await import(pathToFileURL(path.join(SKILL_DIR,'container_tools/artifact_tool_utils.mjs')).href);
const candidatePath=path.join(stagingDir,'candidate-revised-v7.pptx');
await (await PresentationFile.exportPptx(p)).save(candidatePath);
const sha=crypto.createHash('sha256').update(await fs.readFile(source)).digest('hex');
const result=await finalizePresentation({
  workspaceDir,candidatePath,finalPath:FINAL_PPTX,
  explicitTotalSlideCount:25,
  requiredNativeTableOwnerSlides:[7,8,21],
  requiredNativeChartOwnerSlides:[],
  pythonExecutable:RUNTIME_PYTHON,
  integrityValidatorPath:path.join(SKILL_DIR,'container_tools/inspect_presentation_package_integrity.py'),
  layoutValidatorPath:path.join(SKILL_DIR,'container_tools/inspect_presentation_layout_geometry.py'),
  layoutArgs:['--expected-slide-size-emu','12192000,6858000','--require-native-table-slide','7','--require-native-table-slide','8','--require-native-table-slide','21'],
  fontPolicy:{basis:'reference',families:['Arial','微软雅黑'],referencePath:source,referenceSha256:sha},
  verifyArtifactToolImport:true,
  receiptPath:path.join(stagingDir,'revised-v7.validation.json')
});
console.log(JSON.stringify(result));
