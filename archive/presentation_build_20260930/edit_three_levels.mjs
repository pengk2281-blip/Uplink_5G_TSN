import fs from 'node:fs/promises';
import path from 'node:path';
import crypto from 'node:crypto';
import {pathToFileURL} from 'node:url';
import {FileBlob,PresentationFile} from '@oai/artifact-tool';

const workspaceDir='C:/Users/KPP/Desktop/复现/Uplink_5G_TSN';
const SKILL_DIR='C:/Users/KPP/.codex/plugins/cache/openai-primary-runtime/presentations/26.905.11957/skills/presentations';
const RUNTIME_PYTHON='C:/Users/KPP/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe';
const source=path.join(workspaceDir,'开题汇报/开题/彭坤鹏_开题报告.pptx');
const FINAL_PPTX=path.join(workspaceDir,'开题汇报/开题/彭坤鹏_开题报告_三层创新版_20260928.pptx');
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
put(8,5,'研究空白：报文期限如何进入局部状态？预测误差与未知入队如何限制调度收益？');
[
 ['代表工作','主要方法','决策信息','本文需检验的问题'],
 ['DecAge[8]','配置授权偏移与分布式学习','周期及跨域配置','先验有限时的适用性'],
 ['GF-CQF[10]','基站注入队列推演与学习','本地注入、训练反馈','失期估计的时间因果性与误差'],
 ['Zhao 等[11]','免授权接入与网关鲜度调度','多配置授权及联合动作','同条件下辅助信号的独立作用']
].forEach((row,i)=>row.forEach((v,j)=>cell(8,i,j,v)));

put(9,3,'已有队列推演仍需细化到报文期限与服务窗口');
put(9,5,'已有进展：GF-CQF 推演基站注入队列并设置学习惩罚[10]；联合学习涉及网关鲜度[11]；Multi-CQF 已研究周期与突发流共存[17]。\n\n待研究：局部状态如何反映报文可服务时机？可靠性调节反馈能否改变空口决策？未知入队与窗口容量何时限制收益？');

put(11,3,'核心问题：局部报文状态如何支持按期交付');
put(11,5,'三个递进的研究目标');
put(11,6,'在混合流免授权上行与 TSN 批服务网络中，基站仅凭本地历史能否表征报文级失期？预测可靠性、未知入队和窗口容量又如何影响调度收益？');
put(11,7,'构建遵守解码确认时序、保留可服务窗口的虚拟网关状态；\n依据预测可靠性调节辅助反馈，检验同族策略收益；\n分析局部信息与窗口容量对预测和按期交付的限制。');

put(12,3,'研究路径：报文建模、反馈设计、边界分析');
put(12,16,'报文级局部建模');
put(12,18,'记录确认时刻、释放槽、可服务窗口与截止期，比较标量积压。');
put(12,8,'可靠性调节反馈');
put(12,7,'用训练轨迹校准预测误差，在解码确认后结算报文级反馈。');
put(12,17,'信息与容量边界');
put(12,19,'结合不可辨识反例和离线可达值，分析收益受限的条件。');

put(13,3,'方法核心：报文级状态与延后结算的辅助反馈');
put(13,4,'决策输入：先前确认的解码记录、空口统计及已知服务参数；\n空口动作：配置各竞争组 CTU 数量；\n虚拟状态：确认后映射入队，保留释放槽、可服务窗口和截止期；\n可靠性校准：由训练轨迹估计预测误差与局部特征的关系；\n辅助反馈：解码确认后结算，依据可靠性调节反馈强度；\n验证：分别检验失期预测与同族策略的端到端收益。');

put(14,3,'关键难点：信息不足时预测与收益都可能失效');
put(14,5,'拟采用的方法');
put(14,6,'相同积压可能对应不同报文期限；未知入队可能使本地历史无法确定失期。\n预测更准确也未必改变资源配置，调节权重可能只增加参数自由度。');
put(14,7,'比较报文窗口状态与标量积压的预测能力；\n用历史校准结果确定反馈强度，并作同族策略对照；\n以不可辨识反例与离线可达值分析适用条件。');

put(15,3,'离线可达值用于区分窗口容量与排序损失');
put(15,4,'给定入队样本\n报文具有释放槽、应用截止期和网关服务容量。');
put(15,5,'在线排序\n按有效到期槽 e=min(d,r+W) 选择已释放的单位报文。');
put(15,6,'离线参照\n用“报文—可服务槽”最大匹配求给定样本的可达值。');
put(15,7,'离线值仅针对固定入队样本；有效到期排序的最优性仍取决于作业、截止期与服务条件。');

put(16,6,'方法基础');
put(16,7,'研究依据');
put(16,9,'预期创新');
put(16,3,'初步仿真模型可核验混合流时间戳；POMDP、队列演化与最大匹配提供分析工具。');
put(16,4,'① 报文级局部虚拟网关建模。\n② 考虑预测可靠性的辅助调度。\n③ 局部信息下的性能边界分析。');
put(16,8,'依次检验报文状态的预测增量、辅助反馈的同族收益，以及信息与容量边界。第三项须形成非平凡结论才单列创新。');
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
put(18,18,'报文级虚拟状态与预测校准');
put(18,21,'可靠性调节反馈、信息边界与同族消融');

put(19,3,'现有流量生成结果仅用于核验到达过程；周期相位、事件突发与总负载的控制将在正式实验中统一。');
put(19,4,'现有空口指标可用于检查解码记录和时间戳。图中曲线属于前期诊断，不构成虚拟队列方法的性能结论。');

[
 ['时间','拟完成的研究任务'],
 ['至 2026.11','文献细读、模型与基线评价协议'],
 ['2026.12—2027.01','报文级虚拟状态与可靠性调节反馈'],
 ['2027.02—2027.03','未知入队反例与服务窗口容量分析'],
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
11:'研究目标按报文建模、可靠性反馈和适用边界展开；与开题报告、文献综述一致。',
12:'研究路线与开题报告第 4、5 节一致。',
13:'无线侧方法见开题报告第 4.2 节；虚拟队列推演先例见参考文献[10]。',
14:'未知入队与服务失配属于拟检验的边界条件，不是预设结果。',
15:'网关服务参照见开题报告第 4.3、4.5 节；混合流研究参见[17]。',
16:'三项均为拟开展研究。边界分析只有形成非平凡结论才作为独立创新；网关排序只是分析参照。',
18:'初步基础仅指现有仿真与文献梳理；正式结果尚未获得。',
19:'图示为前期诊断，不作为方法效果证据。',
23:'条目与开题报告、文献综述的统一参考文献表对应。',
24:'条目与开题报告、文献综述的统一参考文献表对应。'
};
for(let i=4;i<=24;i++)p.slides.items[i-1].speakerNotes.textFrame.setText(notes[i]??'');

const {finalizePresentation}=await import(pathToFileURL(path.join(SKILL_DIR,'container_tools/artifact_tool_utils.mjs')).href);
const candidatePath=path.join(stagingDir,'candidate-three-levels.pptx');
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
  receiptPath:path.join(stagingDir,'three-levels.validation.json')
});
console.log(JSON.stringify(result));
