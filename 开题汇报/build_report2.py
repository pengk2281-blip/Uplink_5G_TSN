# -*- coding: utf-8 -*-
"""生成《答辩知识分析报告》HTML。

正文存放在 reportparts/body_0N.html，本脚本负责：
1. 读取 head/tail/body 分片
2. 把 __FIG_LAYER__ / __FIG_COLLAPSE__ / __FIG_MECH__ / __FIG_FLOW__ 占位符替换成内联 SVG
3. 拼接写出最终 HTML
"""
import io
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
PARTS = os.path.join(HERE, "report_src")
OUT = os.path.join(HERE, "答辩知识分析报告.html")

FIG_LAYER = """<svg viewBox="0 0 680 330" xmlns="http://www.w3.org/2000/svg" font-family="Microsoft YaHei, sans-serif">
  <defs>
    <marker id="ar" markerWidth="9" markerHeight="9" refX="7" refY="3" orient="auto">
      <path d="M0,0 L0,6 L7,3 z" fill="#5A6B80"/>
    </marker>
  </defs>
  <rect x="12" y="24" width="132" height="240" rx="8" fill="#F4F7FC" stroke="#C9D6E8"/>
  <text x="78" y="46" text-anchor="middle" font-size="13" font-weight="bold" fill="#0E3F8C">工业设备</text>
  <text x="78" y="63" text-anchor="middle" font-size="11" fill="#5A6B80">10000–50000 台</text>
  <rect x="26" y="76" width="104" height="34" rx="5" fill="#fff" stroke="#9BB0CC"/>
  <text x="78" y="97" text-anchor="middle" font-size="11.5" fill="#1A2230">周期传感器</text>
  <rect x="26" y="118" width="104" height="34" rx="5" fill="#fff" stroke="#9BB0CC"/>
  <text x="78" y="139" text-anchor="middle" font-size="11.5" fill="#1A2230">报警触发器</text>
  <text x="78" y="176" text-anchor="middle" font-size="10.5" fill="#8B97A8">周期 1 / 2 / 5 ms</text>
  <text x="78" y="192" text-anchor="middle" font-size="10.5" fill="#8B97A8">截止 1 / 2 / 5 ms</text>
  <line x1="148" y1="144" x2="190" y2="144" stroke="#5A6B80" stroke-width="1.6" marker-end="url(#ar)"/>
  <text x="168" y="134" text-anchor="middle" font-size="10" fill="#5A6B80">空口</text>
  <rect x="194" y="24" width="150" height="240" rx="8" fill="#EAF2FD" stroke="#8FB8F0" stroke-width="1.6"/>
  <text x="269" y="46" text-anchor="middle" font-size="13" font-weight="bold" fill="#0E3F8C">5G 基站 gNB</text>
  <rect x="208" y="60" width="122" height="40" rx="5" fill="#fff" stroke="#8FB8F0"/>
  <text x="269" y="78" text-anchor="middle" font-size="11" fill="#1A2230">免授权竞争池</text>
  <text x="269" y="93" text-anchor="middle" font-size="10" fill="#5A6B80">64 CTU / 4 起始时隙</text>
  <rect x="208" y="108" width="122" height="40" rx="5" fill="#fff" stroke="#8FB8F0"/>
  <text x="269" y="126" text-anchor="middle" font-size="11" fill="#1A2230">NOMA + SIC 解码</text>
  <text x="269" y="141" text-anchor="middle" font-size="10" fill="#5A6B80">门限 −3 dB</text>
  <rect x="208" y="156" width="122" height="40" rx="5" fill="#fff" stroke="#8FB8F0"/>
  <text x="269" y="174" text-anchor="middle" font-size="11" fill="#1A2230">GB 失败重传</text>
  <text x="269" y="189" text-anchor="middle" font-size="10" fill="#5A6B80">最多 3 次</text>
  <text x="269" y="222" text-anchor="middle" font-size="10.5" fill="#B7791F">第 1 个瓶颈</text>
  <text x="269" y="238" text-anchor="middle" font-size="10.5" fill="#B7791F">子帧级到达波形</text>
  <line x1="344" y1="144" x2="386" y2="144" stroke="#5A6B80" stroke-width="1.6" marker-end="url(#ar)"/>
  <text x="365" y="134" text-anchor="middle" font-size="10" fill="#5A6B80">突发</text>
  <rect x="390" y="24" width="150" height="240" rx="8" fill="#FDF6E7" stroke="#E0C88A" stroke-width="1.6"/>
  <text x="465" y="46" text-anchor="middle" font-size="13" font-weight="bold" fill="#B7791F">TSN 转换网关</text>
  <rect x="404" y="60" width="122" height="40" rx="5" fill="#fff" stroke="#E0C88A"/>
  <text x="465" y="78" text-anchor="middle" font-size="11" fill="#1A2230">AoS 门控</text>
  <text x="465" y="93" text-anchor="middle" font-size="10" fill="#5A6B80">准入判定</text>
  <rect x="404" y="108" width="122" height="40" rx="5" fill="#fff" stroke="#E0C88A"/>
  <text x="465" y="126" text-anchor="middle" font-size="11" fill="#1A2230">批服务队列</text>
  <text x="465" y="141" text-anchor="middle" font-size="10" fill="#5A6B80">每时隙只能发 3 条</text>
  <rect x="404" y="156" width="122" height="40" rx="5" fill="#fff" stroke="#E0C88A"/>
  <text x="465" y="174" text-anchor="middle" font-size="11" fill="#1A2230">CQF 乒乓转发</text>
  <text x="465" y="189" text-anchor="middle" font-size="10" fill="#5A6B80">鲜度窗口 2 个时隙</text>
  <text x="465" y="222" text-anchor="middle" font-size="10.5" fill="#B7791F">第 2 个瓶颈</text>
  <text x="465" y="238" text-anchor="middle" font-size="10.5" fill="#B7791F">时隙级服务顺序</text>
  <line x1="540" y1="144" x2="582" y2="144" stroke="#5A6B80" stroke-width="1.6" marker-end="url(#ar)"/>
  <rect x="586" y="94" width="82" height="100" rx="8" fill="#F2F8F3" stroke="#A8CDB0"/>
  <text x="627" y="126" text-anchor="middle" font-size="12" font-weight="bold" fill="#1E8449">控制器</text>
  <text x="627" y="146" text-anchor="middle" font-size="10" fill="#5A6B80">按期到达</text>
  <text x="627" y="162" text-anchor="middle" font-size="10" fill="#5A6B80">= 成功</text>
  <text x="340" y="304" text-anchor="middle" font-size="11.5" fill="#5A6B80">端到端成功数 = 一条业务从产生到被控制器收到、且没超时 —— 这就是全文的评分标准</text>
</svg>"""

FIG_COLLAPSE = """<svg viewBox="0 0 680 300" xmlns="http://www.w3.org/2000/svg" font-family="Microsoft YaHei, sans-serif">
  <text x="120" y="20" text-anchor="middle" font-size="12.5" font-weight="bold" fill="#C0392B">对齐时：全挤在 slot 0</text>
  <text x="500" y="20" text-anchor="middle" font-size="12.5" font-weight="bold" fill="#1E8449">均衡后：均匀铺开</text>
  <g>
    <text x="14" y="52" font-size="10.5" fill="#5A6B80">一个子帧（1 ms，含 4 个起始时隙）</text>
    <rect x="14" y="58" width="60" height="46" rx="4" fill="#FBE9E7" stroke="#C0392B" stroke-width="1.6"/>
    <rect x="74" y="58" width="60" height="46" rx="4" fill="#F4F7FC" stroke="#C9D6E8"/>
    <rect x="134" y="58" width="60" height="46" rx="4" fill="#F4F7FC" stroke="#C9D6E8"/>
    <rect x="194" y="58" width="60" height="46" rx="4" fill="#F4F7FC" stroke="#C9D6E8"/>
    <text x="44" y="77" text-anchor="middle" font-size="11" font-weight="bold" fill="#C0392B">slot 0</text>
    <text x="44" y="93" text-anchor="middle" font-size="10" fill="#C0392B">爆满</text>
    <text x="104" y="80" text-anchor="middle" font-size="10" fill="#8B97A8">空</text>
    <text x="164" y="80" text-anchor="middle" font-size="10" fill="#8B97A8">空</text>
    <text x="224" y="80" text-anchor="middle" font-size="10" fill="#8B97A8">空</text>
    <text x="134" y="124" text-anchor="middle" font-size="10.5" fill="#C0392B">大家抢同一批资源 → 互相碰撞 → 解码失败</text>
    <text x="134" y="142" text-anchor="middle" font-size="10.5" fill="#C0392B">端到端损失 → 拟给出定量刻画</text>
  </g>
  <g>
    <text x="380" y="52" font-size="10.5" fill="#5A6B80">同样多的业务，只是换了发送时刻</text>
    <rect x="380" y="58" width="60" height="46" rx="4" fill="#E3F0E6" stroke="#1E8449"/>
    <rect x="440" y="58" width="60" height="46" rx="4" fill="#E3F0E6" stroke="#1E8449"/>
    <rect x="500" y="58" width="60" height="46" rx="4" fill="#E3F0E6" stroke="#1E8449"/>
    <rect x="560" y="58" width="60" height="46" rx="4" fill="#E3F0E6" stroke="#1E8449"/>
    <text x="410" y="80" text-anchor="middle" font-size="10" fill="#1E8449">1/4</text>
    <text x="470" y="80" text-anchor="middle" font-size="10" fill="#1E8449">1/4</text>
    <text x="530" y="80" text-anchor="middle" font-size="10" fill="#1E8449">1/4</text>
    <text x="590" y="80" text-anchor="middle" font-size="10" fill="#1E8449">1/4</text>
    <text x="500" y="124" text-anchor="middle" font-size="10.5" fill="#1E8449">每格人数相同 → 碰撞最少 → 全部解码成功</text>
    <text x="500" y="142" text-anchor="middle" font-size="10.5" fill="#1E8449">端到端回到接近纯事件流的水准</text>
  </g>
  <line x1="14" y1="170" x2="666" y2="170" stroke="#DCE3EC"/>
  <text x="340" y="196" text-anchor="middle" font-size="12" font-weight="bold" fill="#0E3F8C">关键：业务总量没变，变的是“到达相位”</text>
  <text x="340" y="220" text-anchor="middle" font-size="11" fill="#5A6B80">所以修复的对象不是“业务类别”，而是“到达时刻的分布”</text>
  <rect x="120" y="240" width="440" height="44" rx="6" fill="#EAF2FD" stroke="#8FB8F0"/>
  <text x="340" y="258" text-anchor="middle" font-size="11" fill="#0B2E63">把总业务量固定不变、只改变相位 —— 这就是“守恒 + 相位受控对照”</text>
  <text x="340" y="275" text-anchor="middle" font-size="11" fill="#0B2E63">只有这样，才能干净地把“相位”的作用单独摘出来</text>
</svg>"""

FIG_MECH = """<svg viewBox="0 0 680 340" xmlns="http://www.w3.org/2000/svg" font-family="Microsoft YaHei, sans-serif">
  <defs>
    <marker id="ar2" markerWidth="9" markerHeight="9" refX="7" refY="3" orient="auto">
      <path d="M0,0 L0,6 L7,3 z" fill="#5A6B80"/>
    </marker>
  </defs>
  <rect x="70" y="16" width="540" height="62" rx="8" fill="#F0F5FC" stroke="#8FB8F0"/>
  <text x="340" y="40" text-anchor="middle" font-size="13" font-weight="bold" fill="#0E3F8C">共同前提：运行期不交换控制信令（无逐流资源与相位配置）</text>
  <text x="340" y="60" text-anchor="middle" font-size="11" fill="#5A6B80">因此两项内容只能消费"决策点自身已有的量"与"公开的系统参数"</text>
  <rect x="40" y="100" width="290" height="150" rx="8" fill="#EAF2FD" stroke="#1E4FA8" stroke-width="1.6"/>
  <text x="185" y="126" text-anchor="middle" font-size="13.5" font-weight="bold" fill="#0E3F8C">内容一（Q1）：虚拟队列引导的学习决策</text>
  <text x="185" y="147" text-anchor="middle" font-size="11" fill="#5A6B80">位置：空口决策回路</text>
  <rect x="58" y="160" width="254" height="34" rx="5" fill="#fff" stroke="#8FB8F0"/>
  <text x="185" y="182" text-anchor="middle" font-size="11.5" fill="#0B2E63">推演：Q(t+1)=max(0,Q(t)+入队−出队)</text>
  <text x="185" y="212" text-anchor="middle" font-size="11" fill="#5A6B80">不去观测下游，而是把下游排队"算一遍"</text>
  <text x="185" y="232" text-anchor="middle" font-size="11" fill="#1E8449">作用：让决策提前看见尚未发生的后果</text>
  <rect x="350" y="100" width="290" height="150" rx="8" fill="#FDF6E7" stroke="#B7791F" stroke-width="1.6"/>
  <text x="495" y="126" text-anchor="middle" font-size="13.5" font-weight="bold" fill="#B7791F">内容二（Q2）：网关侧时效感知批排序</text>
  <text x="495" y="147" text-anchor="middle" font-size="11" fill="#5A6B80">位置：TSN 转换网关</text>
  <rect x="368" y="160" width="254" height="34" rx="5" fill="#fff" stroke="#E0C88A"/>
  <text x="495" y="182" text-anchor="middle" font-size="11.5" fill="#0B2E63">有效到期 = min(到达+鲜窗, 截止)</text>
  <text x="495" y="212" text-anchor="middle" font-size="11" fill="#5A6B80">每时隙按这个键从小到大发固定条数</text>
  <text x="495" y="232" text-anchor="middle" font-size="11" fill="#1E8449">作用：后果已发生时把损失压到最优</text>
  <line x1="185" y1="250" x2="185" y2="278" stroke="#5A6B80" stroke-width="1.6" marker-end="url(#ar2)"/>
  <line x1="495" y1="250" x2="495" y2="278" stroke="#5A6B80" stroke-width="1.6" marker-end="url(#ar2)"/>
  <rect x="70" y="282" width="540" height="48" rx="8" fill="#E3F0E6" stroke="#1E8449" stroke-width="1.6"/>
  <text x="340" y="303" text-anchor="middle" font-size="12.5" font-weight="bold" fill="#1E8449">两者的作用机制不同、失效条件也不同，所以效果应当能叠加</text>
  <text x="340" y="322" text-anchor="middle" font-size="11.5" fill="#1E8449">"能不能叠加"由 C4 的因子化设计判定，而不是预先假定</text>
</svg>"""

FIG_NARRATIVE = """<svg viewBox="0 0 680 420" xmlns="http://www.w3.org/2000/svg" font-family="Microsoft YaHei, sans-serif">
  <defs>
    <marker id="arn" markerWidth="9" markerHeight="9" refX="7" refY="3" orient="auto">
      <path d="M0,0 L0,6 L7,3 z" fill="#5A6B80"/>
    </marker>
  </defs>

  <rect x="20" y="18" width="640" height="74" rx="9" fill="#FBE9E7" stroke="#C0392B" stroke-width="1.8"/>
  <text x="40" y="46" font-size="14" font-weight="bold" fill="#C0392B">① 立空白</text>
  <text x="40" y="68" font-size="11.5" fill="#8A3227">空口决策的观测窗口短于其后果的时间尺度 —— 该事实尚未被作为建模对象处理</text>
  <text x="40" y="85" font-size="11" fill="#B0554A">重要：工业业务硬实时 · 常见：周期流量是常态</text>
  <text x="644" y="86" text-anchor="end" font-size="10.5" fill="#C0392B">这一步回答：为什么值得研究</text>

  <line x1="340" y1="92" x2="340" y2="112" stroke="#5A6B80" stroke-width="1.8" marker-end="url(#arn)"/>
  <text x="352" y="108" font-size="10.5" fill="#5A6B80">由它逼出</text>

  <rect x="20" y="114" width="640" height="82" rx="9" fill="#FDF6E7" stroke="#B7791F" stroke-width="1.8"/>
  <text x="40" y="142" font-size="14" font-weight="bold" fill="#B7791F">② 证空白</text>
  <text x="40" y="164" font-size="11.5" fill="#8A6020">已有结论把“负载误差 / 相位 / 策略”混在一起，且负载计算方式本身有偏差</text>
  <text x="40" y="181" font-size="11" fill="#A07A38">现成替代方案各有代价：随机化 / 逐突发授权 / 类分组 / 学习 / 专用授权</text>
  <text x="644" y="186" text-anchor="end" font-size="10.5" fill="#B7791F">这一步回答：为什么还没解决</text>

  <line x1="340" y1="196" x2="340" y2="216" stroke="#5A6B80" stroke-width="1.8" marker-end="url(#arn)"/>
  <text x="352" y="212" font-size="10.5" fill="#5A6B80">空白定义约束</text>

  <rect x="20" y="218" width="640" height="82" rx="9" fill="#EAF2FD" stroke="#1E4FA8" stroke-width="1.8"/>
  <text x="40" y="246" font-size="14" font-weight="bold" fill="#0E3F8C">③ 提方法</text>
  <text x="40" y="268" font-size="11.5" fill="#1E4FA8">四条设计约束：零信令 · 确定性 · 可证明 · 兼顾两级瓶颈</text>
  <text x="40" y="285" font-size="11" fill="#3D6BB5">内容一 把下游排队后果转为可推演的量（成立条件＋失效条件）｜ 内容二 网关侧排序（达到离线最优＋与策略无关的上界）</text>
  <text x="644" y="290" text-anchor="end" font-size="10.5" fill="#1E4FA8">这一步回答：怎么补上这个洞</text>

  <line x1="340" y1="300" x2="340" y2="320" stroke="#5A6B80" stroke-width="1.8" marker-end="url(#arn)"/>
  <text x="352" y="316" font-size="10.5" fill="#5A6B80">方法决定证据</text>

  <rect x="20" y="322" width="640" height="82" rx="9" fill="#E3F0E6" stroke="#1E8449" stroke-width="1.8"/>
  <text x="40" y="350" font-size="14" font-weight="bold" fill="#1E8449">④ 证有效</text>
  <text x="40" y="372" font-size="11.5" fill="#1E6B3A">叠加后的总修复（C4 拟给出）｜机制二逐格核对与离线最优的差距｜容量上界拟以 Hall 型条件证明</text>
  <text x="40" y="389" font-size="11" fill="#3C8A5C">多种子配对检验 · 更长窗口复核 · 数字一致性自动核对 · 四条边界主动声明</text>
  <text x="644" y="394" text-anchor="end" font-size="10.5" fill="#1E8449">这一步回答：凭什么说它管用</text>
</svg>"""

FIG_FLOW = """<svg viewBox="0 0 680 250" xmlns="http://www.w3.org/2000/svg" font-family="Microsoft YaHei, sans-serif">
  <defs>
    <marker id="ar3" markerWidth="8" markerHeight="8" refX="6" refY="3" orient="auto">
      <path d="M0,0 L0,6 L6,3 z" fill="#8FB8F0"/>
    </marker>
  </defs>
  <g font-size="11">
    <rect x="10" y="30" width="104" height="70" rx="7" fill="#F0F5FC" stroke="#8FB8F0"/>
    <text x="62" y="54" text-anchor="middle" font-weight="bold" fill="#0E3F8C">① 复现原方案</text>
    <text x="62" y="72" text-anchor="middle" font-size="10" fill="#5A6B80">跑通并核对</text>
    <text x="62" y="87" text-anchor="middle" font-size="10" fill="#5A6B80">拿到公平基线</text>
    <rect x="126" y="30" width="104" height="70" rx="7" fill="#F0F5FC" stroke="#8FB8F0"/>
    <text x="178" y="54" text-anchor="middle" font-weight="bold" fill="#0E3F8C">② 负载与相位排查</text>
    <text x="178" y="72" text-anchor="middle" font-size="10" fill="#5A6B80">把假象和真问题</text>
    <text x="178" y="87" text-anchor="middle" font-size="10" fill="#5A6B80">分开</text>
    <rect x="242" y="30" width="104" height="70" rx="7" fill="#FDF6E7" stroke="#E0C88A"/>
    <text x="294" y="54" text-anchor="middle" font-weight="bold" fill="#B7791F">③ 原因分解</text>
    <text x="294" y="72" text-anchor="middle" font-size="10" fill="#5A6B80">统计误差 / 相位 /</text>
    <text x="294" y="87" text-anchor="middle" font-size="10" fill="#5A6B80">学习各占多少</text>
    <rect x="358" y="30" width="104" height="70" rx="7" fill="#EAF2FD" stroke="#1E4FA8"/>
    <text x="410" y="54" text-anchor="middle" font-weight="bold" fill="#0E3F8C">④ 两项内容</text>
    <text x="410" y="72" text-anchor="middle" font-size="10" fill="#5A6B80">跨尺度推演</text>
    <text x="410" y="87" text-anchor="middle" font-size="10" fill="#5A6B80">＋ 网关保底</text>
    <rect x="474" y="30" width="104" height="70" rx="7" fill="#F2F8F3" stroke="#A8CDB0"/>
    <text x="526" y="54" text-anchor="middle" font-weight="bold" fill="#1E8449">⑤ 解析刻画</text>
    <text x="526" y="72" text-anchor="middle" font-size="10" fill="#5A6B80">把规律写成</text>
    <text x="526" y="87" text-anchor="middle" font-size="10" fill="#5A6B80">能算的公式</text>
    <rect x="590" y="30" width="84" height="70" rx="7" fill="#F0F5FC" stroke="#8FB8F0"/>
    <text x="632" y="54" text-anchor="middle" font-weight="bold" fill="#0E3F8C">⑥ 协同判定</text>
    <text x="632" y="72" text-anchor="middle" font-size="10" fill="#5A6B80">是否可加</text>
    <text x="632" y="87" text-anchor="middle" font-size="10" fill="#5A6B80">＋ 部署曲线</text>
  </g>
  <g stroke="#8FB8F0" stroke-width="1.4" marker-end="url(#ar3)">
    <line x1="114" y1="65" x2="124" y2="65"/>
    <line x1="230" y1="65" x2="240" y2="65"/>
    <line x1="346" y1="65" x2="356" y2="65"/>
    <line x1="462" y1="65" x2="472" y2="65"/>
    <line x1="578" y1="65" x2="588" y2="65"/>
  </g>
  <rect x="80" y="132" width="520" height="88" rx="8" fill="#0E3F8C"/>
  <text x="340" y="158" text-anchor="middle" font-size="12.5" font-weight="bold" fill="#fff">⑦ 验证（贯穿全程的纪律）</text>
  <text x="340" y="180" text-anchor="middle" font-size="11" fill="#CFE0F7">多个随机种子配对置信区间 · 更长窗口复核 · 判据事先约定</text>
  <text x="340" y="199" text-anchor="middle" font-size="11" fill="#CFE0F7">报告数字自动核对（流程）· 不适用的情形如实记录</text>
</svg>"""

FIGS = {
    "__FIG_LAYER__": FIG_LAYER,
    "__FIG_COLLAPSE__": FIG_COLLAPSE,
    "__FIG_MECH__": FIG_MECH,
    "__FIG_FLOW__": FIG_FLOW,
    "__FIG_NARRATIVE__": FIG_NARRATIVE,
}

head = io.open(os.path.join(PARTS, "head.html"), encoding="utf-8").read()
tail = io.open(os.path.join(PARTS, "tail.html"), encoding="utf-8").read()

bodies = []
# 顺序很重要：正文按"章"排列。
# body_08 已并入第八章成为 §8.7，必须排在 body_07（问答）之后、紧跟 body_05b 之后再收尾；
# body_06 是附录，永远在最后。
PART_ORDER = ["body_01.html", "body_02.html", "body_03.html", "body_04.html",
              "body_05.html", "body_07.html", "body_05b.html", "body_08.html",
              "body_06.html"]
for fn in PART_ORDER:
    p = os.path.join(PARTS, fn)
    if os.path.exists(p):
        bodies.append(io.open(p, encoding="utf-8").read())
    else:
        print("missing:", p)

doc = head + "\n".join(bodies) + tail
for k, v in FIGS.items():
    doc = doc.replace(k, v)

left = re.findall(r"__FIG_[A-Z]+__", doc)
if left:
    print("UNREPLACED:", set(left))

os.makedirs(os.path.dirname(OUT), exist_ok=True)
io.open(OUT, "w", encoding="utf-8").write(doc)
print("已生成:", OUT)
print("字节数:", os.path.getsize(OUT))
