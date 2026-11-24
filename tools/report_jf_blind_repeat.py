"""Publish the paired endpoint and resource accounts for the blind-repeat diagnostic."""
import argparse
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path


ARTIFACT_DIR = Path(__file__).resolve().parents[1] / "r20_6g_tsn/artifacts/jf_blind_repeat_opportunity_v1"
LABELS = {
    "fresh": "全留给首发",
    "always": "有相邻位置就重复",
    "history": "用上一帧统计决定",
    "oracle": "事后选当帧最优",
    "held": "同一信道下的历史规则",
}


def append_table(lines, headings, rows):
    lines.append("| " + " | ".join(headings) + " |")
    lines.append("|" + "|".join("---" for _ in headings) + "|")
    for row in rows:
        lines.append("| " + " | ".join(map(str, row)) + " |")
    lines.append("")


def signed(value):
    return format(value, "+,d")


def report(rows, decisions):
    if not rows:
        raise ValueError("no evaluated episodes")
    families = defaultdict(list)
    grant_sizes = set()
    flow_ids = set()
    failures = []
    for run in rows:
        family, seed = run["family"], run["seed"]
        families[family].append(run)
        arms = run["arms"]
        fresh = arms["fresh"]
        for key in LABELS:
            arm = arms[key]
            if arm["events"] - fresh["events"] != arm["rescued"] - arm["displaced"]:
                raise ValueError(f"unbalanced event IDs for {seed} {key}")
            flow = arm["flows"]
            if len(flow) != 10 or set(flow) != set(fresh["flows"]):
                raise ValueError(f"missing periodic flow for {seed} {key}")
            if arm["periodic"] != sum(v["timely"] for v in flow.values()):
                raise ValueError(f"periodic endpoint imbalance for {seed} {key}")
            for ue, stat in flow.items():
                flow_ids.add(ue)
                if stat["timely"] != stat["n"]:
                    failures.append((family, seed, LABELS[key], ue, stat["n"] - stat["timely"]))
            cost = arm["costs"]
            grant_sizes.add((cost["protected_groups"], cost["fresh_groups"] + cost["repeat_groups"]))

    primary = [r for r in rows if r["family"].lower() == "beta"]
    if len(primary) != 8 or len(rows) != 12:
        raise ValueError("incomplete registered sample")
    primary_total = sum(r["event_total"] for r in primary)
    beta_seeds = {r["seed"] for r in primary}
    def history_net(run):
        arm = run["arms"]["history"]
        return arm["rescued"] - arm["displaced"]
    net = sum(history_net(r) for r in primary)
    positive = sum(history_net(r) > 0 for r in primary)
    rate = net * 10000 / primary_total
    meets_screen = rate >= 10 and positive >= 6 and not failures
    verdict = ("达到旧开发源的业务筛查条件，值得先用独立配对业务验证这项规则，"
               "再决定是否投入自主 VQ-RL 对照。" if meets_screen else
               "未通过事前登记的开发筛查，本配置暂缓自主 VQ-RL 训练。")
    lines = ["# 周期保护后，一个开放位置用于首发还是重复", "",
             f"**{verdict}** 在 {len(primary)} 对突发业务中，公开历史规则相对全留给首发净差为 {signed(net)} 条，每万条 {rate:+.2f}，{positive}/8 个种子净增。事前目标为每万条至少多交 10 条、至少 6/8 个种子净增并守住逐流期限和物理预算。", "",
             "本轮固定十条周期状态的排表，直接比较基站能广播的两种安排。一个开放位置可接纳这一批新事件，也可让紧邻上一位置的整批设备再发一次。新事件若失去这个位置，就按现有一次首发模型计入损失。两种安排均计到控制端，重复成功的同一事件最多交付一次。", "",
             "## 配对业务的端到端结果", "",
             "救回和挤掉按同一业务、同一无线种子与全留给首发逐事件配对。正、平、负按每份完整业务统计。每万条净差用全体生成的事件作分母。", ""]
    totals = []
    for family, runs in families.items():
        count = sum(r["event_total"] for r in runs)
        for key, label in LABELS.items():
            arms = [r["arms"][key] for r in runs]
            gained = sum(a["rescued"] for a in arms)
            lost = sum(a["displaced"] for a in arms)
            nets = [a["rescued"] - a["displaced"] for a in arms]
            signs = [sum(n > 0 for n in nets), nets.count(0), sum(n < 0 for n in nets)]
            totals.append((family, label, f'{sum(a["events"] for a in arms):,}/{count:,}',
                           f"{gained:,}", f"{lost:,}", signed(gained - lost),
                           f"{(gained - lost) * 10000/count:+.2f}", "/".join(map(str, signs))))
    append_table(lines, ("业务", "安排", "完整按期 / 生成", "救回", "挤掉", "净差", "每万条净差", "正/平/负"), totals)
    lines.extend(["各配对种子的事件净差如下。事后最优知道本帧的无线结果与端点后果，只用于估计同一固定周期表和同一动作集的选择余量。", ""])
    append_table(lines, ("业务", "业务种子", "无线种子", *list(LABELS.values())[1:]),
                 ((r["family"], r["seed"], r["radio_seed"],
                   *(signed(r["arms"][k]["rescued"] - r["arms"][k]["displaced"])
                     for k in ("always", "history", "oracle", "held"))) for r in rows))

    lines.extend(["无线译码后，完整消息还要经过 TSN。下表按副本细分这段差额。重复处理后的首次成功来自同签名未碰撞、首发解码失败的包。已经成功的首发再被解码时，网关去重。", ""])
    copy_rows = []
    for family, runs in families.items():
        for key in ("always", "history", "oracle", "held"):
            arms = [r["arms"][key] for r in runs]
            decoded = sum(a["costs"]["new_radio_receipts"] for a in arms)
            rescued = sum(a["rescued"] for a in arms)
            copy_rows.append((family, LABELS[key], sum(a["costs"]["duplicate_decodes"] for a in arms),
                              decoded, rescued, decoded - rescued,
                              sum(a["costs"].get("closed_by_repeat", 0) for a in arms),
                              sum(a["displaced"] for a in arms)))
    append_table(lines, ("业务", "安排", "重复译码已收包", "副本首次译码", "最终救回", "首次译码后仍失期",
                         "关闭位置的新事件", "其中原能按期"), copy_rows)

    lines.extend(["## 周期合同和资源", "",
                  "下面按周期流合并所有种子。生成数为每种方法各自面对的份数，计时从生成到 PLC 完成。", ""])
    flow_rows = []
    for ue in sorted(flow_ids, key=int):
        made = sum(r["arms"]["fresh"]["flows"][ue]["n"] for r in rows)
        timely = [sum(r["arms"][k]["flows"][ue]["timely"] for r in rows) for k in LABELS]
        tails = [r["arms"][k]["flows"][ue]["max_ns"] for r in rows for k in LABELS]
        max_ms = max((t for t in tails if t is not None), default=0) / 1e6
        flow_rows.append((ue, f"{made:,}", *(f"{n:,}" for n in timely), f"{max_ms:.6f}"))
    append_table(lines, ("流", "生成", *LABELS.values(), "最长已交付时延 ms"), flow_rows)
    if failures:
        append_table(lines, ("业务", "种子", "安排", "流", "失期数"), failures)
    else:
        lines.extend(["所有已测种子、每条周期流、每种安排均逐份达到 4 ms。", ""])
    lines.extend(["下表是各业务族全部回合的总开销。首发和副本尝试按终端实际发送计数，占用按物理 RB×时位计数，多台终端可在同一 RB 竞争。模式最多需要两位，沿用已预留的信令时位。菜单位数是模型内的编码预算，尚无空口编码或终端能耗测量。", ""])
    cost_fields = ("protected_groups", "fresh_groups", "repeat_groups", "first_attempts",
                   "copy_attempts", "occupied_rb", "menu_bits")
    cost_rows = []
    for family, runs in families.items():
        for key, label in LABELS.items():
            sums = [sum(r["arms"][key]["costs"][f] for r in runs) for f in cost_fields]
            cost_rows.append((family, label, *(f"{n:,}" for n in sums)))
    append_table(lines, ("业务", "安排", "保护组", "首发组", "重复组", "实际首发", "实际副本", "占用 RB×时位", "菜单 bit"), cost_rows)
    if len(grant_sizes) == 1:
        protected, free = next(iter(grant_sizes))
        lines.extend([f"每回合实际用了 {protected:,} 个周期保护组，余下 {free:,} 个位置由首发与重复共享。", ""])
    else:
        raise ValueError(f"episodes or schedules do not share a resource budget: {grant_sizes}")
    lines.extend(["固定首发和固定重复可事先配置。在线模式在有相邻开放位置的帧计两位模式索引。事后最优一列仅用于结算上界，其菜单字段为零，无在线部署成本含义。", ""])

    counts = Counter()
    for frame in decisions:
        if frame["seed"] not in beta_seeds:
            continue
        slot = frame["choices"]["history"]
        if slot is not None:
            gain = frame["hindsight_gains"][str(slot)]
            counts["positive" if gain > 0 else "negative" if gain < 0 else "tie"] += 1
    lines.extend([f"在突发业务实际选为重复的帧中，{counts['positive']} 帧净多交、{counts['tie']} 帧持平、{counts['negative']} 帧净少交。每次的净差都包含被替代位置原本能交付的新事件。", ""])
    if all(sum(f["n"] for f in r["arms"]["fresh"]["flows"].values()) == 1757 for r in rows):
        lines.extend(["从混合业务整体看，本轮只改变周期保护之外的用途。每回合的 616 个保护组各有 4 个无线资源块，共服务 1,757 份周期更新，留下 707 个未发送的无线块。相同保护日历中，每个对应 CQF 窗只容纳 3 份完整消息；若将来考虑同窗加入事件，且周期消息仍在原窗交付，则所有这些窗合计最多另容纳 91 份消息（616 × 3 − 1,757）。这是端点容量上界，当前整组保护执行器将这些资源留给周期业务。", ""])

    lines.extend(["## 如何理解这次选择", "",
        "每帧定案先于本帧各位置的无线结果。盲重复会把上一位置首发的整批设备都再发一次，包括原本已经成功的设备。选择哪个组重复时，基站可用自己上一帧已公开的匿名统计。上一位置两台终端若选中同一个 RB 和签名，在这次保持分组的重复里仍会碰撞。已成功的消息在无线出口去重，进入 TSN 后溢出的帧按真实出口结果计失。", "",
        "主无线模型在相邻位置重新抽取快衰落，给第一次解码失败的单发终端留下再次成功的机会。敏感性对照让两次接收功率完全相同。两种设定界定了这次模型能说明的范围，目标工厂相隔 125 µs 的信道相关性仍需实测。公开历史规则只能使用自己确实开放作首发的位置，已保护或已用作重复的位置缺少对应的首发统计。", "",
        "本轮所有方法使用同一周期表。周期保护放到哪一帧、对已识别终端定向补发、合并两次接收信号均超出本次动作集。事后最优与可部署安排的差距可用于定位信息价值。该差距不能单独说明 VQ 或 PPO 具有收益。使用的是已经回放过的开发种子，独立业务上的因果策略表现仍待检验。", "",
        "原文区分免授权重复和可指名的授权重传，既有工程按物理位置计时、按完整消息进行 CQF 结算。[JointFlow 原文](https://ieeexplore.ieee.org/document/11050959/) · [既有无线资源约定](../jf_ctu_allocation_v1/PROTOCOL.md) · [CQF 结算代码](../../research/jf_industrial_mixed_flow_v1.py)",
        "", "本轮协议、输入和程序指纹，以及可复核的逐条结果如下。[本轮事前登记](PROTOCOL.md) · [逐种子结果](results.json) · [逐事件救回与挤掉](changes.jsonl.gz) · [逐帧选择和公开历史](decisions.jsonl.gz) · [输入输出指纹](run.json)", ""])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-dir", type=Path, default=ARTIFACT_DIR)
    folder = parser.parse_args().artifact_dir
    rows = json.loads((folder / "results.json").read_text(encoding="utf-8"))
    with gzip.open(folder / "decisions.jsonl.gz", "rt", encoding="utf-8") as stream:
        content = report(rows, map(json.loads, stream))
    (folder / "REPORT.md").write_text(content, encoding="utf-8")


if __name__ == "__main__":
    main()
