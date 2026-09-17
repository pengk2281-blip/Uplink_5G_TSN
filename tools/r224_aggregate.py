# -*- coding: utf-8 -*-
"""R224 独立聚合器 —— 从逐条落盘文件重算 ② 的全部判词。

为什么不直接读 logs/r224_regime_sweep_probe.json：
    main() 里的汇总把 eval[col] 当成 dict（写成 .get("e2e_runs")）来取数，
    而 r174.eval_cell 返回的是**逐次记录的 list[dict]**。
    ⇒ 汇总那一步会 AttributeError；即使不崩，gain_ci_excludes_zero 只判 (gm-hl)>0，
       无法表达 V-C2 需要的「区间含 0」。
    汇总文件已在 R224 登记里标为「仅参考、不得直接下判词」。

本脚本只读 logs/r224_runs/*.json（原始数据），不重跑任何训练。

────────────────────────────────────────────────────────────────────────
归一化：**预注册那套是退化的，这里三套并存**（原因见下，不得只报一套）
────────────────────────────────────────────────────────────────────────
预注册定义 capture := (e2e_arm − e2e_A0) / (e2e_phi0_anchor − e2e_A0)。
实测该分母**为负**：φ=0 锚点格是**更差**的配置，不是可达上界。
    R222 旧数据（本轮之前就存在）：A0@φ0.75 = 3573.2 ｜ anchor = 3258.6 ⇒ 分母 −314.6
⇒ 这是**定义缺陷**，不是被本轮结果带偏的判断（在跑之前就可见）。
故并列三套：
  capture_prereg  : 上式（**退化即标 degenerate，只留档不采用**）
  capture_gap     : gain / (A0 的未服务缺口)，未服务缺口 = n_arrivals_tsn(A0) − e2e_A0。
                    读法：「机制把对照配置中未及时送达的那部分流量补回了多少」。
                    分母恒正（e2e ≤ arrivals），自洽、无需外部实验。
  rel_gain        : gain / e2e_A0（相对提升百分比），与 R221/R222 的 +2.6~3.1% **同口径可比**。

统计口径（**两种都给，分别标注**）：
  A) run-paired（n=5）：同一种子内按评测场景 rs 逐条配对 = R221/R222 当年的口径
     （5 次评测做配对、t=2.776、df=4）⇒ **只用于与旧结果做量级对照**。
     ⚠️ 该口径把同种子内的评测重复当独立样本，**不含训练种子间波动**，会低估不确定性。
  B) seed-level（n=5）：先在训练种子内对评测场景取均值，再跨种子配对 ⇒ **主判词口径**。

配对有效性前置检查：逐臂核对 rs 序列是否与对照臂逐位相同；不同则**拒绝配对**并报错，
不静默降级为独立样本比较。
"""
from __future__ import annotations

import json
import math
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "logs" / "r224_runs"
OUT = ROOT / "logs" / "r224_aggregate.json"

MAIN = "aos_cqf"          # 与 r222 的 MAIN 一致（端到端成功数主口径）
COL_MAIN = "phi0.75_aligned"
COL_ANCHOR = "phi0_anchor"
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571,
        6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228}


def t975(df: int) -> float:
    return T975.get(df, 1.96)


def cell_series(rec: dict, col: str):
    """返回 (rs 列表, e2e 列表, arrivals 列表)；异常返回 (None, None, None)。"""
    cell = rec.get("eval", {}).get(col)
    if not isinstance(cell, list):
        return None, None, None
    rs, vals, arr = [], [], []
    for r in cell:
        if not isinstance(r, dict):
            return None, None, None
        v = r.get("e2e_success", {}).get(MAIN)
        if v is None:
            return None, None, None
        rs.append(r.get("rs"))
        vals.append(float(v))
        arr.append(float(r.get("n_arrivals_tsn", float("nan"))))
    return rs, vals, arr


def mean_ci(xs):
    n = len(xs)
    if n == 0:
        return None
    m = sum(xs) / n
    if n < 2:
        return {"n": n, "mean": m, "sd": None, "t": None, "halfwidth": None,
                "ci": [m, m], "ci_contains_zero": True,
                "ci_lower_gt_zero": m > 0, "ci_upper_lt_zero": m < 0}
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1))
    hw = t975(n - 1) * sd / math.sqrt(n)
    return {"n": n, "mean": m, "sd": sd, "t": t975(n - 1), "halfwidth": hw,
            "ci": [m - hw, m + hw],
            "ci_contains_zero": (m - hw) <= 0.0 <= (m + hw),
            "ci_lower_gt_zero": (m - hw) > 0.0,
            "ci_upper_lt_zero": (m + hw) < 0.0}


def spearman(xs, ys):
    def rank(a):
        order = sorted(range(len(a)), key=lambda i: a[i])
        r = [0.0] * len(a)
        for pos, i in enumerate(order):
            r[i] = float(pos)
        return r
    rx, ry = rank(xs), rank(ys)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
    return (num / den) if den else float("nan")


def load_runs():
    recs = {}
    if not RUNS.exists():
        return recs
    for fp in sorted(RUNS.glob("*.json")):
        try:
            rec = json.loads(fp.read_text(encoding="utf-8"))
        except Exception as e:
            print("  ⚠️ 跳过无法解析的文件 %s（%s）" % (fp.name, type(e).__name__))
            continue
        recs[(rec.get("kind"), round(float(rec.get("sigma_nominal", -1)), 3),
              int(rec.get("seed", -1)))] = rec
    return recs


def main():
    recs = load_runs()
    if not recs:
        print("[R224-agg] logs/r224_runs/ 里没有可用记录")
        return
    seeds = sorted({k[2] for k in recs})
    sigmas = sorted({k[1] for k in recs if k[0] == "A1"})
    a0_seeds = sorted({k[2] for k in recs if k[0] == "A0"})
    print("[R224-agg] 读入 %d 条 ｜ A0 种子 %s ｜ A1 的 sigma 点 %s"
          % (len(recs), a0_seeds, sigmas))

    out = {"probe": "R224 independent aggregation",
           "source": "logs/r224_runs/*.json",
           "main_key": MAIN, "col_main": COL_MAIN, "col_anchor": COL_ANCHOR,
           "seeds_present": seeds, "sigmas_present": sigmas,
           "per_sigma": {}, "pairing": {}, "norm_defs": {
               "capture_prereg": "(e2e_A1-e2e_A0)/(e2e_anchor-e2e_A0)  —— 分母实测为负，退化，仅留档",
               "capture_gap": "gain/(arrivals_A0 - e2e_A0)  —— 未服务缺口的补回比例",
               "rel_gain": "gain/e2e_A0  —— 相对提升，与 R221/R222 的 % 同口径"},
           "generated_at": datetime.now().isoformat(timespec="seconds")}

    print()
    print("  %-6s %-5s %-9s %-9s %-16s %-9s %-9s %-9s" %
          ("sigma", "n", "gain(A)", "gain(B)", "gain(B) 95%CI", "rel%",
           "gapcap", "prereg"))
    gB, cGap, cRel, xs = [], [], [], []
    for sg in sigmas:
        ps_mean, ps_gap, ps_rel, ps_pre, run_paired, s_hat, miss = [], [], [], [], [], [], []
        denom_prereg = []
        pairing_ok = True
        for sd in seeds:
            r1 = recs.get(("A1", sg, sd))
            r0 = recs.get(("A0", 0.0, sd))
            if r1 is None or r0 is None:
                miss.append(sd)
                continue
            if r1.get("realized_sigma") is not None:
                s_hat.append(float(r1["realized_sigma"]))
            rs1, e1, ar1 = cell_series(r1, COL_MAIN)
            rs0, e0, ar0 = cell_series(r0, COL_MAIN)
            if e1 is None or e0 is None or ar0 is None:
                miss.append(sd)
                continue
            if rs1 != rs0:                       # 配对前置检查
                pairing_ok = False
                out["pairing"]["sigma_%.2f_seed%d" % (sg, sd)] = {
                    "rs_A1": rs1, "rs_A0": rs0, "status": "MISMATCH -> 拒绝配对"}
                continue
            _rsa, ea, _ara = cell_series(r0, COL_ANCHOR)

            d = [a - b for a, b in zip(e1, e0)]
            run_paired.extend(d)
            ps_mean.append(sum(d) / len(d))
            # 未服务缺口（对照臂）：arrivals - e2e
            gaps = [a - b for a, b in zip(ar0, e0)]
            ps_gap.append((sum(d) / len(d)) / (sum(gaps) / len(gaps))
                          if sum(gaps) > 0 else float("nan"))
            base = sum(e0) / len(e0)
            ps_rel.append((sum(d) / len(d)) / base if base else float("nan"))
            if ea is not None:
                dn = sum(ea) / len(ea) - base
                denom_prereg.append(dn)
                if dn:
                    ps_pre.append((sum(d) / len(d)) / dn)

        def clean(v):
            return [x for x in v if not math.isnan(x)]

        aggB = mean_ci(ps_mean)
        aggA = mean_ci(run_paired)
        aggGap = mean_ci(clean(ps_gap))
        aggRel = mean_ci(clean(ps_rel))
        aggPre = mean_ci(clean(ps_pre))
        out["per_sigma"]["%.2f" % sg] = {
            "realized_sigma_mean": round(sum(s_hat) / len(s_hat), 4) if s_hat else None,
            "seeds_available": len(ps_mean), "seeds_missing": miss,
            "pairing_ok": pairing_ok,
            "gain_seedlevel_B": aggB, "gain_runpaired_A": aggA,
            "capture_gap_seedlevel": aggGap,
            "rel_gain_seedlevel": aggRel,
            "capture_prereg_seedlevel": aggPre,
            "prereg_denominator_mean": (round(sum(denom_prereg) / len(denom_prereg), 1)
                                        if denom_prereg else None),
            "prereg_degenerate": bool(denom_prereg and
                                      (sum(denom_prereg) / len(denom_prereg)) <= 0),
        }
        if aggB:
            gB.append(aggB["mean"]); xs.append(sg)
        if aggGap:
            cGap.append(aggGap["mean"])
        if aggRel:
            cRel.append(aggRel["mean"])
        print("  %-6.2f %-5d %-9s %-9s %-16s %-9s %-9s %-9s" % (
            sg, len(ps_mean),
            ("%.1f" % aggA["mean"]) if aggA else "n/a",
            ("%.1f" % aggB["mean"]) if aggB else "n/a",
            ("[%.1f, %.1f]" % tuple(aggB["ci"])) if aggB else "n/a",
            ("%.2f" % (100 * aggRel["mean"])) if aggRel else "n/a",
            ("%.4f" % aggGap["mean"]) if aggGap else "n/a",
            ("%.4f" % aggPre["mean"]) if aggPre else "n/a"))

    rho_g = spearman(xs, gB) if len(xs) > 1 else float("nan")
    rho_c = spearman(xs, cGap) if len(cGap) > 1 else float("nan")
    rho_r = spearman(xs, cRel) if len(cRel) > 1 else float("nan")
    top = "%.2f" % max(sigmas) if sigmas else None
    topB = (out["per_sigma"].get(top, {}) or {}).get("gain_seedlevel_B") if top else None
    verdicts = {
        "V-C1_rho_gain_seedlevel": round(rho_g, 3) if not math.isnan(rho_g) else None,
        "V-C1_pass": bool(not math.isnan(rho_g) and rho_g <= -0.8),
        "V-C3_rho_capture_seedlevel": round(rho_c, 3) if not math.isnan(rho_c) else None,
        "V-C3_pass": bool(not math.isnan(rho_c) and rho_c <= -0.8),
        "V-C3b_rho_relgain_seedlevel": round(rho_r, 3) if not math.isnan(rho_r) else None,
        "V-C2_at_top_sigma_ci_contains_zero": (topB or {}).get("ci_contains_zero"),
        "V-C2_pass": bool((topB or {}).get("ci_contains_zero") is True),
        "sigma0_gain_significant": (out["per_sigma"].get("0.00", {})
                                    .get("gain_seedlevel_B") or {}).get("ci_lower_gt_zero"),
    }
    out["verdicts"] = verdicts
    out["note"] = (
        "V-C1/V-C2/V-C3 用 seed-level（主口径）；run-paired 仅作与 R221/R222 的**量级**对照，"
        "该口径不含训练种子间波动、会低估不确定性。capture_prereg 若 prereg_degenerate 为真，"
        "**不得采用**（分母为负）。V-I（分层交互项）**不在本数据内**：2x2 需要网关排序开/关这一维，"
        "eval_cell 不提供该开关，也不暂存到达轨迹，且本工具不保存策略检查点；须另做"
        "「轨迹暂存＋离线重放」的独立探针。")
    OUT.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print()
    print("[R224-agg] verdicts: %s" % json.dumps(verdicts, ensure_ascii=False))
    print("[R224-agg] 缺失种子：%s"
          % json.dumps({k: v["seeds_missing"] for k, v in out["per_sigma"].items()
                        if v["seeds_missing"]}, ensure_ascii=False))
    print("[R224-agg] 预注册分母为负（退化）的 σ 点：%s"
          % ([k for k, v in out["per_sigma"].items() if v["prereg_degenerate"]] or "无"))
    print("[R224-agg] log -> %s" % OUT)


if __name__ == "__main__":
    main()
