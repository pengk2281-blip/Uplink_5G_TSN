# -*- coding: utf-8 -*-
"""R224 独立聚合器 —— 从逐条落盘文件重算判词（**设计无关**：hash 抽稀 / A 周期核算）。

为什么不用跑批代码自带的汇总：
    ① 它把 `eval[col]` 当成 dict（写成 `.get("e2e_runs")`），而 `r174.eval_cell` 返回的是
       **逐次记录的 list[dict]** ⇒ 会在 30 次训练后 AttributeError（已实测）；
    ② 它的区间字段只判 (gm-hl)>0，无法表达「区间含 0」；
    ③ 它只支持 hash 设计（A 设计走的是 φ 与动态评测列）。
    判词一律以本脚本为准。

两种设计：
  hash_thinning    ：键＝sigma（名义抽稀份额），列＝phi0.75_aligned / phi0_anchor
  periodic_accounting（A）：键＝phi（周期设备占比，σ ≡ 事件流占比），列＝phiMAIN / phiRAND

统计口径：
  A) run-paired（n=5）：同一种子内按评测场景 rs 逐条配对 = R221/R222 当年的口径
     ⇒ **只用于与旧结果做量级对照**（它不含训练种子间波动、会低估不确定性）。
  B) seed-level（n=5）：先在某训练种子内对评测场景取均值，再跨训练种子配对 ⇒ **主判词口径**。

配对前置检查：逐臂核对 rs 序列是否与对照臂逐位相同；不同则**拒绝配对**并报错，不静默降级。

归一化（三套并存，退化的那套只留档）：
  capture_prereg : (e2e_A1−e2e_A0)/(e2e_anchor−e2e_A0) —— **分母实测为负，退化**（φ=0 锚点是更差的
                   配置而非可达上界；R222 自带数据即 −314.6），有 anchor 列时才算并标 degenerate。
  capture_gap    : gain/(n_arrivals_tsn(A0) − e2e_A0) —— 「对照配置中未及时送达的那部分被补回多少」，分母恒正。
  rel_gain       : gain/e2e_A0 —— 与 R221/R222 的 +2.6~3.1% 同口径可比。
"""
from __future__ import annotations

import sys as _repo_sys
from pathlib import Path as _RepoPath
_REPO_ROOT = _RepoPath(__file__).resolve().parents[3]
for _path in (_REPO_ROOT, _REPO_ROOT / "extensions/legacy_5g/tools", _REPO_ROOT / "archive/legacy_5g/tools"):
    if str(_path) not in _repo_sys.path:
        _repo_sys.path.insert(0, str(_path))
from extensions.legacy_5g.paths import tool_path

import argparse
import json
import math
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
MAIN = "aos_cqf"          # 与 r222 的 MAIN 一致
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571,
        6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228}


def t975(df):
    return T975.get(df, 1.96)


def cell_series(rec, col):
    """返回 (rs, e2e, arrivals)；异常返回 (None, None, None)。"""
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
        return {"n": n, "mean": m, "sd": None, "halfwidth": None, "ci": [m, m],
                "ci_contains_zero": True, "ci_lower_gt_zero": m > 0}
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1))
    hw = t975(n - 1) * sd / math.sqrt(n)
    return {"n": n, "mean": m, "sd": sd, "halfwidth": hw, "ci": [m - hw, m + hw],
            "ci_contains_zero": (m - hw) <= 0.0 <= (m + hw),
            "ci_lower_gt_zero": (m - hw) > 0.0}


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


def load_runs(d):
    recs = {}
    if not d.exists():
        return recs
    for fp in sorted(d.glob("*.json")):
        try:
            rec = json.loads(fp.read_text(encoding="utf-8"))
        except Exception as e:
            print("  ⚠️ 跳过无法解析：%s（%s）" % (fp.name, type(e).__name__))
            continue
        key_val = rec.get("sigma_nominal", -1) if rec.get("gate_mode", "hash") == "hash" \
            else rec.get("phi", -1)
        recs[(rec.get("kind"), round(float(key_val), 3), int(rec.get("seed", -1)))] = rec
    return recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", default="artifacts/legacy_5g/logs/r224_runs")
    ap.add_argument("--ctrl-dir", default="", help="对照(A0)所在目录；默认同 --runs-dir")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    trt_d = (ROOT / args.runs_dir) if not Path(args.runs_dir).is_absolute() else Path(args.runs_dir)
    ctrl_d = ((ROOT / args.ctrl_dir) if not Path(args.ctrl_dir).is_absolute() else Path(args.ctrl_dir)) \
        if args.ctrl_dir else trt_d
    trt, ctrl = load_runs(trt_d), load_runs(ctrl_d)
    if not trt:
        print("[agg] %s 无记录" % trt_d)
        return

    # ---- 列名自动识别 ----
    sample = next(iter(trt.values()))
    cols = list(sample.get("eval", {}).keys())
    col_main = "phiMAIN" if "phiMAIN" in cols else "phi0.75_aligned"
    col_alt = "phiRAND" if "phiRAND" in cols else None
    col_anchor = "phi0_anchor" if "phi0_anchor" in cols else None
    design = sample.get("design", "hash_thinning")
    key_name = "sigma" if sample.get("gate_mode", "hash") == "hash" else "phi"
    out_fp = (ROOT / args.out) if args.out else trt_d.parent / ("%s_aggregate.json" % trt_d.name)

    pts = sorted({k[1] for k in trt if k[0] == "A1"})
    seeds = sorted({k[2] for k in trt})
    print("[agg] 目录 %s ｜ 设计 %s ｜ 主列 %s" % (trt_d.name, design, col_main))
    if col_alt:
        print("      辅助列 %s（相位模式稳健性）｜ 锚列 %s" % (col_alt, col_anchor or "无"))
    print("      读入 %d 条 ｜ %s 点 %s ｜ 种子 %s" % (len(trt), key_name, pts, seeds))

    out = {"probe": "R224 independent aggregation", "design": design,
           "runs_dir": trt_d.name, "ctrl_dir": ctrl_d.name,
           "key_field": key_name, "col_main": col_main, "col_alt": col_alt,
           "col_anchor": col_anchor, "main_key": MAIN,
           "per_point": {}, "pairing": {},
           "norm_defs": {
               "capture_prereg": "(e2e_A1-e2e_A0)/(e2e_anchor-e2e_A0) —— 分母实测为负，退化留档",
               "capture_gap": "gain/(arrivals_A0-e2e_A0) —— 未服务缺口补回比例",
               "rel_gain": "gain/e2e_A0 —— 相对提升，与 R221/R222 的 % 同口径"},
           "generated_at": datetime.now().isoformat(timespec="seconds")}

    print()
    print("  %-7s %-4s %-9s %-8s %-9s %-16s %-8s %-8s %-9s %-9s" %
          (key_name, "n", "sigma_hat", "A0", "gain(B)", "gain(B) 95%CI", "rel%",
           "gapcap", "waste_A1", "effpen"))
    gB, gapc, relc, xs, shat_l = [], [], [], [], []
    for pt in pts:
        ps_mean, ps_gap, ps_rel, ps_pre, run_paired = [], [], [], [], []
        a0_means, w1, eff1, shats, miss, pairing_ok = [], [], [], [], [], True
        nper = []
        for sd in seeds:
            r1 = trt.get(("A1", pt, sd))
            # hash 设计的 A0 是全 sigma 共用的一次训练（键 0.0）；A 设计的 A0 依赖 φ
            a0_pt = 0.0 if sample.get("gate_mode", "hash") == "hash" else pt
            r0 = ctrl.get(("A0", round(a0_pt, 3), sd))
            if r1 is None or r0 is None:
                miss.append(sd)
                continue
            if r1.get("realized_sigma") is not None:
                shats.append(float(r1["realized_sigma"]))
            if r1.get("periodic_devices") is not None:
                nper.append(r1["periodic_devices"])
            rs1, e1, _ = cell_series(r1, col_main)
            rs0, e0, ar0 = cell_series(r0, col_main)
            if e1 is None or e0 is None or ar0 is None:
                miss.append(sd)
                continue
            if rs1 != rs0:
                pairing_ok = False
                out["pairing"]["%s_%.2f_seed%d" % (key_name, pt, sd)] = {
                    "rs_A1": rs1, "rs_A0": rs0, "status": "MISMATCH -> 拒绝配对"}
                continue
            d = [a - b for a, b in zip(e1, e0)]
            run_paired.extend(d)
            ps_mean.append(sum(d) / len(d))
            a0_means.append(sum(e0) / len(e0))
            gaps = [a - b for a, b in zip(ar0, e0)]
            if sum(gaps) > 0:
                ps_gap.append((sum(d) / len(d)) / (sum(gaps) / len(gaps)))
            base = sum(e0) / len(e0)
            if base:
                ps_rel.append((sum(d) / len(d)) / base)
            w1.append(float(r1.get("shaping", {}).get("waste_sum", float("nan"))))
            calls = max(1, int(r1.get("shaping", {}).get("calls", 1)))
            eff1.append(float(r1.get("lam", 0.5)) * w1[-1] / calls)
            if col_anchor:
                _, ea, _ = cell_series(r0, col_anchor)
                if ea is not None:
                    dn = sum(ea) / len(ea) - base
                    if dn:
                        ps_pre.append((sum(d) / len(d)) / dn)

        def clean(v):
            return [x for x in v if not math.isnan(x)]

        aggB, aggA = mean_ci(ps_mean), mean_ci(run_paired)
        aggG, aggR, aggP = mean_ci(clean(ps_gap)), mean_ci(clean(ps_rel)), mean_ci(clean(ps_pre))
        sm = sum(shats) / len(shats) if shats else None
        out["per_point"]["%.2f" % pt] = {
            "seeds_available": len(ps_mean), "seeds_missing": miss, "pairing_ok": pairing_ok,
            "realized_sigma_mean": round(sm, 4) if sm is not None else None,
            "periodic_devices": (nper[0] if nper else None),
            "a0_e2e_mean": round(sum(a0_means) / len(a0_means), 1) if a0_means else None,
            "gain_seedlevel_B": aggB, "gain_runpaired_A": aggA,
            "capture_gap_seedlevel": aggG, "rel_gain_seedlevel": aggR,
            "capture_prereg_seedlevel": aggP,
            "waste_mean_A1": round(sum(w1) / len(w1), 1) if w1 else None,
            "eff_pen_mean": round(sum(eff1) / len(eff1), 5) if eff1 else None,
        }
        if aggB:
            gB.append(aggB["mean"]); xs.append(pt)
            if sm is not None:
                shat_l.append(sm)
        if aggG:
            gapc.append(aggG["mean"])
        if aggR:
            relc.append(aggR["mean"])
        print("  %-7.2f %-4d %-9s %-8s %-9s %-16s %-8s %-8s %-9s %-9s" % (
            pt, len(ps_mean),
            ("%.4f" % sm) if sm is not None else "n/a",
            ("%.0f" % out["per_point"]["%.2f" % pt]["a0_e2e_mean"])
            if a0_means else "n/a",
            ("%.1f" % aggB["mean"]) if aggB else "n/a",
            ("[%.1f, %.1f]" % tuple(aggB["ci"])) if aggB else "n/a",
            ("%.2f" % (100 * aggR["mean"])) if aggR else "n/a",
            ("%.4f" % aggG["mean"]) if aggG else "n/a",
            ("%.0f" % out["per_point"]["%.2f" % pt]["waste_mean_A1"])
            if w1 else "n/a",
            ("%.5f" % out["per_point"]["%.2f" % pt]["eff_pen_mean"]) if eff1 else "n/a"))

    rho_g = spearman(xs, gB) if len(xs) > 1 else float("nan")
    rho_gap = spearman(xs, gapc) if len(gapc) > 1 else float("nan")
    rho_rel = spearman(xs, relc) if len(relc) > 1 else float("nan")
    out["verdicts"] = {
        "rho_gain": round(rho_g, 3) if not math.isnan(rho_g) else None,
        "rho_gain_le_-0.8": bool(not math.isnan(rho_g) and rho_g <= -0.8),
        "rho_capture_gap": round(rho_gap, 3) if not math.isnan(rho_gap) else None,
        "rho_rel_gain": round(rho_rel, 3) if not math.isnan(rho_rel) else None,
        "note": ("单调性按**点序号**（即 σ 或 φ 的递增序）计算；对 A 设计，点序＝φ 递增 ⇒ σ̂ 递减。"
                 "V-C2/σ=1 与 V-A2 的端点结论需单看端点区间。"),
    }
    out["note"] = ("A 设计：键是 φ（周期设备占比），σ̂ 是**实测到达份额**，两者不等；"
                   "waste_A1/effpen 是**重放侧可见拥塞**的诊断，必须随结果一起报（它是机制不是瑕疵）。"
                   if key_name == "phi" else
                   "hash 设计已判定双变量混淆（σ 同时改信息量与惩罚尺度），仅作留档。")
    out_fp.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print()
    print("[agg] verdicts: %s" % json.dumps(out["verdicts"], ensure_ascii=False))
    print("[agg] 缺失种子：%s" % json.dumps(
        {k: v["seeds_missing"] for k, v in out["per_point"].items() if v["seeds_missing"]},
        ensure_ascii=False))
    print("[agg] log -> %s" % out_fp)


if __name__ == "__main__":
    main()
