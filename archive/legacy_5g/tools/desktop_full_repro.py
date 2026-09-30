"""Desktop full reproduction orchestrator (R66, 2026-08-04).

独立长时任务编排器: 按影响排序串联五个阶段, 每阶段独立日志 + 断点续跑。
沙箱无法承载多小时任务, 本程序设计为在桌面双击 archive/legacy_5g/launchers/run_full_repro_r66.bat
(或经计划任务) 独立运行。

阶段:
  stage0_env        环境快照 (python/torch 版本)
  stage1_calibration 校准轨全流水线 Fig.5-12 (1000sf x 10runs, ~12h)
                     与 reproduction/entrypoints/run_all.bat 同命令, 显式 --config-track calibration
  stage2_fidelity_rl 忠实轨 RL 训练 4 模型 (--fidelity-rl, per-step 字面更新,
                      显著慢于批量训练; episodes 可用环境变量 FIDELITY_EPISODES
                      覆盖, 默认 300)
  stage3_control     双轨全量对照 extensions/legacy_5g/tools/fidelity_track_control.py
                     (1000sf x 3runs; 若 4 个 _fidelity 模型齐全用 agent 轨,
                      否则退回 static)
  stage4_fidelity_full 忠实轨全图 Fig.5-12 (生成 fidelity 结果包和图表)
  stage5_verify_fidelity reproduction/entrypoints/verify_results.py 验证 fidelity 结果包和图表

状态: artifacts/legacy_5g/logs/full_repro_r66/state.json 记录已完成阶段, 重跑自动跳过。
日志: artifacts/legacy_5g/logs/full_repro_r66/stage<N>_<name>.log + orchestrator.log
"""
from __future__ import annotations

import sys as _repo_sys
from pathlib import Path as _RepoPath
_REPO_ROOT = _RepoPath(__file__).resolve().parents[3]
for _path in (_REPO_ROOT, _REPO_ROOT / "extensions/legacy_5g/tools", _REPO_ROOT / "archive/legacy_5g/tools"):
    if str(_path) not in _repo_sys.path:
        _repo_sys.path.insert(0, str(_path))
from extensions.legacy_5g.paths import tool_path

import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
LOG_DIR = ROOT / "artifacts/legacy_5g/logs" / "full_repro_r66"
STATE_FILE = LOG_DIR / "state.json"

FIDELITY_EPISODES = int(os.environ.get("FIDELITY_EPISODES", "300"))

FIDELITY_MODELS = [
    ROOT / "artifacts/legacy_5g/models" / f"cmappo_{sc}_{dist}_fidelity.pt"
    for sc in ("light", "heavy") for dist in ("beta", "poisson")
]


def log(msg: str) -> None:
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{stamp}] {msg}"
    print(line, flush=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    with (LOG_DIR / "orchestrator.log").open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def load_state() -> dict:
    if STATE_FILE.exists():
        return json.loads(STATE_FILE.read_text(encoding="utf-8"))
    return {"completed": []}


def save_state(state: dict) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    STATE_FILE.write_text(json.dumps(state, indent=2), encoding="utf-8")


def fidelity_models_ready() -> bool:
    """Require fidelity checkpoints plus the declared training contract."""
    for model_path in FIDELITY_MODELS:
        metadata_path = Path(f"{model_path}.metadata.json")
        if not model_path.exists() or not metadata_path.exists():
            return False
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return False
        if metadata.get("config_track") != "fidelity":
            return False
        if metadata.get("training_episodes") != FIDELITY_EPISODES:
            return False
    return True


def run_stage(name: str, cmd: list[str], state: dict, dry_run: bool) -> bool:
    """Run one stage; returns True if completed (now or previously)."""
    if name in state["completed"]:
        log(f"[{name}] 已完成, 跳过 (断点续跑)")
        return True
    log(f"[{name}] 启动: {' '.join(str(c) for c in cmd)}")
    if dry_run:
        log(f"[{name}] dry-run, 不执行")
        return True
    stage_log = LOG_DIR / f"{name}.log"
    t0 = datetime.now()
    with stage_log.open("w", encoding="utf-8") as lf:
        lf.write(f"# {name}\n# cmd: {' '.join(str(c) for c in cmd)}\n")
        lf.write(f"# start: {t0.isoformat(timespec='seconds')}\n")
        lf.flush()
        proc = subprocess.run(
            [str(c) for c in cmd], cwd=str(ROOT),
            stdout=lf, stderr=subprocess.STDOUT,
        )
    dt = datetime.now() - t0
    if proc.returncode == 0:
        state["completed"].append(name)
        save_state(state)
        log(f"[{name}] 成功, 耗时 {dt}")
        return True
    log(f"[{name}] 失败 (exit={proc.returncode}), 耗时 {dt}; 详见 {stage_log}")
    return False


def stage0_cmd() -> list[str]:
    return [sys.executable, "-c",
            "import sys; print(sys.version); "
            "import numpy, torch; print('numpy', numpy.__version__); "
            "print('torch', torch.__version__); "
            "print('cuda', torch.cuda.is_available())"]


def stage1_cmd() -> list[str]:
    # 与 reproduction/entrypoints/run_all.bat 完全一致的全量配置, 显式标注 calibration 轨 (GAP-1)
    # R70 (2026-08-21): 移除陈旧的 psfp_metered/stratified_frame 显式覆盖
    # (R68b 已采纳 queue_occupied), 并切换到 R70 生产 profile fig910_aos_tail
    # (queue_occupied + stratified_with_tail 标定尾部)。
    return [
        sys.executable, "-u", "reproduction/entrypoints/generate_paper_figures_v2.py",
        "--mode", "all",
        "--figures", "5-12",
        "--num-subframes", "1000",
        "--eval-runs", "10",
        "--tsn-trials", "10",
        "--injection-counts",
        "5000,10000,15000,20000,25000,30000,35000,40000,45000,50000,55000,60000",
        "--fig910-assumption-profile", "fig910_aos_tail",
        "--fig67-assumption-profile", "paper_public",
        # R117 (2026-08-28): 生产 fig6/7 协议 = static (R68e/R102/R116),
        # 缺省 agent 轨会切换 fig6_7 段语义, 与登记值不一致.
        "--fig67-track", "static",
        "--config-track", "calibration",
        "--train-episodes", "300",
        "--train-eval-runs", "10",
        "--seed", "42",
    ]


def stage2_cmd() -> list[str]:
    return [
        sys.executable, "-u", "reproduction/entrypoints/train_cmappo_aligned.py",
        "--fidelity-rl",
        "--episodes", str(FIDELITY_EPISODES),
        "--subframes", "1000",
        "--profile", "paper_public",
        "--seed", "42",
    ]


def stage3_cmd() -> list[str]:
    track = "agent" if fidelity_models_ready() else "static"
    log(f"[stage3_control] _fidelity 模型齐全={track == 'agent'}, 使用 track={track}")
    return [
        sys.executable, "-u", "extensions/legacy_5g/tools/fidelity_track_control.py",
        "--subframes", "1000",
        "--runs", "3",
        "--track", track,
        "--out", str(LOG_DIR / "fidelity_track_control_full.json"),
    ]


def stage4_cmd() -> list[str]:
    # R70 (2026-08-21): 同 stage1, 移除陈旧覆盖并切换 fig910_aos_tail。
    return [
        sys.executable, "-u", "reproduction/entrypoints/generate_paper_figures_v2.py",
        "--mode", "all",
        "--figures", "5-12",
        "--num-subframes", "1000",
        "--eval-runs", "10",
        "--tsn-trials", "10",
        "--injection-counts",
        "5000,10000,15000,20000,25000,30000,35000,40000,45000,50000,55000,60000",
        "--fig910-assumption-profile", "fig910_aos_tail",
        "--fig67-assumption-profile", "paper_public",
        # R117 (2026-08-28): 生产 fig6/7 协议 = static (R68e/R102/R116),
        # 缺省 agent 轨会切换 fig6_7 段语义, 与登记值不一致.
        "--fig67-track", "static",
        "--config-track", "fidelity",
        "--results-file", "paper_figures_results_fidelity.pkl",
        "--output-dir", "figures_fidelity",
        "--train-episodes", "300",
        "--train-eval-runs", "10",
        "--seed", "42",
    ]


def stage5_cmd() -> list[str]:
    return [
        sys.executable, "-u", "reproduction/entrypoints/verify_results.py",
        "--results-file", "artifacts/legacy_5g/results/paper_figures_results_fidelity.pkl",
        "--figures-dir", "figures_fidelity",
    ]


def main() -> int:
    dry_run = "--dry-run" in sys.argv
    log("=" * 68)
    log("Uplink_5G_TSN 桌面全量复现编排器 (R66) " + ("[DRY-RUN]" if dry_run else ""))
    log(f"  项目根: {ROOT}")
    log(f"  日志目录: {LOG_DIR}")
    log(f"  FIDELITY_EPISODES={FIDELITY_EPISODES}")
    state = load_state()

    if "stage2_fidelity_rl" in state["completed"] and not fidelity_models_ready():
        log("[fidelity] 旧 checkpoint 或训练元数据不完整, 重置 stage2-stage4")
        state["completed"] = [
            name for name in state["completed"]
            if name not in {
                "stage2_fidelity_rl",
                "stage3_control",
                "stage4_fidelity_full",
                "stage5_verify_fidelity",
                "stage4_verify",
            }
        ]
        if not dry_run:
            save_state(state)

    stages = [
        ("stage0_env", stage0_cmd),
        ("stage1_calibration", stage1_cmd),
        ("stage2_fidelity_rl", stage2_cmd),
        ("stage3_control", stage3_cmd),
        ("stage4_fidelity_full", stage4_cmd),
        ("stage5_verify_fidelity", stage5_cmd),
    ]
    for name, cmd_fn in stages:
        try:
            ok = run_stage(name, cmd_fn(), state, dry_run)
        except Exception as e:  # noqa: BLE001
            log(f"[{name}] 异常: {e!r}")
            return 1
        if not ok:
            log(f"中止于 {name}。修复后重跑本脚本即可从断点续跑。")
            return 1
    log("全部阶段完成。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
