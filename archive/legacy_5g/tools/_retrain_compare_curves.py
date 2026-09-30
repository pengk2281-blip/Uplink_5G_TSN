# -*- coding: utf-8 -*-
"""R124 probe 2: compare post-retrain Fig.11/12 curves (calibration) vs pre-retrain backup."""

import sys as _repo_sys
from pathlib import Path as _RepoPath
_REPO_ROOT = _RepoPath(__file__).resolve().parents[3]
for _path in (_REPO_ROOT, _REPO_ROOT / "extensions/legacy_5g/tools", _REPO_ROOT / "archive/legacy_5g/tools"):
    if str(_path) not in _repo_sys.path:
        _repo_sys.path.insert(0, str(_path))
from extensions.legacy_5g.paths import tool_path
import pickle
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

OLD = ROOT / "artifacts/legacy_5g/results" / "backup_pre_retrain_r114fix" / "paper_figures_results.pkl"
NEW = ROOT / "artifacts/legacy_5g/results" / "paper_figures_results_retrain_cal.pkl"
CASES = [("light", "beta"), ("light", "poisson"), ("heavy", "beta"), ("heavy", "poisson")]


def load(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def last10_mean(seq):
    return st.mean(seq[-10:])


def max_abs_diff(a, b):
    return max(abs(x - y) for x, y in zip(a, b))


old = load(OLD)
new = load(NEW)
of, nf = old["fig11_12"], new["fig11_12"]

print(f"{'case':<16} {'CMA-PPO final old->new':>30} {'DDQN final old->new':>30} {'max|dCMA|':>10} {'max|dDDQN|':>10}")
worst = 0.0
for scen, dist in CASES:
    oc, nc = of[scen][dist], nf[scen][dist]
    ocr, ncr = oc["cmappo_rewards"], nc["cmappo_rewards"]
    odr, ndr = oc["ddqn_rewards"], nc["ddqn_rewards"]
    f_oc, f_nc = last10_mean(ocr), last10_mean(ncr)
    f_od, f_nd = last10_mean(odr), last10_mean(ndr)
    m_c = max_abs_diff(ocr, ncr) if len(ocr) == len(ncr) else float("nan")
    m_d = max_abs_diff(odr, ndr) if len(odr) == len(ndr) else float("nan")
    worst = max(worst, abs(f_nc - f_oc), abs(f_nd - f_od))
    print(f"{scen + '_' + dist:<16} {f_oc:9.1f} -> {f_nc:9.1f} ({f_nc - f_oc:+8.1f})  "
          f"{f_od:9.1f} -> {f_nd:9.1f} ({f_nd - f_od:+8.1f})  {m_c:10.1f} {m_d:10.1f}")
    print(f"{'':<16} old summary cmappo_final_mean={oc['training_summary']['cmappo_final_mean']:.1f} -> "
          f"new {nc['training_summary']['cmappo_final_mean']:.1f} | "
          f"old ddqn_final_mean={odr and oc['training_summary']['ddqn_final_mean']:.1f} -> "
          f"new {ndr and nc['training_summary']['ddqn_final_mean']:.1f}")
print(f"\nmax |final diff| (CMA-PPO or DDQN) = {worst:.2f}")