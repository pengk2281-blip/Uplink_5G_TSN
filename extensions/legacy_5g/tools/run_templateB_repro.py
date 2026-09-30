"""G9 one-click reproduction driver for the template-B evidence chain (R170-R193).

Standard G9 (docs/design/legacy_5g/TCCN_positive_contribution_standard.md): a run_all-style new
protocol chain  data generation -> (optional training) -> e2e -> figures ->
claim-number cross-check , with a --fast smoke mode.  This driver executes the
audit probes in dependency order, snapshots every log it is about to overwrite
into artifacts/legacy_5g/logs/backup_repro_<ts>/, and reports per-step PASS/FAIL so a submission can
point at one command plus the generated appendix (repro time table, figures).

Modes:
  python extensions/legacy_5g/tools/run_templateB_repro.py            # full chain (R175 train NOT run)
  python extensions/legacy_5g/tools/run_templateB_repro.py --with-r175-train   # also retrains R175 models (~2.7h/model x2)
  python extensions/legacy_5g/tools/run_templateB_repro.py --fast      # smoke grids of every probe
  python extensions/legacy_5g/tools/run_templateB_repro.py --list      # list steps
  python extensions/legacy_5g/tools/run_templateB_repro.py --steps r173,r178  # subset by id

Policy:
  - R175 training is off by default; when the two budget checkpoints exist the
    step degrades to a metadata/model-presence verification, otherwise it
    reports SKIP with a clear message.
  - Model-dependent steps (MODEL_DEPS below: the agent-track CMA-PPO
    checkpoints are not part of the git distribution) degrade to verify-only
    when any listed checkpoint is absent: the archived evidence log (which IS
    distributed) is validated instead of re-running, and the step reports
    PASS (verify-only).  With the checkpoints present the steps run normally.
  - --with-r175-train retrains BOTH budget models in parallel (full episodes,
    wall ~2.7 h/model observed, total ~5.4-6 h incl. the built-in eval).  It
    is rejected together with --fast because a smoke retrain would overwrite
    the official R175 checkpoints that feed r175verify/r175eval (evidence
    chain); the full run overwrites the checkpoints with a same-recipe
    retrain only when the user explicitly asks for it.
  - --fast runs each probe's own --smoke/--fast mini grid and RESTORES the
    archived logs afterwards (smoke must not corrupt the official JSONs).
  - Exit code 0 iff every run step that was attempted reports PASS.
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
import io
import json
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
PY = sys.executable or "python"

R175_CKPTS = [
    "artifacts/legacy_5g/models_budget_p1b/cmappo_heavy_beta_d6phi75_stg_budget.pt.metadata.json",
    "artifacts/legacy_5g/models_budget_p1b/cmappo_heavy_poisson_d6phi75_stg_budget.pt.metadata.json",
]

# Model checkpoints required to RE-RUN each agent-track step (ctrl production
# 20-dim + d6phi75_stg/d6phi50_stg 21-dim feature models for r174; calibration
# models for the f-EDF chain r188-r191; ctrl models for the G5 figure).  When
# any is missing the step degrades to verify-only (archived-log validation).
_MODEL_BASE_HEAVY = ["artifacts/legacy_5g/models/cmappo_heavy_beta.pt",
                     "artifacts/legacy_5g/models/cmappo_heavy_poisson.pt"]
_MODEL_BASE_ALL = _MODEL_BASE_HEAVY + ["artifacts/legacy_5g/models/cmappo_light_beta.pt",
                                       "artifacts/legacy_5g/models/cmappo_light_poisson.pt"]
MODEL_DEPS = {
    "r174": _MODEL_BASE_HEAVY + [
        "artifacts/legacy_5g/models/cmappo_heavy_beta_d6phi75_stg.pt",
        "artifacts/legacy_5g/models/cmappo_heavy_poisson_d6phi75_stg.pt",
        "artifacts/legacy_5g/models/cmappo_heavy_beta_d6phi50_stg.pt",
        "artifacts/legacy_5g/models/cmappo_heavy_poisson_d6phi50_stg.pt"],
    "r188": list(_MODEL_BASE_HEAVY),
    "r189": list(_MODEL_BASE_ALL),
    "r190": list(_MODEL_BASE_HEAVY),
    "r191": list(_MODEL_BASE_ALL),
    "fig-g5": list(_MODEL_BASE_HEAVY),
}

# Verify-only size floors (bytes).  The 4096 default rejects trivially-small
# or smoke-leftover logs for every current step; fig-g5's official paired-CI
# table is a compact-but-complete 3077 B (protocol + 2 scenarios x 5 seed
# cells + paired diffs), while its --smoke mini-grid (sf=40, seeds=[42]) is
# ~2.0 KB, so its floor is calibrated between the two.
VERIFY_MIN_BYTES = {"fig-g5": 2500}

# id -> (label, tool, extra-args(fast)->list, outputs, prereq-fn or None)
def _smoke_flag(fast: bool, flag: str = "--smoke") -> list:
    return [flag] if fast else []


def _no(fast: bool) -> list:
    return []


def _has(rel: str) -> bool:
    return (ROOT / rel).exists()


def _prereq_r175_ckpt() -> str | None:
    missing = [p for p in R175_CKPTS if not _has(p)]
    if missing:
        return "missing " + "; ".join(missing) + \
            " -> run --with-r175-train or keep the R175 checkpoints"
    return None


STEPS = [
    ("r170", "R170 load+phase control probe", "perturb_load_phase_control.py",
     lambda f: ["--fast"] if f else [],
     ["artifacts/legacy_5g/logs/perturb_load_phase_control.json"], None),
    ("r171", "R171 static mechanism re-check (5G)", "perturb_load_phase_mech_recheck.py",
     _smoke_flag, ["artifacts/legacy_5g/logs/perturb_load_phase_mech_recheck.json"], None),
    ("r172", "R172 static e2e gate grid (300sf)", "perturb_static_e2e_gate.py",
     _smoke_flag, ["artifacts/legacy_5g/logs/perturb_static_e2e_gate.json"], None),
    ("r173", "R173 static e2e gate 5-seed CI (300sf)", "perturb_static_e2e_gate_multiseed.py",
     _smoke_flag, ["artifacts/legacy_5g/logs/perturb_static_e2e_gate_multiseed.json"], None),
    ("r174", "R174 agent-track conserved re-gate (eval)", "perturb_p1b_agent_budget_regate.py",
     _smoke_flag, ["artifacts/legacy_5g/logs/perturb_p1b_agent_budget_regate.json"], None),
    ("r175train", "R175 budget retrain (full, parallel, ~5.4-6h)",
     "perturb_p1b_retrain_budget.py", _no,
     ["artifacts/legacy_5g/logs/perturb_p1b_retrain_budget_heavy_beta.json",
      "artifacts/legacy_5g/logs/perturb_p1b_retrain_budget_heavy_poisson.json"], None),
    ("r175verify", "R175 budget checkpoints present (metadata)", "perturb_p1b_retrain_budget.py",
     _no, [], _prereq_r175_ckpt),
    ("r175eval", "R175 conserved retrain eval re-run (requires ckpts)", "perturb_p1b_retrain_budget.py",
     lambda f: ["--smoke"] if f else [],
     ["artifacts/legacy_5g/logs/perturb_p1b_retrain_budget_heavy_beta.json",
      "artifacts/legacy_5g/logs/perturb_p1b_retrain_budget_heavy_poisson.json"],
     _prereq_r175_ckpt),
    ("r176", "R176 regime boundary re-check 0.375/0.875", "perturb_static_e2e_gate_boundary.py",
     _smoke_flag, ["artifacts/legacy_5g/logs/perturb_static_e2e_gate_boundary_0375_0875.json"], None),
    ("r177", "R177 1000sf x 5-seed main-verdict upgrade", "perturb_static_e2e_gate_1000sf.py",
     _smoke_flag, ["artifacts/legacy_5g/logs/perturb_static_e2e_gate_1000sf.json"], None),
    ("r178", "R178 external access-scheme gate (SCG/MCG no-GB)", "perturb_external_scheme_gate.py",
     _smoke_flag, ["artifacts/legacy_5g/logs/perturb_external_scheme_gate.json"], None),
    ("r179", "R179 dedicated-grant gate (B1)", "perturb_dedicated_grant_gate.py",
     _smoke_flag, ["artifacts/legacy_5g/logs/perturb_dedicated_grant_gate.json"], None),
    ("r180", "R180 load-dimension gate (light/mid 10k/25k)",
     "perturb_load_dimension_gate.py", _smoke_flag,
     ["artifacts/legacy_5g/logs/perturb_load_dimension_gate.json"], None),
    ("r181", "R181 SRp stagger-coverage execution gate (Sec.V-C)",
     "perturb_stagger_coverage_gate.py", _smoke_flag,
     ["artifacts/legacy_5g/logs/perturb_stagger_coverage_gate.json"], None),
    ("sum-r181", "R181 stagger-coverage summary (Sec.V-C)",
     "paper_stagger_coverage_summary.py", _no,
     ["artifacts/legacy_5g/logs/stagger_coverage_summary.json",
      "artifacts/legacy_5g/logs/stagger_coverage_summary.md"], None),
    ("r182", "R182 deterministic arrival-balanced phase gate (ABP)",
     "perturb_arrival_balance_gate.py", _smoke_flag,
     ["artifacts/legacy_5g/logs/perturb_arrival_balance_gate.json"], None),
    ("r182b", "R182b ABP 1000sf x 5-seed main-verdict upgrade",
     "perturb_arrival_balance_gate_1000sf.py", _smoke_flag,
     ["artifacts/legacy_5g/logs/perturb_arrival_balance_gate_1000sf.json"], None),
    ("sum-r182", "R182 ABP paired summary (Sec.V / C2' upgrade)",
     "paper_arrival_balance_summary.py", _no,
     ["artifacts/legacy_5g/logs/arrival_balance_summary.json",
      "artifacts/legacy_5g/logs/arrival_balance_summary.md"], None),
    ("r182c", "R182c per-class arrival-balanced phase gate (balance_class)",
     "perturb_arrival_balance_class_gate.py", _smoke_flag,
     ["artifacts/legacy_5g/logs/perturb_arrival_balance_class_gate.json"], None),
    ("probe-r182c", "R182c residue-ordering e2e probe",
     "perturb_arrival_ordering_probe.py", _smoke_flag,
     ["artifacts/legacy_5g/logs/perturb_arrival_ordering_probe.json"], None),
    ("sum-r182c", "R182c balance_class paired summary",
     "paper_arrival_balance_class_summary.py", _no,
     ["artifacts/legacy_5g/logs/arrival_balance_class_summary.json",
      "artifacts/legacy_5g/logs/arrival_balance_class_summary.md"], None),
    ("r182d", "R182d ABP on light/mid load frontier",
     "perturb_arrival_balance_loaddim_gate.py", _smoke_flag,
     ["artifacts/legacy_5g/logs/perturb_arrival_balance_loaddim_gate.json"], None),
    ("r182e", "R182e dual-balanced constructive phase gate (balance_dual)",
     "perturb_arrival_balance_dual_gate.py", _smoke_flag,
     ["artifacts/legacy_5g/logs/perturb_arrival_balance_dual_gate.json"], None),
    ("sum-r182e", "R182e dual-balanced phase paired summary",
     "paper_arrival_balance_dual_summary.py", _no,
     ["artifacts/legacy_5g/logs/arrival_balance_dual_summary.json",
      "artifacts/legacy_5g/logs/arrival_balance_dual_summary.md"], None),
    ("r183", "R183 execution-coverage gate of ABP/DBP",
     "perturb_balance_coverage_gate.py", _smoke_flag,
     ["artifacts/legacy_5g/logs/perturb_balance_coverage_gate.json"], None),
    ("sum-r183", "R183 balance coverage paired summary",
     "paper_balance_coverage_summary.py", _no,
     ["artifacts/legacy_5g/logs/balance_coverage_summary.json",
      "artifacts/legacy_5g/logs/balance_coverage_summary.md"], None),
    ("r184", "R184 K/period-universe/census/numbering structural gate",
     "perturb_arrival_balance_ksweep_gate.py", _smoke_flag,
     ["artifacts/legacy_5g/logs/perturb_arrival_balance_ksweep_gate.json"], None),
    ("r185", "R185 churn index-maintenance gate (O(P*K) census index)",
     "perturb_arrival_balance_churn_index_gate.py", _smoke_flag,
     ["artifacts/legacy_5g/logs/perturb_arrival_balance_churn_index_gate.json"], None),
    ("r186", "R186 class-grouping skew -> forwarding-cost lower bound gate",
     "perturb_arrival_balance_ratecost_gate.py", _smoke_flag,
     ["artifacts/legacy_5g/logs/perturb_arrival_balance_ratecost_gate.json"], None),
    ("r187a", "R187 production-regime WCTT bound probe (honest negative)",
     "perturb_wctt_bound_probe.py", _smoke_flag,
     ["artifacts/legacy_5g/logs/perturb_wctt_bound_probe.json"], None),
    ("r187b", "R187 saturated-regime gateway utilization probe",
     "perturb_gateway_utilization_probe.py", _smoke_flag,
     ["artifacts/legacy_5g/logs/perturb_gateway_utilization_probe.json"], None),
    ("r188", "R188 f-EDF discovery probe (5G selection null / gateway strong)",
     "perturb_gb_edf_probe.py", _smoke_flag,
     ["artifacts/legacy_5g/logs/perturb_gb_edf_probe.json"], None),
    ("r189", "R189 f-EDF adoption extension gate (light/1000sf/stacking)",
     "perturb_fedf_extension_gate.py", _smoke_flag,
     ["artifacts/legacy_5g/logs/perturb_fedf_extension_gate.json"], None),
    ("r190", "R190 f-EDF bridge-optimality verification (Theorem 1 bitwise)",
     "r190_fedf_optimality_verify.py", _smoke_flag,
     ["artifacts/legacy_5g/logs/r190_fedf_optimality_verify.json"], None),
    ("r191", "R191 stacking full-grid upgrade (1000sf x phi, certificate)",
     "r191_fedf_stacking_fullgrid.py", _smoke_flag,
     ["artifacts/legacy_5g/logs/r191_fedf_stacking_fullgrid.json"], None),
    ("r192", "R192 input-free dominance closure + online phi/phase estimator",
     "perturb_phi_estimator_gate.py", _smoke_flag,
     ["artifacts/legacy_5g/logs/perturb_phi_estimator_gate.json"], None),
    ("r193", "R193 estimator observation-corruption robustness",
     "perturb_phi_estimator_robustness_gate.py", _smoke_flag,
     ["artifacts/legacy_5g/logs/perturb_phi_estimator_robustness_gate.json"], None),
    ("sum-load", "load-dimension boundary summary + Fig.14 (R180)",
     "paper_load_dimension_summary.py", _no,
     ["artifacts/legacy_5g/logs/load_dimension_summary.json", "artifacts/legacy_5g/logs/load_dimension_summary.md",
      "artifacts/legacy_5g/figures/paper_d13/fig14_load_phi_boundary.png"], None),
    ("fig-g5", "G5 ctrl-aligned paired CI", "paper_g5_ctrl_aligned_ci.py",
     _smoke_flag, ["artifacts/legacy_5g/logs/g5_ctrl_aligned_ci.json"], None),
    ("fig-regime", "conserved regime summary + Fig.12", "paper_conserved_regime_figs.py",
     _no, ["artifacts/legacy_5g/logs/conserved_regime_summary.json",
           "artifacts/legacy_5g/figures/paper_d13/fig12_conserved_regime.png"], None),
    ("sum-ext", "external scheme summary (R178)", "paper_external_scheme_summary.py",
     _no, ["artifacts/legacy_5g/logs/external_scheme_summary.json"], None),
    ("fig15", "f-EDF two-layer Fig.15 (regen)", "paper_fedf_fig15.py",
     _no, ["artifacts/legacy_5g/figures/paper_d13/fig15_fedf_two_layer.png",
           "artifacts/legacy_5g/logs/fedf_fig15_summary.json"], None),
    ("timetable", "reproduction time table", "repro_time_table.py",
     _no, ["artifacts/legacy_5g/logs/repro_time_table.md"], None),
]


def _backup(outputs: list[str], stamp: str) -> None:
    bdir = ROOT / "artifacts/legacy_5g/logs" / ("backup_repro_" + stamp)
    bdir.mkdir(parents=True, exist_ok=True)
    for rel in outputs:
        src = ROOT / rel
        if src.exists():
            dst = bdir / src.name
            shutil.copy2(src, dst)


def _restore(outputs: list[str], stamp: str) -> None:
    bdir = ROOT / "artifacts/legacy_5g/logs" / ("backup_repro_" + stamp)
    for rel in outputs:
        src = ROOT / rel
        bak = bdir / src.name
        if bak.exists():
            shutil.copy2(bak, src)


def _verify_only(outputs: list[str], min_bytes: int = 4096) -> tuple[bool, str]:
    """Verify-only fallback: validate an archived evidence log.

    The agent-track models are not part of the git distribution but the
    evidence logs are; a missing-model step therefore checks that its
    authoritative log exists, parses, is not a smoke artifact and is not
    trivially small -- the numbers the paper cites remain machine-checked
    (G0 cross-checks them against the manuscript separately).
    """
    if not outputs:
        return False, "no evidence log declared for this step"
    rel = outputs[0]
    p = ROOT / rel
    if not p.exists():
        return False, rel + " missing"
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        return False, "%s unparseable (%s)" % (rel, e)
    if d.get("smoke") is True:
        return False, rel + " is a smoke artifact"
    size = p.stat().st_size
    if size < min_bytes:
        return False, "%s too small (%d B < %d B floor) for a full evidence log" % (
            rel, size, min_bytes)
    return True, "%s valid (%d B, top-level keys: %s)" % (
        rel, size, ", ".join(list(d)[:5]))


def run_step(step_id: str, fast: bool, with_train: bool,
             smoke_restore: bool) -> tuple[str, float]:
    for sid, label, tool, args_f, outputs, prereq in STEPS:
        if sid != step_id:
            continue
        if prereq is not None:
            why = prereq()
            if why is not None:
                print(f"[SKIP] {sid} {label}: {why}", flush=True)
                return "SKIP", 0.0
        if tool == "perturb_p1b_retrain_budget.py" and \
                step_id == "r175verify":
            print(f"[PASS] {sid} {label}: checkpoints present "
                  f"({len(R175_CKPTS)} metadata files)", flush=True)
            return "PASS", 0.0
        deps = MODEL_DEPS.get(step_id)
        if deps:
            missing = [m for m in deps if not _has(m)]
            if missing:
                ok, why = _verify_only(outputs, VERIFY_MIN_BYTES.get(step_id, 4096))
                if ok:
                    print(f"[PASS] {sid} {label}: verify-only "
                          f"({len(missing)}/{len(deps)} model checkpoints "
                          f"absent, first missing: {missing[0]}); archived "
                          f"evidence log validated ({why})", flush=True)
                    return "PASS", 0.0
                print(f"[SKIP] {sid} {label}: model checkpoints absent "
                      f"({missing[0]}, ...) and evidence log not verifiable "
                      f"({why}); restore artifacts/legacy_5g/models/ or retrain to re-run",
                      flush=True)
                return "SKIP", 0.0
        argv = args_f(fast)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        _backup(outputs, stamp)
        if step_id == "r175eval":
            cmds = []
            for sc in ("heavy_beta", "heavy_poisson"):
                cmds.append([PY, str(tool_path(tool)), "--skip-train",
                             "--scenario", sc]
                            + (["--smoke"] if fast else []))
        elif step_id == "r175train":
            cmds = []
            for sc in ("heavy_beta", "heavy_poisson"):
                cmds.append([PY, str(tool_path(tool)),
                             "--scenario", sc])
        else:
            cmds = [[PY, str(tool_path(tool))] + argv]
        t0 = time.time()
        timeout = 14400 if step_id == "r175train" else 7200
        for cmd in cmds:
            try:
                r = subprocess.run(cmd, cwd=str(ROOT), capture_output=True,
                                   text=True, encoding="utf-8",
                                   errors="replace", timeout=timeout)
            except subprocess.TimeoutExpired:
                _restore(outputs, stamp)
                print(f"[FAIL] {sid} {label}: TIMEOUT "
                      f"({timeout // 3600}h)", flush=True)
                return "FAIL", float(timeout)
            if r.returncode != 0:
                print(f"[FAIL] {sid} {label} rc={r.returncode}", flush=True)
                tail = (r.stderr or r.stdout or "").strip().splitlines()[-12:]
                for ln in tail:
                    print("   | " + ln, flush=True)
                _restore(outputs, stamp)
                return "FAIL", time.time() - t0
        dt = time.time() - t0
        if fast and smoke_restore:
            _restore(outputs, stamp)
        print(f"[PASS] {sid} {label} in {dt:.0f}s", flush=True)
        return "PASS", dt
    print(f"[ERR] unknown step {step_id}", flush=True)
    return "ERR", 0.0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--fast", action="store_true", help="smoke grids, restore logs")
    ap.add_argument("--with-r175-train", action="store_true",
                    help="include R175 retrain (episodes=300 x2 scenarios, ~5.4h)")
    ap.add_argument("--steps", default="", help="comma list of step ids")
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()
    if args.list:
        for sid, label, *_ in STEPS:
            print(f"{sid:12s} {label}")
        return 0
    ids = [s[0] for s in STEPS]
    if not args.with_r175_train:
        ids = [x for x in ids if x != "r175train"]
    if args.steps:
        want = [x.strip() for x in args.steps.split(",") if x.strip()]
        bad = [w for w in want if w not in ids]
        if bad:
            print("unknown steps: " + ", ".join(bad))
            return 2
        ids = want
    if args.with_r175_train:
        if args.fast:
            raise SystemExit(
                "--with-r175-train cannot be combined with --fast: a smoke "
                "retrain would overwrite the official R175 checkpoints that "
                "feed r175verify/r175eval. Run the full chain without --fast.")
        anchor = next((s for s in ("r175verify", "r175eval", "r176")
                       if s in ids), None)
        if anchor is None:
            raise SystemExit(
                "--with-r175-train requires the r175+ chain steps "
                "(r175verify/r175eval/r176) in the requested set.")
        ids.insert(ids.index(anchor), "r175train")
    t_all = time.time()
    results = []
    for sid in ids:
        status, dt = run_step(sid, args.fast, args.with_r175_train,
                              smoke_restore=True)
        results.append((sid, status))
        if args.fast and status == "PASS":
            pass
    n_pass = sum(1 for _, s in results if s == "PASS")
    n_skip = sum(1 for _, s in results if s == "SKIP")
    n_fail = sum(1 for _, s in results if s == "FAIL")
    print("=== repro chain done: PASS=%d SKIP=%d FAIL=%d total %.0fs ===" % (
        n_pass, n_skip, n_fail, time.time() - t_all))
    return 1 if n_fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
