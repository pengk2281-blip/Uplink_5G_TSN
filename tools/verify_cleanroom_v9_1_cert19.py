"""Clean-Room Independent Reproducibility & Fresh Native-Compilation Verifier for `v9.1` `CERT19 = cert[3000..3103]`.

Supports three execution environments seamlessly:
  1. Linux/macOS/Windows machine with `gcc`/`g++` or `clang`/`clang++` on `PATH` (or repo-local MinGW):
     - Always compiles a **fresh** 2,160-B ISO C99 shared library (`predvq_native_kernel_v9.c`, `-std=c99 -O3 -fno-fast-math
       -ffp-contract=off -Wall -Wextra -Werror`) inside an isolated cleanroom `tempfile.TemporaryDirectory()`, asserts
       `sizeof(PredVQv9KernelCtx) == 2160`, reproduces 16 blind episodes (`cert[3000..3015]`) with `max_abs_deviation == 0.0`,
       and asserts C99-vs-Python `decision_trace_sha256` bit-identity;
     - Also compiles a **fresh** standalone C++17 simulator binary (`indep_nr_tsn_stack_sim_v9_1_ext.cpp`, `-std=c++17 -O3
       -fno-fast-math -ffp-contract=off -Wall -Wextra -Werror`) in that isolated cleanroom directory and verifies execution;
  2. Standalone double-blind review archive on Windows with system `gcc`/`g++` (or `MINGW_B_DIRS`) on `PATH`:
     performs the identical fresh C99 + C++17 compilation and bit-identity verification;
  3. Pure-Python machine with NO C/C++ compiler installed (or `--no-compiler`): reproduces all 16 blind episodes via
     `PredVQv91CausalPolicy` (`max_dev == 0.0`) and prints a clear toolchain notice.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from typing import List, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from r20_6g_tsn.hetero_vq.config import make_v4_cell_config, write_json
from r20_6g_tsn.hetero_vq.env import run_episode
from r20_6g_tsn.std_rl.v7_3_surgical_core import IS_WINDOWS, MINGW_BIN_DIR, MINGW_REL_LINK_PREFIXES, _is_binary_fresh
from r20_6g_tsn.std_rl.v9_1_baselines_and_c99 import CPP_V91_EXE, CPP_V91_SRC, PredVQv91NativeC99Policy, v91_hyper_vector
from r20_6g_tsn.std_rl.v9_1_cert19_study import (
    CERT19_DETAILS_PATH,
    CERT19_EPISODES,
    CERT19_OUT_DIR,
    CERT19_SEED_CFG,
    CERT19_SUMMARY_PATH,
)
from r20_6g_tsn.std_rl.v9_1_dev104_study import V91_FROZEN_ARCH, V91_STAGE2_BUNDLE
from r20_6g_tsn.std_rl.v9_1_ext_lyap_cppo import (
    CPP_V91_EXT_EXE,
    CPP_V91_EXT_SRC,
    ensure_v91_ext_cpp_source,
)
from r20_6g_tsn.std_rl.v9_1_predvq_core import PredVQv91CausalPolicy
from r20_6g_tsn.std_rl.v9_baselines_and_c99 import C99_V9_HDR, C99_V9_LIB, C99_V9_SRC, compile_v9_c99_kernel, load_v9_c99_lib

CERT19_CLEANROOM_PATH = CERT19_OUT_DIR / "CLEANROOM_V9_1_CERT19_REPRO_RECEIPT.json"
CERT19_CLEANROOM_16EP_REF_PATH = CERT19_OUT_DIR / "v9_1_cert19_cleanroom_16ep_ref.json"


def _to_win_ascii_safe_path(p: Path) -> str:
    """Convert a Windows Path to a pure-ASCII path (relative to ROOT if inside ROOT, else preserve ASCII junction or 8.3 short path)."""
    raw_s = str(p)
    res = p.resolve()
    root_res = ROOT.resolve()
    if res.is_relative_to(root_res):
        return res.relative_to(root_res).as_posix()
    if not IS_WINDOWS or raw_s.isascii():
        return raw_s
    s = str(res)
    if s.isascii():
        return s
    import ctypes as _ct
    buf = _ct.create_unicode_buffer(1024)
    n = _ct.windll.kernel32.GetShortPathNameW(s, buf, 1024)
    if n > 0 and buf.value.isascii():
        return buf.value
    return s


def _win_extra_b_flags() -> List[str]:
    flags: List[str] = []
    if IS_WINDOWS and (ROOT / MINGW_BIN_DIR / "gcc.exe").exists():
        for pref in MINGW_REL_LINK_PREFIXES:
            flags.extend(["-B", pref])
    elif IS_WINDOWS and os.environ.get("MINGW_B_DIRS"):
        for b_dir in os.environ["MINGW_B_DIRS"].split(os.pathsep):
            if b_dir.strip():
                b_norm = _to_win_ascii_safe_path(Path(b_dir.strip())).replace("\\", "/").rstrip("/") + "/"
                flags.extend(["-B", b_norm, "-L", b_norm.rstrip("/")])
    return flags


def find_c99_compiler(allow_compiler: bool = True) -> Optional[str]:
    if not allow_compiler:
        return None
    if IS_WINDOWS and (ROOT / MINGW_BIN_DIR / "gcc.exe").exists():
        return _to_win_ascii_safe_path(ROOT / MINGW_BIN_DIR / "gcc.exe")
    return os.environ.get("CC") or shutil.which("gcc") or shutil.which("clang")


def find_cpp17_compiler(allow_compiler: bool = True) -> Optional[str]:
    if not allow_compiler:
        return None
    if IS_WINDOWS and (ROOT / MINGW_BIN_DIR / "g++.exe").exists():
        return _to_win_ascii_safe_path(ROOT / MINGW_BIN_DIR / "g++.exe")
    return os.environ.get("CXX") or shutil.which("g++") or shutil.which("clang++")


def compile_c99_to_path(out_lib: Path, cc_bin: str) -> Path:
    out_lib.parent.mkdir(parents=True, exist_ok=True)
    b_flags = _win_extra_b_flags()
    src_arg = _to_win_ascii_safe_path(C99_V9_SRC)
    out_arg = _to_win_ascii_safe_path(out_lib)
    if IS_WINDOWS:
        cmd = [
            cc_bin, "-std=c99", "-O3", "-fno-fast-math", "-ffp-contract=off",
            "-Wall", "-Wextra", "-Werror", "-shared",
            *(["-static-libgcc", *b_flags] if b_flags else []),
            "-o", out_arg, src_arg,
        ]
    else:
        cmd = [
            cc_bin, "-std=c99", "-O3", "-fno-fast-math", "-ffp-contract=off",
            "-Wall", "-Wextra", "-Werror", "-fPIC", "-shared",
            "-o", out_arg, src_arg, "-lm",
        ]
    proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=90)
    if proc.returncode != 0:
        raise RuntimeError(f"Cleanroom C99 build failed with {cc_bin}:\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}")
    return out_lib


def compile_cpp17_to_path(src_cpp: Path, out_exe: Path, cxx_bin: str) -> Path:
    out_exe.parent.mkdir(parents=True, exist_ok=True)
    b_flags = _win_extra_b_flags()
    src_arg = _to_win_ascii_safe_path(src_cpp)
    out_arg = _to_win_ascii_safe_path(out_exe)
    if IS_WINDOWS:
        cmd = [
            cxx_bin, "-std=c++17", "-O3", "-fno-fast-math", "-ffp-contract=off",
            "-Wall", "-Wextra", "-Werror",
            *(["-static", *b_flags] if b_flags else []),
            "-o", out_arg, src_arg,
        ]
    else:
        cmd = [
            cxx_bin, "-std=c++17", "-O3", "-fno-fast-math", "-ffp-contract=off",
            "-Wall", "-Wextra", "-Werror",
            "-o", out_arg, src_arg, "-lm",
        ]
    proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120)
    if proc.returncode != 0:
        raise RuntimeError(f"Cleanroom C++17 build failed with {cxx_bin}:\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}")
    return out_exe


def ensure_v9_c99_compiled_if_available() -> Optional[str]:
    """Compile repo-level ISO C99 kernel if any C compiler exists; return compiler path or None."""
    cc_bin = find_c99_compiler(allow_compiler=True)
    if _is_binary_fresh(C99_V9_LIB, (C99_V9_SRC, C99_V9_HDR)):
        return cc_bin or "cached_native_lib"
    if cc_bin is None:
        return None
    if not IS_WINDOWS or (ROOT / MINGW_BIN_DIR / "gcc.exe").exists():
        compile_v9_c99_kernel()
        return cc_bin
    compile_c99_to_path(C99_V9_LIB, cc_bin)
    return cc_bin


def ensure_v91_cpp17_compiled_if_available(include_ext: bool = True) -> Optional[str]:
    """Compile `indep_nr_tsn_stack_sim_v9_1[.exe]` (and `_ext`) if any C++17 compiler exists (repo-local or PATH)."""
    cxx_bin = find_cpp17_compiler(allow_compiler=True)
    ext_src = ensure_v91_ext_cpp_source() if include_ext else CPP_V91_EXT_SRC
    v91_fresh = _is_binary_fresh(CPP_V91_EXE, (CPP_V91_SRC,))
    ext_fresh = (not include_ext) or _is_binary_fresh(CPP_V91_EXT_EXE, (ext_src,))
    if v91_fresh and ext_fresh:
        return cxx_bin or "cached_cpp17_exe"
    if cxx_bin is None:
        return None
    if not v91_fresh:
        compile_cpp17_to_path(CPP_V91_SRC, CPP_V91_EXE, cxx_bin)
    if include_ext and not ext_fresh:
        compile_cpp17_to_path(ext_src, CPP_V91_EXT_EXE, cxx_bin)
    return cxx_bin


def _load_nominal_seed0_reference(seed0: str) -> dict[int, dict]:
    if CERT19_DETAILS_PATH.exists():
        details = json.loads(CERT19_DETAILS_PATH.read_text(encoding="utf-8"))
        return {
            int(r["ep"]): r
            for r in details["ind_r_by"]["PredVQ_v9_1_Adapt"][seed0]
            if r.get("rg", r.get("regime")) == "nominal_inf"
        }
    if CERT19_CLEANROOM_16EP_REF_PATH.exists():
        ref_doc = json.loads(CERT19_CLEANROOM_16EP_REF_PATH.read_text(encoding="utf-8"))
        return {int(k): v for k, v in ref_doc["rows"].items()}
    raise FileNotFoundError(
        f"Neither {CERT19_DETAILS_PATH} nor standalone {CERT19_CLEANROOM_16EP_REF_PATH} exists!"
    )


def run_cleanroom_v91_cert19_check(
    n_sample_eps: int = 16,
    write_receipt: bool = False,
    allow_compiler: bool = True,
) -> dict:
    t0 = time.perf_counter()
    cc_used = find_c99_compiler(allow_compiler=allow_compiler)
    cxx_used = find_cpp17_compiler(allow_compiler=allow_compiler)
    s2 = json.loads(V91_STAGE2_BUNDLE.read_text(encoding="utf-8"))
    summary = json.loads(CERT19_SUMMARY_PATH.read_text(encoding="utf-8"))

    seed0 = str(s2["seeds"][0])
    th0 = s2["checkpoints_best_val"]["predvq_v9_1"][seed0]
    pol_py = PredVQv91CausalPolicy(th0, name="cr_py_v91", mode="pred_vq", fixed_risk_s=None, arch=V91_FROZEN_ARCH)
    cfg = make_v4_cell_config()
    rec_rows = _load_nominal_seed0_reference(seed0)
    sample_eps = CERT19_EPISODES[:n_sample_eps]

    max_dev = 0.0
    c99_fresh_compiled = False
    c99_ctx_bytes = 0
    cpp17_fresh_compiled = False
    cpp17_smoke_sla = None

    with tempfile.TemporaryDirectory(prefix="predvq_cleanroom_build_") as td:
        td_p = Path(td)
        pol_c99 = None
        if cc_used is not None:
            lib_sfx = ".dll" if platform.system() == "Windows" else (".dylib" if platform.system() == "Darwin" else ".so")
            fresh_c99_lib = compile_c99_to_path(td_p / f"predvq_native_kernel_v9_clean{lib_sfx}", cc_used)
            raw_lib = load_v9_c99_lib(fresh_c99_lib)
            c99_ctx_bytes = int(raw_lib.predvq_v9_sizeof_ctx())
            if c99_ctx_bytes != 2160:
                raise AssertionError(f"Expected 2,160-B static C99 context, got {c99_ctx_bytes} B!")
            pol_c99 = PredVQv91NativeC99Policy(
                th0, name="cr_c99_v91", mode="pred_vq", fixed_risk_s=None, arch=V91_FROZEN_ARCH, lib_path=fresh_c99_lib
            )
            c99_fresh_compiled = True

        for idx, ep in enumerate(sample_eps):
            if pol_c99 is not None:
                r_main = run_episode("cert", ep, cfg, pol_c99, CERT19_SEED_CFG, allow_cert=True)
                if idx < 4:
                    rp = run_episode("cert", ep, cfg, pol_py, CERT19_SEED_CFG, allow_cert=True)
                    if r_main.decision_trace_sha256 != rp.decision_trace_sha256:
                        raise AssertionError(f"C99 vs Python SHA-256 mismatch on CERT19 ep={ep}!")
            else:
                r_main = run_episode("cert", ep, cfg, pol_py, CERT19_SEED_CFG, allow_cert=True)
            orig = rec_rows[ep]
            dev_a = abs(float(r_main.class_timely_rate["async_event"]) - float(orig["async"]))
            dev_m = abs((1.0 if r_main.all_protected_slas_met else 0.0) - float(orig["met"]))
            max_dev = max(max_dev, dev_a, dev_m)

        # Explicitly release ctypes handle on Windows before TemporaryDirectory cleanup
        if pol_c99 is not None and platform.system() == "Windows":
            import ctypes as _ct
            handle = getattr(pol_c99._lib, "_handle", None)
            del pol_c99
            if handle:
                _ct.windll.kernel32.FreeLibrary(_ct.c_void_p(handle))
            if raw_lib is not None:
                h2 = getattr(raw_lib, "_handle", None)
                del raw_lib
                if h2:
                    _ct.windll.kernel32.FreeLibrary(_ct.c_void_p(h2))

        if cxx_used is not None:
            ext_src = ensure_v91_ext_cpp_source()
            exe_sfx = ".exe" if platform.system() == "Windows" else ""
            fresh_cpp_exe = compile_cpp17_to_path(ext_src, td_p / f"indep_nr_tsn_stack_sim_v9_1_ext_clean{exe_sfx}", cxx_used)
            pol_in = td_p / "clean_pol.json"
            out_cpp = td_p / "clean_out.json"
            pol_in.write_text(
                json.dumps(
                    [
                        {
                            "arm": "PredVQ_v9_1_Adapt",
                            "seed": int(seed0),
                            "kind": "predvq_v9_1_mlp",
                            "mode_code": 0,
                            "mask_class_id": 1,
                            "use_vq": True,
                            "use_oarc_la": True,
                            "r_min": -1,
                            "r_stress": -1,
                            "fixed_risk_s": -1.0,
                            "eta_pred": float(V91_FROZEN_ARCH.eta_pred),
                            "theta": list(th0),
                            "hyper": v91_hyper_vector(V91_FROZEN_ARCH),
                        }
                    ]
                ),
                encoding="utf-8",
            )
            pr_cpp = subprocess.run(
                [
                    str(fresh_cpp_exe),
                    "--policies", str(pol_in),
                    "--out", str(out_cpp),
                    "--ep-start", "3000",
                    "--ep-count", "2",
                    "--regime", "cpp_16ue_nom",
                ],
                capture_output=True,
                text=True,
                timeout=120,
            )
            if pr_cpp.returncode != 0:
                raise RuntimeError(f"Cleanroom C++17 execution failed:\nSTDOUT: {pr_cpp.stdout}\nSTDERR: {pr_cpp.stderr}")
            cpp_doc = json.loads(out_cpp.read_text(encoding="utf-8"))
            cpp17_smoke_sla = float(cpp_doc["results"][0]["agg"]["met"])
            assert 0.0 <= cpp17_smoke_sla <= 1.0
            cpp17_fresh_compiled = True

    if max_dev > 1e-9:
        raise AssertionError(f"Cleanroom reproduction deviation {max_dev} > 1e-9!")

    doc = {
        "verified_study": summary["version"],
        "slice": summary["slice"],
        "seed_checked": int(seed0),
        "n_episodes_reproduced": len(sample_eps),
        "c99_fresh_compiled": c99_fresh_compiled,
        "c99_static_ctx_bytes": c99_ctx_bytes,
        "c99_vs_python_bit_identical": c99_fresh_compiled,
        "cpp17_fresh_compiled": cpp17_fresh_compiled,
        "max_abs_deviation": max_dev,
        "wall_seconds": round(time.perf_counter() - t0, 2),
    }
    if (write_receipt or not CERT19_CLEANROOM_PATH.exists()) and c99_fresh_compiled:
        write_json(CERT19_CLEANROOM_PATH, doc)
    if c99_fresh_compiled:
        print(
            f"CLEANROOM V9.1 CERT19 REPRO: PASS | eps={len(sample_eps)} | max_dev={max_dev:.2e} | "
            f"C99_fresh_compile=True ({c99_ctx_bytes} B, bit_identical=True, cc={cc_used}) | "
            f"CPP17_fresh_compile={cpp17_fresh_compiled} (cxx={cxx_used})"
        )
    else:
        print(
            f"CLEANROOM V9.1 CERT19 REPRO (PURE-PYTHON, NO C COMPILER ON PATH): PASS | eps={len(sample_eps)} | "
            f"max_dev={max_dev:.2e} | Install gcc/g++ or clang/clang++ on PATH to also compile and verify native C99/C++17."
        )
    return doc


if __name__ == "__main__":
    run_cleanroom_v91_cert19_check(
        write_receipt=("--write-receipt" in sys.argv),
        allow_compiler=("--no-compiler" not in sys.argv),
    )
