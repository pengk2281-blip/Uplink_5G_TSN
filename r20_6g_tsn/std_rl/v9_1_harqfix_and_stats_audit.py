r"""Additive Byte-Conserving C++17 HARQ-Fix Audit & Two-Pool Independent-Seed Bootstrap Study (`v9_1_harqfix_and_stats_audit_20261211`).

Strictly preserves all `397/397` prior SHA-256 locks bit-for-bit untouched (ZERO edits to locked v4..v9.1
weights, protocols, or `indep_nr_tsn_stack_sim_v9_1{,_ext}.cpp`), while creating an unlocked additive
successor C++17 stack `indep_nr_tsn_stack_sim_v9_2_harqfix.cpp` and running:
  1. Built-in unit test (`--unit-test-harq-conservation`) verifying exact byte conservation on the
     100 B failed TB -> 60 B partial retx -> NACK -> retry path;
  2. Cross-language snapshot parity on the fixed C++17 stack (`0/288` for 6 arms x 48 snapshots + `0/96`
     for 2 IndepRetrain checkpoints x 48 snapshots);
  3. Full before-vs-after C++17 evaluation on BOTH `CERT19 [3000..3103]` and `REP20 [4000..4103]` across
     all 7 C++17 regimes (reporting exact pre-fix partial-retx overwrite triggers, lost bytes, and
     strict `byte_imbal == 0` on every episode post-fix) plus synchronized `EESM-BLER20` cross-stack split;
  4. Statistically valid 20,000-draw two-pool independent-seed bootstrap (resampling disjoint training-seed
     pools independently while pairing only on environment episode clusters) for `IndepRetrain_{Adapt,FinalIter}`
     vs. frozen `PredVQ_v9_1_Adapt` and `Linear46_CPPO_{BestVal,FinalIter}` on both blind slices.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import platform
import random
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Dict, List, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from r20_6g_tsn.hetero_vq.config import sha256_file
from r20_6g_tsn.hetero_vq.stage_e3_v4 import E3_SEEDS_10
from r20_6g_tsn.std_rl.v7_3_surgical_core import IS_WINDOWS, MINGW_BIN_DIR, MINGW_REL_LINK_PREFIXES, _is_binary_fresh
from r20_6g_tsn.std_rl.v8_baselines_and_c99 import export_python_sync_episodes_for_cpp_v8
from r20_6g_tsn.std_rl.v9_1_baselines_and_c99 import v91_hyper_vector
from r20_6g_tsn.std_rl.v9_1_blind_supp_controls_study import BLIND_SUPP_LOCK_PATH
from r20_6g_tsn.std_rl.v9_1_cert19_study import (
    _load_all_cert19_bundles,
    _make_cert19_policy,
    _make_cpp_cert19_specs,
)
from r20_6g_tsn.std_rl.v9_1_dev104_study import V91_FROZEN_ARCH
from r20_6g_tsn.std_rl.v9_1_dev64_indep_retrain_and_joint64 import (
    INDEP_RETRAIN_SEEDS_10,
    INDEP_RETRAIN_WEIGHTS_PATH,
)
import r20_6g_tsn.std_rl.v9_1_ext_lyap_cppo as _v91_ext_mod
from r20_6g_tsn.std_rl.v9_1_ext_lyap_cppo import (
    CPP_V91_EXT_SRC,
    LyapCPPOPIDCausalPolicy,
    ensure_v91_ext_cpp_source,
    make_cpp_lyap_cppo_spec,
)
from r20_6g_tsn.std_rl.v9_1_predvq_core import PredVQv91CausalPolicy
from tools.audit_v9_1_blind_supp_controls import run_audit_v91_blind_supp_controls

CPP_V92_HARQFIX_SRC = ROOT / "r20_6g_tsn" / "std_rl" / "c_kernel" / "indep_nr_tsn_stack_sim_v9_2_harqfix.cpp"
CPP_V92_HARQFIX_EXE = (
    ROOT
    / "r20_6g_tsn"
    / "std_rl"
    / "c_kernel"
    / ("indep_nr_tsn_stack_sim_v9_2_harqfix.exe" if IS_WINDOWS else "indep_nr_tsn_stack_sim_v9_2_harqfix")
)

HARQFIX_OUT_DIR = ROOT / "r20_6g_tsn" / "artifacts" / "v9_1_harqfix_and_stats_audit_20261211"
HARQFIX_SUMMARY_PATH = HARQFIX_OUT_DIR / "summary_v9_1_harqfix_and_stats.json"
HARQFIX_LOCK_PATH = HARQFIX_OUT_DIR / "V9_1_HARQFIX_STATS_SHA256_LOCK.json"

CPP_7_REGIMES: Tuple[str, ...] = (
    "cpp_16ue_nom",
    "cpp_16ue_plc_heavy",
    "cpp_16ue_olla_shk",
    "cpp_16ue_bler20_imp",
    "cpp_16ue_eesm_bler20",
    "cpp_32ue_tight6",
    "cpp_32ue_abundant8",
)


_UNIT_TEST_HARQ_BLOCK = r"""
/* 11.5 Built-In Byte-Conservation Unit Test (`--unit-test-harq-conservation`) */
static int run_harq_byte_conservation_unit_test() {
    using namespace nr_tsn_v91;
    // Reproduces the exact partial-retx + NACK scenario:
    // 100 B TB fails initial TX -> retx grant capacity is 60 B (40 B leftover) -> 60 B retx receives NACK
    // -> subsequent grants must deliver ALL 100 B with 0 overwritten/lost bytes and exact byte conservation.
    std::array<HarqProc, MAX_HARQ_PROCS> procs{};
    int32_t msg_radio_bytes = 100;
    int32_t msg_acked_bytes = 0;
    int32_t maxtx_dropped_bytes = 0;

    // Initial TX of 100 B fails (attempt=1)
    procs[0].awaiting_retx = true;
    procs[0].attempt = 1;
    procs[0].ready_retx_ns = 1000;
    procs[0].segs = {{0, 100}};

    // Helper implementing the exact fixed partial-retx + NACK/ACK handler
    auto step_retx = [&](int32_t cap_b, bool ok, int64_t slot_start, int64_t fb_pub) {
        int32_t hp_sel = -1;
        int64_t best_t = INT64_MAX;
        for (int32_t hp = 0; hp < MAX_HARQ_PROCS; ++hp) {
            if (procs[hp].awaiting_retx && procs[hp].ready_retx_ns <= slot_start && procs[hp].ready_retx_ns < best_t) {
                best_t = procs[hp].ready_retx_ns;
                hp_sel = hp;
            }
        }
        if (hp_sel < 0) return;
        auto &hp = procs[hp_sel];
        int32_t orig_attempt = hp.attempt;
        int64_t orig_ready = hp.ready_retx_ns;
        int32_t attempt = orig_attempt + 1;
        int32_t used_b = 0;
        std::vector<HarqSeg> tx_segs, unsent_leftover;
        for (const auto &sg : hp.segs) {
            if (used_b < cap_b) {
                int32_t take = std::min(sg.bytes, cap_b - used_b);
                tx_segs.push_back({sg.msg_idx, take});
                used_b += take;
                if (sg.bytes > take) unsent_leftover.push_back({sg.msg_idx, sg.bytes - take});
            } else {
                unsent_leftover.push_back(sg);
            }
        }
        hp.awaiting_retx = false;
        hp.segs.clear();
        if (!unsent_leftover.empty()) {
            int32_t hp_left = -1;
            for (int32_t h2 = 0; h2 < MAX_HARQ_PROCS; ++h2) {
                if (h2 != hp_sel && !procs[h2].awaiting_retx) { hp_left = h2; break; }
            }
            if (hp_left >= 0) {
                procs[hp_left].awaiting_retx = true;
                procs[hp_left].attempt = orig_attempt;
                procs[hp_left].ready_retx_ns = orig_ready;
                procs[hp_left].segs = std::move(unsent_leftover);
            } else {
                hp.awaiting_retx = true;
                hp.attempt = orig_attempt;
                hp.ready_retx_ns = orig_ready;
                hp.segs = std::move(unsent_leftover);
            }
        }
        if (ok) {
            for (const auto &sg : tx_segs) msg_acked_bytes += sg.bytes;
        } else {
            if (attempt < MAX_HARQ_TX) {
                if (hp.awaiting_retx && !hp.segs.empty()) {
                    std::vector<HarqSeg> merged = std::move(tx_segs);
                    merged.insert(merged.end(), hp.segs.begin(), hp.segs.end());
                    hp.segs = std::move(merged);
                } else {
                    hp.segs = std::move(tx_segs);
                }
                hp.awaiting_retx = true;
                hp.attempt = attempt;
                hp.ready_retx_ns = fb_pub;
            } else {
                maxtx_dropped_bytes += used_b;
            }
        }
    };

    // Step 1: 60 B partial retx receives NACK -> 60 B (attempt=2) and 40 B leftover (attempt=1) MUST BOTH survive!
    step_retx(60, false, 2000, 3000);
    int32_t pending_after_nack = 0;
    for (int32_t h = 0; h < MAX_HARQ_PROCS; ++h) if (procs[h].awaiting_retx) pending_after_nack += procs[h].payload_bytes();
    if (pending_after_nack != 100) {
        std::cerr << "FAIL step 1: expected 100 pending bytes after partial-retx NACK, got " << pending_after_nack << "\n";
        return 11;
    }

    // Step 2: 40 B leftover (earlier ready_retx_ns=1000, attempt=1->2) succeeds (ACK)
    step_retx(60, true, 4000, 5000);
    // Step 3: 60 B NACKed segment (attempt=2->3) succeeds (ACK)
    step_retx(60, true, 6000, 7000);

    int32_t pending_end = 0;
    for (int32_t h = 0; h < MAX_HARQ_PROCS; ++h) if (procs[h].awaiting_retx) pending_end += procs[h].payload_bytes();
    int32_t imbal = msg_radio_bytes - (msg_acked_bytes + pending_end + maxtx_dropped_bytes);
    if (msg_acked_bytes != 100 || pending_end != 0 || imbal != 0) {
        std::cerr << "FAIL end: acked=" << msg_acked_bytes << " pending=" << pending_end << " imbal=" << imbal << "\n";
        return 12;
    }
    std::cout << "HARQ_BYTE_CONSERVATION_UNIT_TEST: PASS (100B->60B partial-retx NACK -> 100B acked, 0B lost, imbal=0)" << std::endl;
    return 0;
}
"""


def _build_harqfix_cpp_text(orig_ext_src: str, apply_fix: bool) -> str:
    s = orig_ext_src.replace("\r\n", "\n")

    old_em = "    double met = 0.0, sf = 0.0, plc = 0.0, vis = 0.0, async_aet = 0.0, async_wue = 0.0, prb_util = 0.0, emp_bler = 0.0, pre_la_bler = 0.0;"
    new_em = (
        old_em
        + "\n    int64_t partial_retx = 0, nack_leftover_events = 0, lost_leftover_bytes = 0, maxtx_drop_bytes = 0, exp_drop_bytes = 0, byte_imbal = 0, fallback_merges = 0, all8_skips = 0;"
    )
    old_loop_init = "    std::vector<std::array<HarqProc, MAX_HARQ_PROCS>> ue_harq(n_u);"
    new_loop_init = (
        old_loop_init
        + "\n    int64_t c_partial_retx = 0, c_nack_leftover = 0, c_lost_leftover_b = 0, c_maxtx_drop_b = 0, c_exp_drop_b = 0, c_fb_merges = 0, c_all8_skips = 0;"
    )
    old_exp = "if (msgs[mid].due_ns <= now_ns && msgs[mid].rem_to_pull > 0) msgs[mid].rem_to_pull = 0;"
    new_exp = "if (msgs[mid].due_ns <= now_ns && msgs[mid].rem_to_pull > 0) { c_exp_drop_b += msgs[mid].rem_to_pull; msgs[mid].rem_to_pull = 0; }"

    old_harq = """                if (hp_sel >= 0) {
                    auto &hp = ue_harq[u][hp_sel];
                    attempt = hp.attempt + 1;
                    std::vector<HarqSeg> leftover;
                    for (const auto &sg : hp.segs) {
                        if (used_b < cap_b) {
                            int32_t take = std::min(sg.bytes, cap_b - used_b);
                            tx_segs.push_back({sg.msg_idx, take});
                            used_b += take;
                            if (sg.bytes > take) leftover.push_back({sg.msg_idx, sg.bytes - take});
                        } else leftover.push_back(sg);
                    }
                    if (leftover.empty()) { hp.awaiting_retx = false; hp.segs.clear(); }
                    else hp.segs.swap(leftover);
                } else {
                    for (int32_t hp = 0; hp < MAX_HARQ_PROCS; ++hp) if (!ue_harq[u][hp].awaiting_retx) { hp_sel = hp; break; }
                    if (hp_sel < 0) hp_sel = batch % MAX_HARQ_PROCS;"""

    if apply_fix:
        new_harq = """                bool had_leftover = false;
                if (hp_sel >= 0) {
                    auto &hp = ue_harq[u][hp_sel];
                    int32_t orig_attempt = hp.attempt;
                    int64_t orig_ready_ns = hp.ready_retx_ns;
                    attempt = orig_attempt + 1;
                    std::vector<HarqSeg> unsent_leftover;
                    for (const auto &sg : hp.segs) {
                        if (used_b < cap_b) {
                            int32_t take = std::min(sg.bytes, cap_b - used_b);
                            tx_segs.push_back({sg.msg_idx, take});
                            used_b += take;
                            if (sg.bytes > take) unsent_leftover.push_back({sg.msg_idx, sg.bytes - take});
                        } else unsent_leftover.push_back(sg);
                    }
                    hp.awaiting_retx = false;
                    hp.segs.clear();
                    if (!unsent_leftover.empty()) {
                        had_leftover = true;
                        ++c_partial_retx;
                        int32_t hp_left = -1;
                        for (int32_t h2 = 0; h2 < MAX_HARQ_PROCS; ++h2) {
                            if (h2 != hp_sel && !ue_harq[u][h2].awaiting_retx) { hp_left = h2; break; }
                        }
                        if (hp_left >= 0) {
                            auto &hl = ue_harq[u][hp_left];
                            hl.awaiting_retx = true;
                            hl.attempt = orig_attempt;
                            hl.ready_retx_ns = orig_ready_ns;
                            hl.segs = std::move(unsent_leftover);
                        } else {
                            ++c_fb_merges;
                            hp.awaiting_retx = true;
                            hp.attempt = orig_attempt;
                            hp.ready_retx_ns = orig_ready_ns;
                            hp.segs = std::move(unsent_leftover);
                        }
                    }
                } else {
                    for (int32_t hp = 0; hp < MAX_HARQ_PROCS; ++hp) if (!ue_harq[u][hp].awaiting_retx) { hp_sel = hp; break; }
                    if (hp_sel < 0) { ++c_all8_skips; continue; } /* All 8 HARQ processes active: never clobber an active HARQ process */"""
    else:
        new_harq = """                bool had_leftover = false;
                if (hp_sel >= 0) {
                    auto &hp = ue_harq[u][hp_sel];
                    attempt = hp.attempt + 1;
                    std::vector<HarqSeg> leftover;
                    for (const auto &sg : hp.segs) {
                        if (used_b < cap_b) {
                            int32_t take = std::min(sg.bytes, cap_b - used_b);
                            tx_segs.push_back({sg.msg_idx, take});
                            used_b += take;
                            if (sg.bytes > take) leftover.push_back({sg.msg_idx, sg.bytes - take});
                        } else leftover.push_back(sg);
                    }
                    if (leftover.empty()) { hp.awaiting_retx = false; hp.segs.clear(); }
                    else { had_leftover = true; ++c_partial_retx; hp.segs.swap(leftover); }
                } else {
                    for (int32_t hp = 0; hp < MAX_HARQ_PROCS; ++hp) if (!ue_harq[u][hp].awaiting_retx) { hp_sel = hp; break; }
                    if (hp_sel < 0) hp_sel = batch % MAX_HARQ_PROCS;"""

    old_nack = """                } else {
                    if (attempt < MAX_HARQ_TX) {
                        auto &hp = ue_harq[u][hp_sel];
                        hp.awaiting_retx = true; hp.attempt = attempt; hp.ready_retx_ns = fb_pub; hp.segs = std::move(tx_segs);
                        ctrl_q.push_back({fb_pub, 2, u, slot_start, serial, 0, used_b, 0, 0, 0});
                    } else {
                        ctrl_q.push_back({fb_pub, 1, u, slot_start, serial, bsr_idx, 0, 0, 0, 0});
                    }
                }"""

    if apply_fix:
        new_nack = """                } else {
                    if (attempt < MAX_HARQ_TX) {
                        auto &hp = ue_harq[u][hp_sel];
                        if (had_leftover) ++c_nack_leftover;
                        if (hp.awaiting_retx && !hp.segs.empty()) {
                            std::vector<HarqSeg> merged = std::move(tx_segs);
                            merged.insert(merged.end(), hp.segs.begin(), hp.segs.end());
                            hp.segs = std::move(merged);
                        } else {
                            hp.segs = std::move(tx_segs);
                        }
                        hp.awaiting_retx = true; hp.attempt = attempt; hp.ready_retx_ns = fb_pub;
                        ctrl_q.push_back({fb_pub, 2, u, slot_start, serial, 0, used_b, 0, 0, 0});
                    } else {
                        c_maxtx_drop_b += used_b;
                        ctrl_q.push_back({fb_pub, 1, u, slot_start, serial, bsr_idx, 0, 0, 0, 0});
                    }
                }"""
    else:
        new_nack = """                } else {
                    if (attempt < MAX_HARQ_TX) {
                        auto &hp = ue_harq[u][hp_sel];
                        if (had_leftover && !hp.segs.empty()) {
                            ++c_nack_leftover;
                            c_lost_leftover_b += hp.payload_bytes();
                        }
                        hp.awaiting_retx = true; hp.attempt = attempt; hp.ready_retx_ns = fb_pub; hp.segs = std::move(tx_segs);
                        ctrl_q.push_back({fb_pub, 2, u, slot_start, serial, 0, used_b, 0, 0, 0});
                    } else {
                        c_maxtx_drop_b += used_b;
                        ctrl_q.push_back({fb_pub, 1, u, slot_start, serial, bsr_idx, 0, 0, 0, 0});
                    }
                }"""

    old_ret = "    em.pre_la_bler = (ch.init_tx_cnt > 0) ? ((double)ch.pre_la_init_nack_cnt / (double)ch.init_tx_cnt) : 0.0;"
    new_ret = (
        old_ret
        + """
    int64_t tot_radio = 0, tot_acct = c_maxtx_drop_b + c_exp_drop_b;
    for (const auto &m : msgs) { tot_radio += m.radio_bytes; tot_acct += m.acked_bytes + m.rem_to_pull; }
    for (int32_t u = 0; u < n_u; ++u) for (int32_t h = 0; h < MAX_HARQ_PROCS; ++h) if (ue_harq[u][h].awaiting_retx) tot_acct += ue_harq[u][h].payload_bytes();
    em.partial_retx = c_partial_retx;
    em.nack_leftover_events = c_nack_leftover;
    em.lost_leftover_bytes = c_lost_leftover_b;
    em.maxtx_drop_bytes = c_maxtx_drop_b;
    em.exp_drop_bytes = c_exp_drop_b;
    em.byte_imbal = tot_radio - tot_acct;
    em.fallback_merges = c_fb_merges;
    em.all8_skips = c_all8_skips;"""
    )

    old_agg_init = "            double s_met = 0, s_sf = 0, s_plc = 0, s_vis = 0, s_aet = 0, s_wue = 0, s_prb = 0, s_bler = 0, s_pre_bler = 0;"
    new_agg_init = old_agg_init + "\n            int64_t t_pr = 0, t_nl = 0, t_lb = 0, t_md = 0, t_ed = 0, t_bi = 0, t_fm = 0, t_a8 = 0;"
    old_agg_acc = "                s_aet += m.async_aet; s_wue += m.async_wue; s_prb += m.prb_util; s_bler += m.emp_bler; s_pre_bler += m.pre_la_bler;"
    new_agg_acc = (
        old_agg_acc
        + "\n                t_pr += m.partial_retx; t_nl += m.nack_leftover_events; t_lb += m.lost_leftover_bytes; t_md += m.maxtx_drop_bytes; t_ed += m.exp_drop_bytes; t_bi += std::abs(m.byte_imbal); t_fm += m.fallback_merges; t_a8 += m.all8_skips;"
    )
    old_agg_out = '                << ", \\"pre_la_init_bler\\": " << (s_pre_bler * inv_n);'
    new_agg_out = (
        '                << ", \\"pre_la_init_bler\\": " << (s_pre_bler * inv_n)'
        ' << ", \\"partial_retx_cnt\\": " << t_pr'
        ' << ", \\"nack_leftover_cnt\\": " << t_nl'
        ' << ", \\"lost_leftover_bytes\\": " << t_lb'
        ' << ", \\"maxtx_drop_bytes\\": " << t_md'
        ' << ", \\"expired_drop_bytes\\": " << t_ed'
        ' << ", \\"byte_imbalance\\": " << t_bi'
        ' << ", \\"fallback_merge_cnt\\": " << t_fm'
        ' << ", \\"all8_skip_cnt\\": " << t_a8;'
    )

    old_main_anchor = "int main(int argc, char **argv) {"
    new_main_anchor = _UNIT_TEST_HARQ_BLOCK + "\nint main(int argc, char **argv) {\n    for (int i = 1; i < argc; ++i) {\n        if (std::string(argv[i]) == \"--unit-test-harq-conservation\") return run_harq_byte_conservation_unit_test();\n    }"

    for a, b in [
        (old_em, new_em),
        (old_loop_init, new_loop_init),
        (old_exp, new_exp),
        (old_harq, new_harq),
        (old_nack, new_nack),
        (old_ret, new_ret),
        (old_agg_init, new_agg_init),
        (old_agg_acc, new_agg_acc),
        (old_agg_out, new_agg_out),
        (old_main_anchor, new_main_anchor),
    ]:
        if a not in s:
            raise RuntimeError(f"Anchor not found in C++17 source: {a[:80]!r}")
        s = s.replace(a, b, 1)
    return s


def ensure_v92_harqfix_cpp_source(out_src: Path = CPP_V92_HARQFIX_SRC) -> Path:
    ensure_v91_ext_cpp_source()
    orig_ext = CPP_V91_EXT_SRC.read_text(encoding="utf-8")
    fixed_txt = _build_harqfix_cpp_text(orig_ext, apply_fix=True)
    out_bytes = fixed_txt.encode("utf-8")
    if not out_src.exists() or out_src.read_bytes() != out_bytes:
        out_src.write_bytes(out_bytes)
    return out_src


def _compile_cpp(src_p: Path, exe_p: Path) -> None:
    exe_p.parent.mkdir(parents=True, exist_ok=True)
    src_r = src_p.resolve()
    exe_r = exe_p.resolve()
    src_arg = src_r.relative_to(ROOT).as_posix() if src_r.is_relative_to(ROOT) else src_r.as_posix()
    out_arg = exe_r.relative_to(ROOT).as_posix() if exe_r.is_relative_to(ROOT) else exe_r.as_posix()
    if IS_WINDOWS:
        gpp_bin = str(MINGW_BIN_DIR / "g++.exe")
        b_flags: List[str] = []
        for pref in MINGW_REL_LINK_PREFIXES:
            b_flags.extend(["-B", pref])
        cmd = [
            gpp_bin,
            "-std=c++17",
            "-O3",
            "-fno-fast-math",
            "-ffp-contract=off",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-static",
            *b_flags,
            "-o",
            out_arg,
            src_arg,
        ]
    else:
        gpp_bin = os.environ.get("CXX") or shutil.which("g++") or "g++"
        cmd = [
            gpp_bin,
            "-std=c++17",
            "-O3",
            "-fno-fast-math",
            "-ffp-contract=off",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-o",
            out_arg,
            src_arg,
            "-lm",
        ]
    r = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120)
    if r.returncode != 0:
        raise RuntimeError(f"C++17 build failed for {src_p}:\nSTDOUT:\n{r.stdout}\nSTDERR:\n{r.stderr}")


def compile_v92_harqfix_cpp(out_exe: Path = CPP_V92_HARQFIX_EXE, force: bool = False) -> Path:
    src_p = ensure_v92_harqfix_cpp_source()
    if force or not _is_binary_fresh(out_exe, (src_p,)):
        _compile_cpp(src_p, out_exe)
    return out_exe


def two_pool_independent_bootstrap(
    mat_a: Sequence[Sequence[float]],
    mat_b: Sequence[Sequence[float]],
    n_boot: int = 20_000,
    seed: int = 20261211,
) -> dict:
    """Two-pool independent seed bootstrap paired ONLY on environment episode cluster."""
    sa, sb = len(mat_a), len(mat_b)
    n_ep = len(mat_a[0])
    assert sa > 0 and sb > 0 and n_ep > 0
    assert all(len(r) == n_ep for r in mat_a) and all(len(r) == n_ep for r in mat_b)
    mean_a = sum(sum(r) for r in mat_a) / float(sa * n_ep)
    mean_b = sum(sum(r) for r in mat_b) / float(sb * n_ep)
    obs = mean_a - mean_b
    rng = random.Random(seed)
    boots: List[float] = []
    for _ in range(n_boot):
        ca = [0] * sa
        for _ in range(sa):
            ca[rng.randrange(sa)] += 1
        cb = [0] * sb
        for _ in range(sb):
            cb[rng.randrange(sb)] += 1
        ie = [rng.randrange(n_ep) for _ in range(n_ep)]
        ta = 0.0
        for s_i, mult in enumerate(ca):
            if mult:
                row = mat_a[s_i]
                ta += mult * sum(row[e] for e in ie)
        tb = 0.0
        for s_i, mult in enumerate(cb):
            if mult:
                row = mat_b[s_i]
                tb += mult * sum(row[e] for e in ie)
        boots.append(ta / float(sa * n_ep) - tb / float(sb * n_ep))
    boots.sort()
    lo = boots[int(0.025 * n_boot)]
    hi = boots[int(0.975 * n_boot)]
    p_le = (1 + sum(1 for x in boots if x <= 0.0)) / float(n_boot + 1)
    p_ge = (1 + sum(1 for x in boots if x >= 0.0)) / float(n_boot + 1)
    p2 = min(1.0, 2.0 * min(p_le, p_ge))
    return {
        "mean_a_pct": round(mean_a * 100.0, 4),
        "mean_b_pct": round(mean_b * 100.0, 4),
        "mean_diff_pp": round(obs * 100.0, 4),
        "ci95_pp": [round(lo * 100.0, 4), round(hi * 100.0, 4)],
        "p_two_sided": round(p2, 6),
        "n_boot": n_boot,
        "resampling_design": "independent_two_pool_seed_bootstrap_paired_on_episode_cluster",
    }


def _build_all_audit_cpp_specs() -> List[dict]:
    bundles = _load_all_cert19_bundles()
    all_specs = _make_cpp_cert19_specs(bundles, E3_SEEDS_10)
    keep_arms = {
        "PredVQ_v9_1_Adapt",
        "LinearIdxV91_46p",
        "HardPLC_PredVQ_v9_1",
        "NoVQ_v9_1_lam6.0",
        "PredVQ_v8_Adapt",
        "QMIX_2Tier_5s_FullShell",
        "CausalExact1Batch_BnB_v2",
    }
    specs = [s for s in all_specs if s["arm"] in keep_arms]
    lyap_b = json.loads(
        (ROOT / "r20_6g_tsn/artifacts/v9_1_ext_lyap_cppo_20261209/v9_1_ext_lyap_cppo_10seeds.json").read_text(encoding="utf-8")
    )
    for sd in E3_SEEDS_10:
        specs.append(make_cpp_lyap_cppo_spec(lyap_b["checkpoints_best_val_by_timing"]["cfg1_colocated_k2"][str(sd)], sd, "Lyap_CPPO_PID"))
        specs.append(make_cpp_lyap_cppo_spec(lyap_b["checkpoints_final_iter_by_timing"]["cfg1_colocated_k2"][str(sd)], sd, "Lyap_CPPO_PID_FinalIter"))
    ir_b = json.loads((ROOT / INDEP_RETRAIN_WEIGHTS_PATH).read_text(encoding="utf-8"))
    ir_bv = ir_b["checkpoints_best_val"]["predvq_v9_1_indep"]
    ir_fi = ir_b["checkpoints_final_iter"]["predvq_v9_1_indep"]
    hv = v91_hyper_vector(V91_FROZEN_ARCH)
    for sd in INDEP_RETRAIN_SEEDS_10:
        ss = str(sd)
        specs.append({
            "arm": "IndepRetrain_Adapt",
            "seed": sd,
            "kind": "predvq_v9_1_mlp",
            "mode_code": 0,
            "mask_class_id": 1,
            "use_vq": True,
            "fixed_risk_s": -1.0,
            "eta_pred": V91_FROZEN_ARCH.eta_pred,
            "theta": ir_bv[ss],
            "hyper": hv,
        })
        specs.append({
            "arm": "IndepRetrain_FinalIter",
            "seed": sd,
            "kind": "predvq_v9_1_mlp",
            "mode_code": 0,
            "mask_class_id": 1,
            "use_vq": True,
            "fixed_risk_s": -1.0,
            "eta_pred": V91_FROZEN_ARCH.eta_pred,
            "theta": ir_fi[ss],
            "hyper": hv,
        })
    return specs


def _agg_cpp_rows(rows: Sequence[dict]) -> Dict[str, Dict[str, dict]]:
    grouped: Dict[Tuple[str, str], List[dict]] = {}
    for r in rows:
        grouped.setdefault((r["regime"], r["arm"]), []).append(r["agg"])
    out: Dict[str, Dict[str, dict]] = {}
    for (rg, arm), lst in sorted(grouped.items()):
        n = len(lst)
        out.setdefault(rg, {})[arm] = {
            "n_seeds": n,
            "sla_pct": round(sum(x["met"] for x in lst) / n * 100.0, 2),
            "async_pct": round(sum(x["async"] for x in lst) / n * 100.0, 2),
            "wue_pct": round(sum(x["wue"] for x in lst) / n * 100.0, 2),
            "emp_init_bler_pct": round(sum(x["emp_init_bler"] for x in lst) / n * 100.0, 2),
            "pre_la_init_bler_pct": round(sum(x["pre_la_init_bler"] for x in lst) / n * 100.0, 2),
            "partial_retx_cnt": int(sum(x["partial_retx_cnt"] for x in lst)),
            "nack_leftover_cnt": int(sum(x["nack_leftover_cnt"] for x in lst)),
            "lost_leftover_bytes": int(sum(x["lost_leftover_bytes"] for x in lst)),
            "maxtx_drop_bytes": int(sum(x["maxtx_drop_bytes"] for x in lst)),
            "expired_drop_bytes": int(sum(x["expired_drop_bytes"] for x in lst)),
            "byte_imbalance": int(sum(x["byte_imbalance"] for x in lst)),
            "fallback_merge_cnt": int(sum(x["fallback_merge_cnt"] for x in lst)),
            "all8_skip_cnt": int(sum(x["all8_skip_cnt"] for x in lst)),
        }
    return out


def _compute_two_pool_bootstrap_table() -> dict:
    d_c19 = json.loads((ROOT / "r20_6g_tsn/artifacts/v9_1_predvq_cert19_final_20261208/v9_1_cert19_full_details.json").read_text(encoding="utf-8"))
    d_r20 = json.loads((ROOT / "r20_6g_tsn/artifacts/v9_1_rep20_replication_20261208/v9_1_rep20_full_details.json").read_text(encoding="utf-8"))
    d_bi = json.loads((ROOT / "r20_6g_tsn/artifacts/v9_1_blind_indep_retrain_20261210/v9_1_blind_indep_retrain_details.json").read_text(encoding="utf-8"))
    d_bs = json.loads((ROOT / "r20_6g_tsn/artifacts/v9_1_blind_supp_controls_20261210/v9_1_blind_supp_controls_details.json").read_text(encoding="utf-8"))

    def _ind(ind_r_by, arm, ss, field):
        mats = []
        for s in ss:
            by_ep: Dict[int, List[float]] = {}
            for rec in ind_r_by[arm][s]:
                by_ep.setdefault(rec["ep"], []).append(float(rec[field]))
            mats.append([sum(by_ep[ep]) / len(by_ep[ep]) for ep in sorted(by_ep)])
        return mats

    def _str3(sh_r_by, arm, ss):
        rgs = ("imp_high_bler_20pct", "phy_olla_inspired_shock", "ns_bler_recover_28pct_10s")
        mats = []
        for s in ss:
            d = sh_r_by[arm][s]
            by_ep: Dict[int, List[float]] = {}
            for rg in rgs:
                for rec in d[rg]:
                    by_ep.setdefault(rec["ep"], []).append(float(rec["met"]))
            mats.append([sum(by_ep[ep]) / len(by_ep[ep]) for ep in sorted(by_ep)])
        return mats

    def _tight(sh_r_by, arm, ss):
        mats = []
        for s in ss:
            by_ep = {rec["ep"]: float(rec["met"]) for rec in sh_r_by[arm][s]["ood_sla_tighten_pure"]}
            mats.append([by_ep[ep] for ep in sorted(by_ep)])
        return mats

    def _eesm(eesm_raw, sc, arm, ss, field):
        return [[float(x) for x in eesm_raw[sc][arm][s][field]] for s in ss]

    orig_ss = [str(s) for s in E3_SEEDS_10]
    ind_ss = [str(s) for s in INDEP_RETRAIN_SEEDS_10]
    out: Dict[str, dict] = {}
    for sl_nm, d_orig in (("cert19", d_c19), ("rep20", d_r20)):
        bi_sl = d_bi[sl_nm]
        bs_sl = d_bs[sl_nm]
        orig_ind = d_orig["ind_r_by"] if "ind_r_by" in d_orig else d_orig["panel_a_raw"]["ind_r_by"]
        orig_sh = d_orig["sh_r_by"] if "sh_r_by" in d_orig else d_orig["panel_a_raw"]["sh_r_by"]
        sl_res: Dict[str, dict] = {}
        for ir_arm in ("IndepRetrain_Adapt", "IndepRetrain_FinalIter"):
            for cmp_arm, src_ind, src_sh, src_eesm in (
                ("PredVQ_v9_1_Adapt", orig_ind, orig_sh, None),
                ("Linear46_CPPO_BestVal", bs_sl["ind_r_by"], bs_sl["sh_r_by"], bs_sl["eesm_raw"]),
                ("Linear46_CPPO_FinalIter", bs_sl["ind_r_by"], bs_sl["sh_r_by"], bs_sl["eesm_raw"]),
            ):
                key = f"{ir_arm}_vs_{cmp_arm}"
                entry = {
                    "nom_async": two_pool_independent_bootstrap(_ind(bi_sl["ind_r_by"], ir_arm, ind_ss, "async"), _ind(src_ind, cmp_arm, orig_ss, "async"), 20_000, 20261211),
                    "stress3_sla": two_pool_independent_bootstrap(_str3(bi_sl["sh_r_by"], ir_arm, ind_ss), _str3(src_sh, cmp_arm, orig_ss), 20_000, 20261212),
                    "tighten_sla": two_pool_independent_bootstrap(_tight(bi_sl["sh_r_by"], ir_arm, ind_ss), _tight(src_sh, cmp_arm, orig_ss), 20_000, 20261213),
                }
                if src_eesm is not None:
                    entry["eesm_nom_async"] = two_pool_independent_bootstrap(_eesm(bi_sl["eesm_raw"], "eesm_nom", ir_arm, ind_ss, "async"), _eesm(src_eesm, "eesm_nom", cmp_arm, orig_ss, "async"), 20_000, 20261214)
                    entry["eesm_bler20_sla"] = two_pool_independent_bootstrap(_eesm(bi_sl["eesm_raw"], "eesm_bler20", ir_arm, ind_ss, "sla"), _eesm(src_eesm, "eesm_bler20", cmp_arm, orig_ss, "sla"), 20_000, 20261215)
                sl_res[key] = entry
        out[sl_nm] = sl_res
    return out


def execute_harqfix_and_stats_audit(workers: int = 14) -> dict:
    t0 = time.perf_counter()
    prior = run_audit_v91_blind_supp_controls()
    assert prior["total_locks"] == 397

    fixed_exe = compile_v92_harqfix_cpp(force=True)
    ut = subprocess.run([str(fixed_exe.resolve()), "--unit-test-harq-conservation"], capture_output=True, text=True, check=True)
    assert "HARQ_BYTE_CONSERVATION_UNIT_TEST: PASS" in ut.stdout

    # Build instrumented pre-fix binary in temp dir (zero modification to locked v9_1_ext.cpp!)
    specs = _build_all_audit_cpp_specs()
    HARQFIX_OUT_DIR.mkdir(parents=True, exist_ok=True)
    ensure_v91_ext_cpp_source()
    orig_ext_txt = CPP_V91_EXT_SRC.read_text(encoding="utf-8")

    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        prefix_src = tdp / "sim_prefix_inst.cpp"
        prefix_exe = tdp / ("sim_prefix_inst.exe" if IS_WINDOWS else "sim_prefix_inst")
        prefix_src.write_text(_build_harqfix_cpp_text(orig_ext_txt, apply_fix=False), encoding="utf-8")
        _compile_cpp(prefix_src, prefix_exe)

        pol_p = tdp / "policies.json"
        pol_p.write_text(json.dumps(specs), encoding="utf-8")

        # Export synchronized CERT19 & REP20 EESM-BLER20 episodes (N=104 each) to measure true post-fix cross-stack delta!
        sync_c19_p = tdp / "sync_cert19_eesm_bler20.json"
        sync_r20_p = tdp / "sync_rep20_eesm_bler20.json"
        export_python_sync_episodes_for_cpp_v8("cert", list(range(3000, 3104)), "eesm_bler20", sync_c19_p, num_ues=16, allow_cert=True)
        export_python_sync_episodes_for_cpp_v8("cert", list(range(4000, 4104)), "eesm_bler20", sync_r20_p, num_ues=16, allow_cert=True)

        jobs = []
        for sl_nm, ep_s in (("cert19", 3000), ("rep20", 4000)):
            for tag, exe_p in (("prefix", prefix_exe), ("fixed", fixed_exe)):
                for rg in CPP_7_REGIMES:
                    jobs.append((sl_nm, tag, rg, ep_s, exe_p, None))
        # Sync CERT19 & REP20 EESM-BLER20 on BOTH prefix and fixed
        jobs.append(("cert19_sync", "prefix", "cpp_16ue_eesm_bler20", 3000, prefix_exe, sync_c19_p))
        jobs.append(("cert19_sync", "fixed", "cpp_16ue_eesm_bler20", 3000, fixed_exe, sync_c19_p))
        jobs.append(("rep20_sync", "prefix", "cpp_16ue_eesm_bler20", 4000, prefix_exe, sync_r20_p))
        jobs.append(("rep20_sync", "fixed", "cpp_16ue_eesm_bler20", 4000, fixed_exe, sync_r20_p))

        def _run_job(job):
            sl_nm, tag, rg, ep_s, exe_p, sync_p = job
            out_p = tdp / f"out_{sl_nm}_{tag}_{rg}.json"
            cmd = [
                str(exe_p.resolve()),
                "--policies", str(pol_p.resolve()),
                "--out", str(out_p.resolve()),
                "--ep-start", str(ep_s),
                "--ep-count", "104",
                "--regime", rg,
            ]
            if sync_p is not None:
                cmd.extend(["--sync-episodes", str(sync_p.resolve())])
            subprocess.run(cmd, check=True, capture_output=True)
            rows = json.loads(out_p.read_text(encoding="utf-8"))["results"]
            print(f"  [HARQ-AUDIT] done {sl_nm:11s} {tag:6s} {rg:22s} ({time.perf_counter()-t0:.1f}s)", flush=True)
            return sl_nm, tag, rows

        collected: Dict[Tuple[str, str], List[dict]] = {}
        with ThreadPoolExecutor(max_workers=workers) as ex:
            for sl_nm, tag, rows in ex.map(_run_job, jobs):
                collected.setdefault((sl_nm, tag), []).extend(rows)

    c19_pre = _agg_cpp_rows(collected[("cert19", "prefix")])
    c19_fix = _agg_cpp_rows(collected[("cert19", "fixed")])
    r20_pre = _agg_cpp_rows(collected[("rep20", "prefix")])
    r20_fix = _agg_cpp_rows(collected[("rep20", "fixed")])
    sync_pre = _agg_cpp_rows(collected[("cert19_sync", "prefix")])["cpp_16ue_eesm_bler20"]
    sync_fix = _agg_cpp_rows(collected[("cert19_sync", "fixed")])["cpp_16ue_eesm_bler20"]
    sync_r20_pre = _agg_cpp_rows(collected[("rep20_sync", "prefix")])["cpp_16ue_eesm_bler20"]
    sync_r20_fix = _agg_cpp_rows(collected[("rep20_sync", "fixed")])["cpp_16ue_eesm_bler20"]

    # Hard assertion: STRICT ZERO BYTE IMBALANCE on 100% of episodes across CERT19 + REP20 + sync in fixed C++17!
    for label, tbl in (("cert19_fixed", c19_fix), ("rep20_fixed", r20_fix)):
        for rg, arms in tbl.items():
            for arm, d in arms.items():
                if d["byte_imbalance"] != 0 or d["lost_leftover_bytes"] != 0:
                    raise AssertionError(f"Byte conservation violated in {label}/{rg}/{arm}: {d}")
    for label, tbl in (("cert19_sync_fixed", sync_fix), ("rep20_sync_fixed", sync_r20_fix)):
        for arm, d in tbl.items():
            if d["byte_imbalance"] != 0 or d["lost_leftover_bytes"] != 0:
                raise AssertionError(f"Byte conservation violated in {label}/{arm}: {d}")

    # Cross-language parity check directly against fixed C++17 binary (8 arms x 48 snapshots = 384 checks:
    # 6 original arms = 288 + 2 IndepRetrain checkpoints = 96 -> 0/384 mismatches!)
    print("  [HARQ-AUDIT] Verifying cross-language grant parity (0/384 = 8 arms x 48 snapshots) against v9_2_harqfix...", flush=True)
    bundles = _load_all_cert19_bundles()
    spec_by_arm_seed = {(s["arm"], s["seed"]): s for s in specs}
    v91_parity_pairs = [
        (spec_by_arm_seed[(arm, 11)], _make_cert19_policy(arm, 11, bundles))
        for arm in ("PredVQ_v9_1_Adapt", "HardPLC_PredVQ_v9_1", "NoVQ_v9_1_lam6.0", "LinearIdxV91_46p", "PredVQ_v8_Adapt")
    ]
    ir_b = json.loads((ROOT / INDEP_RETRAIN_WEIGHTS_PATH).read_text(encoding="utf-8"))
    for ir_arm, ck_key in (("IndepRetrain_Adapt", "checkpoints_best_val"), ("IndepRetrain_FinalIter", "checkpoints_final_iter")):
        v91_parity_pairs.append((
            spec_by_arm_seed[(ir_arm, 101)],
            PredVQv91CausalPolicy(ir_b[ck_key]["predvq_v9_1_indep"]["101"], ir_arm, arch=V91_FROZEN_ARCH),
        ))
    lyap_b = json.loads(
        (ROOT / "r20_6g_tsn/artifacts/v9_1_ext_lyap_cppo_20261209/v9_1_ext_lyap_cppo_10seeds.json").read_text(encoding="utf-8")
    )
    lyap_par_pair = (
        spec_by_arm_seed[("Lyap_CPPO_PID", 11)],
        LyapCPPOPIDCausalPolicy(lyap_b["checkpoints_best_val_by_timing"]["cfg1_colocated_k2"]["11"], "Lyap_CPPO_PID"),
    )
    orig_ext_exe = _v91_ext_mod.CPP_V91_EXT_EXE
    orig_compile_fn = _v91_ext_mod.compile_v91_ext_cpp_stack
    try:
        _v91_ext_mod.CPP_V91_EXT_EXE = fixed_exe
        _v91_ext_mod.compile_v91_ext_cpp_stack = lambda *a, **kw: fixed_exe
        with tempfile.TemporaryDirectory() as td_par:
            parity_v92 = _v91_ext_mod.verify_cross_language_grant_parity_v91_ext(
                v91_parity_pairs, lyap_par_pair, Path(td_par), arch=V91_FROZEN_ARCH, n_snapshots=48
            )
    finally:
        _v91_ext_mod.CPP_V91_EXT_EXE = orig_ext_exe
        _v91_ext_mod.compile_v91_ext_cpp_stack = orig_compile_fn
    assert parity_v92["total_mismatches"] == 0 and parity_v92["total_snapshot_checks"] == 384

    # Compute exact 20,000-draw two-pool independent-seed bootstrap table
    print("  [HARQ-AUDIT] Computing 20,000-draw two-pool independent-seed bootstrap...", flush=True)
    two_pool = _compute_two_pool_bootstrap_table()

    # Totals of pre-fix bug triggers
    def _bug_totals(tbl):
        return {
            "partial_retx_cnt": sum(d["partial_retx_cnt"] for arms in tbl.values() for d in arms.values()),
            "nack_leftover_overwrite_cnt": sum(d["nack_leftover_cnt"] for arms in tbl.values() for d in arms.values()),
            "lost_leftover_bytes": sum(d["lost_leftover_bytes"] for arms in tbl.values() for d in arms.values()),
            "total_byte_imbalance_bytes": sum(d["byte_imbalance"] for arms in tbl.values() for d in arms.values()),
            "fallback_merge_cnt": sum(d["fallback_merge_cnt"] for arms in tbl.values() for d in arms.values()),
            "all8_skip_cnt": sum(d["all8_skip_cnt"] for arms in tbl.values() for d in arms.values()),
        }

    # Cross-stack sync decomposition on CERT19 & REP20 (Python EESM-BLER20 vs Fixed sync C++17 vs PRNG C++17)
    s19 = json.loads((ROOT / "r20_6g_tsn/artifacts/v9_1_predvq_cert19_final_20261208/summary_v9_1_cert19.json").read_text(encoding="utf-8"))
    s20 = json.loads((ROOT / "r20_6g_tsn/artifacts/v9_1_rep20_replication_20261208/summary_v9_1_rep20.json").read_text(encoding="utf-8"))
    py_e20_c19 = s19["panel_c_cert19_generalization_11regimes"]["eesm_bler20"]
    py_e20_r20 = s20["panel_eesm_rep20_python"]["eesm_bler20"]

    def _make_sync_decomp(py_e20, s_pre, s_fix, prng_fix):
        out_d = {}
        for arm in ("PredVQ_v9_1_Adapt", "PredVQ_v8_Adapt", "LinearIdxV91_46p", "HardPLC_PredVQ_v9_1", "NoVQ_v9_1_lam6.0"):
            if arm not in py_e20 or arm not in s_fix:
                continue
            py_sla = py_e20[arm]["sla"]["mean"] * 100.0
            pre_s = s_pre[arm]["sla_pct"]
            fix_s = s_fix[arm]["sla_pct"]
            fix_p = prng_fix["cpp_16ue_eesm_bler20"][arm]["sla_pct"]
            out_d[arm] = {
                "python_eesm_bler20_sla_pct": round(py_sla, 2),
                "prefix_sync_cpp17_sla_pct": pre_s,
                "fixed_sync_cpp17_sla_pct": fix_s,
                "fixed_prng_cpp17_sla_pct": fix_p,
                "fixed_stack_mechanics_delta_pp": round(fix_s - py_sla, 2),
                "fixed_prng_delta_pp": round(fix_p - fix_s, 2),
            }
        return out_d

    summary = {
        "version": "v9_1_harqfix_and_stats_audit_20261211",
        "epistemic_status": "read_only_bugfix_and_statistical_correction_audit_non_confirmatory",
        "prior_locks_verified": 397,
        "harq_unit_test_passed": True,
        "harq_unit_test_stdout": ut.stdout.strip(),
        "parity_v92_harqfix": parity_v92,
        "fixed_cpp17_zero_byte_imbalance_verified": True,
        "prefix_bug_totals_cert19": _bug_totals(c19_pre),
        "prefix_bug_totals_rep20": _bug_totals(r20_pre),
        "fixed_totals_cert19": _bug_totals(c19_fix),
        "fixed_totals_rep20": _bug_totals(r20_fix),
        "cert19_cpp17_prefix": c19_pre,
        "cert19_cpp17_fixed": c19_fix,
        "rep20_cpp17_prefix": r20_pre,
        "rep20_cpp17_fixed": r20_fix,
        "cert19_sync_eesm_bler20_prefix": sync_pre,
        "cert19_sync_eesm_bler20_fixed": sync_fix,
        "rep20_sync_eesm_bler20_prefix": sync_r20_pre,
        "rep20_sync_eesm_bler20_fixed": sync_r20_fix,
        "cert19_fixed_cross_stack_decomposition": _make_sync_decomp(py_e20_c19, sync_pre, sync_fix, c19_fix),
        "rep20_fixed_cross_stack_decomposition": _make_sync_decomp(py_e20_r20, sync_r20_pre, sync_r20_fix, r20_fix),
        "two_pool_independent_seed_bootstrap_20k": two_pool,
        "wall_seconds": round(time.perf_counter() - t0, 2),
    }
    HARQFIX_SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Lock the 3 new immutable files (cpp source, audit script, summary json)
    lock_files = [
        "r20_6g_tsn/std_rl/c_kernel/indep_nr_tsn_stack_sim_v9_2_harqfix.cpp",
        "r20_6g_tsn/std_rl/v9_1_harqfix_and_stats_audit.py",
        "r20_6g_tsn/artifacts/v9_1_harqfix_and_stats_audit_20261211/summary_v9_1_harqfix_and_stats.json",
    ]
    lock_doc = {
        "version": "v9_1_harqfix_and_stats_audit_20261211",
        "prior_total_locks": 397,
        "new_locks": len(lock_files),
        "total_locks": 397 + len(lock_files),
        "files": {rel: sha256_file(ROOT / rel) for rel in lock_files},
    }
    HARQFIX_LOCK_PATH.write_text(json.dumps(lock_doc, indent=2), encoding="utf-8")
    print(f"COMPLETED v9_1_harqfix_and_stats_audit in {summary['wall_seconds']}s | total_locks={lock_doc['total_locks']}", flush=True)
    return summary


if __name__ == "__main__":
    execute_harqfix_and_stats_audit()
