r"""Context-Aware Full-Manuscript Provenance, Bolding-Integrity, Anti-Jargon, Completeness, & 6-Page Audit for `v9.1` `main.tex` / `main.pdf`.

Enforces seven orthogonal verification gates across the entire `392/392` locked evidence chain:
  1. Cryptographic Lock Integrity: Calls `run_audit_v91_cert19()`, `_verify_fortification_locks()`,
     `run_audit_v91_rep20()`, `run_audit_v91_ext_lyap_cppo()`, `run_audit_v91_dev64_diag()`,
     `run_audit_v91_dev64_rl_attrib()`, `run_audit_v91_dev64_indep_retrain()`, and
     `run_audit_v91_blind_indep_retrain()` (`392/392` SHA-256 locks);
  2. Strict Anti-Jargon & Misattribution Ban: Forbids internal slice/version/code tokens (`CERT16/17/18/19`, `REP20`,
     `DEV64`, `DEV104`, `OARC`, `v7.`, `v8.`, `v9.`, `v9_`, `SHA-256`, `assert_zero_fallback`, `Bkstp`, `fb=0`,
     raw snake_case regime IDs, naive `99.81%` Clopper-Pearson, over-broad `100% class-name-free`, and stale physics/RAM claims);
  3. Foundational Citations, 2026 DOIs/arXiv IDs, BibTeX Style Controls, & Mandatory Red-Team Disclosures;
  4. Strict Table I & Table II Bolding-Integrity Gate: Asserts that NO `\mathbf{...}` number in Table I or Table II
     is strictly smaller than another displayed value in the same Table I column or Table II row metric;
  5. Exact JSON Anchors & Context-Bound `(subject, value)` Co-Occurrence Checks;
  6. Exhaustive Decimal `%` & Signed `pp` Provenance Scan;
  7. Exact 6-Page US Letter PDF + Zero-Tolerance Full Font-Embedding/Subsetting & Zero-Type-3 Preflight Gate.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import sys
from typing import List, Set, Tuple
import zlib

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from r20_6g_tsn.hetero_vq.config import sha256_file
from r20_6g_tsn.hetero_vq.sci_extensions_v4 import _softplus
from tools.audit_v9_1_blind_indep_retrain import run_audit_v91_blind_indep_retrain
from tools.audit_v9_1_cert19 import run_audit_v91_cert19
from tools.audit_v9_1_dev64_diag import run_audit_v91_dev64_diag
from tools.audit_v9_1_dev64_indep_retrain import run_audit_v91_dev64_indep_retrain
from tools.audit_v9_1_dev64_rl_attrib import run_audit_v91_dev64_rl_attrib
from tools.audit_v9_1_ext_lyap_cppo import run_audit_v91_ext_lyap_cppo
from tools.audit_v9_1_rep20 import run_audit_v91_rep20

V91_CERT19_SUMMARY = (
    ROOT / "r20_6g_tsn" / "artifacts" / "v9_1_predvq_cert19_final_20261208" / "summary_v9_1_cert19.json"
)
V91_CERT19_FULL = (
    ROOT / "r20_6g_tsn" / "artifacts" / "v9_1_predvq_cert19_final_20261208" / "v9_1_cert19_full_details.json"
)
V91_REP20_SUMMARY = (
    ROOT / "r20_6g_tsn" / "artifacts" / "v9_1_rep20_replication_20261208" / "summary_v9_1_rep20.json"
)
V91_REP20_LOCK = (
    ROOT / "r20_6g_tsn" / "artifacts" / "v9_1_rep20_replication_20261208" / "V9_1_REP20_SHA256_LOCK.json"
)
V91_DEV64_LAT_SUMMARY = (
    ROOT / "r20_6g_tsn" / "artifacts" / "v9_1_predvq_dev104_20261208" / "v9_1_dev64_gate_and_latency_summary.json"
)
V91_STAGE2_WEIGHTS = (
    ROOT / "r20_6g_tsn" / "artifacts" / "v9_1_predvq_dev104_20261208" / "v9_1_stage2_10seeds.json"
)
V91_FORT_DIR = ROOT / "r20_6g_tsn" / "artifacts" / "v9_1_redteam_fortification_20261208"
V91_FORT_SUMMARY = V91_FORT_DIR / "summary_v9_1_fortification_dev64.json"
V91_FORT_LOCK = V91_FORT_DIR / "V9_1_FORTIFICATION_SHA256_LOCK.json"
V91_EXT_LYAP_DIR = ROOT / "r20_6g_tsn" / "artifacts" / "v9_1_ext_lyap_cppo_20261209"
V91_EXT_LYAP_BLIND_SUMMARY = V91_EXT_LYAP_DIR / "summary_v9_1_ext_lyap_cppo_blind.json"
V91_EXT_LYAP_DEV_SUMMARY = V91_EXT_LYAP_DIR / "summary_v9_1_ext_lyap_cppo_dev64.json"
V91_EXT_LYAP_LOCK = V91_EXT_LYAP_DIR / "V9_1_EXT_LYAP_CPPO_SHA256_LOCK.json"
V91_DEV64_DIAG_DIR = ROOT / "r20_6g_tsn" / "artifacts" / "v9_1_dev64_oat_cpp_diag_20261209"
V91_DEV64_DIAG_SUMMARY = V91_DEV64_DIAG_DIR / "summary_v9_1_dev64_oat_cpp_diag.json"
V91_DEV64_DIAG_LOCK = V91_DEV64_DIAG_DIR / "V9_1_DEV64_DIAG_SHA256_LOCK.json"
V91_DEV64_ATTRIB_DIR = ROOT / "r20_6g_tsn" / "artifacts" / "v9_1_dev64_rl_attrib_joint_sens_20261209"
V91_DEV64_ATTRIB_SUMMARY = V91_DEV64_ATTRIB_DIR / "summary_v9_1_dev64_rl_attrib_joint_sens.json"
V91_DEV64_ATTRIB_LOCK = V91_DEV64_ATTRIB_DIR / "V9_1_DEV64_RL_ATTRIB_SHA256_LOCK.json"
V91_DEV64_INDEP_DIR = ROOT / "r20_6g_tsn" / "artifacts" / "v9_1_dev64_indep_retrain_joint64_20261209"
V91_DEV64_INDEP_SUMMARY = V91_DEV64_INDEP_DIR / "summary_v9_1_dev64_indep_retrain_joint64.json"
V91_DEV64_INDEP_LOCK = V91_DEV64_INDEP_DIR / "V9_1_DEV64_INDEP_RETRAIN_SHA256_LOCK.json"
V91_BLIND_INDEP_DIR = ROOT / "r20_6g_tsn" / "artifacts" / "v9_1_blind_indep_retrain_20261210"
V91_BLIND_INDEP_SUMMARY = V91_BLIND_INDEP_DIR / "summary_v9_1_blind_indep_retrain.json"
V91_BLIND_INDEP_LOCK = V91_BLIND_INDEP_DIR / "V9_1_BLIND_INDEP_RETRAIN_SHA256_LOCK.json"
V8_CERT18_SUMMARY = (
    ROOT / "r20_6g_tsn" / "artifacts" / "v8_predvq_cert18_final_20261206" / "summary_v8_cert18.json"
)

TEX_PATH = ROOT / "paper" / "icc_globecom_maintrack" / "main.tex"
BIB_PATH = ROOT / "paper" / "icc_globecom_maintrack" / "references.bib"
PDF_PATH = ROOT / "paper" / "icc_globecom_maintrack" / "main.pdf"

FORBIDDEN_TOKENS = (
    "CERT16",
    "CERT17",
    "CERT18",
    "CERT19",
    "REP20",
    "CONF_CLEAN64",
    "DEV_HELD64",
    "HELD_CONF64",
    "DEV64",
    "DEV104",
    "OARC",
    "v7.",
    "v7_",
    "v8.",
    "v8_",
    "v9.",
    "v9_",
    "SHA-256",
    "boot deg.",
    "0 slips",
    "assert_zero_fallback",
    "assert\\_zero\\_fallback",
    "Bkstp",
    "fb=0",
    "cpp_16ue_",
    "cpp\\_16ue\\_",
    "eesm_nom",
    "eesm\\_nom",
    "mix_plc_heavy",
    "mix\\_plc\\_heavy",
    "scale_24ue",
    "scale\\_24ue",
    "{16,20,24,32}",
    "100\\% class-name-free",
    "peer-reviewed centralized",
    "published fixed-TAS",
    "sole $0\\%$-ovr",
    "strictly dominates on all four",
    "20\\% miss buffer",
    "tighter \\texttt{NR\\_MCS\\_TAB1}",
    "$s_{\\mathrm{la}}$ cuts the backoff penalty by $+9.85$",
    "Static RAM",
    "static RAM",
    "-t_{\\mathrm{cut}})",
    "- t_{\\mathrm{cut}} ",
    "t_{\\mathrm{cut}}(b)=0.50",
    "\\end{flushleft}\n\\vspace{-7pt}\n\\end{table*}",
    "faster deadband-free VQ-LA EWMA and post-ACK 8-HARQ debt retirement inflate PVI PRBs",
    "\\textbf{0 exc.}",
    "Author-built sims",
    "($0\\%$ ovr.)",
    "strict Pareto",
    "strictly Pareto",
)

BARE_BASE14_FONTS = frozenset(
    {
        "Times-Roman",
        "Times-Bold",
        "Times-Italic",
        "Times-BoldItalic",
        "Helvetica",
        "Helvetica-Bold",
        "Helvetica-Oblique",
        "Helvetica-BoldOblique",
        "Courier",
        "Courier-Bold",
        "Courier-Oblique",
        "Courier-BoldOblique",
        "Symbol",
        "ZapfDingbats",
    }
)


def _count_pdf_pages(pdf_path: Path) -> int:
    data = pdf_path.read_bytes()
    if not data.startswith(b"%PDF-"):
        raise AssertionError(f"Invalid PDF header in {pdf_path}")
    blobs = [data]
    for m in re.finditer(rb"/Length\s+(\d+)[^>]*?>>\s*stream(?:\r\n|\n)", data):
        slen = int(m.group(1))
        start = m.end()
        try:
            blobs.append(zlib.decompress(data[start : start + slen]))
        except zlib.error:
            pass
    merged = b"\n".join(blobs)
    return len(re.findall(rb"/Type\s*/Page(?![a-zA-Z])", merged))


def _verify_pdf_times_font_embedding(
    pdf_path: Path,
    require_tex_times: bool = True,
    check_letter_mediabox: bool = True,
) -> None:
    data = pdf_path.read_bytes()
    if not data.startswith(b"%PDF-1.4"):
        raise AssertionError(
            f"{pdf_path} is not PDF 1.4 (header={data[:8]!r}; run Ghostscript with -dCompatibilityLevel=1.4)!"
        )
    blobs = [data]
    for m in re.finditer(rb"stream(?:\r\n|\n)(.*?)endstream", data, flags=re.DOTALL):
        try:
            blobs.append(zlib.decompress(m.group(1)))
        except zlib.error:
            pass
    merged = b"\n".join(blobs)
    if require_tex_times:
        has_termes = all(
            tok in merged
            for tok in (b"TeXGyreTermes", b"Bold", b"Italic")
        )
        has_nimbus = all(
            tok in merged
            for tok in (b"NimbusRomNo9L-Regu", b"NimbusRomNo9L-Medi", b"NimbusRomNo9L-ReguItal")
        )
        if not (has_termes or has_nimbus):
            raise AssertionError(
                f"{pdf_path} is missing embedded IEEE Times Regular/Bold/Italic fonts (found fallback font substitution)!"
            )
    if b"LMRoman10-Regular" in merged:
        raise AssertionError(f"{pdf_path} still contains Latin Modern body text fallback (LMRoman10-Regular)!")
    if re.search(rb"/Subtype\s*/Type3\b", merged):
        raise AssertionError(f"{pdf_path} contains prohibited Type 3 bitmap font(s) (/Subtype /Type3)!")

    if check_letter_mediabox:
        mboxes = re.findall(
            rb"/MediaBox\s*\[\s*([-0-9.]+)\s+([-0-9.]+)\s+([-0-9.]+)\s+([-0-9.]+)\s*\]",
            merged,
        )
        if not mboxes:
            raise AssertionError(f"Could not locate any /MediaBox in {pdf_path}!")
        for x0_b, y0_b, x1_b, y1_b in mboxes:
            w_pt = float(x1_b) - float(x0_b)
            h_pt = float(y1_b) - float(y0_b)
            if abs(w_pt - 612.0) > 0.5 or abs(h_pt - 792.0) > 0.5:
                raise AssertionError(
                    f"Non-US-Letter /MediaBox detected in {pdf_path}: width={w_pt:.2f} pt, height={h_pt:.2f} pt (expected 612 x 792 pt)!"
                )

    # Zero-tolerance bare Base-14 & unembedded/unsubsetted font gate (pure-Python cross-platform)
    basefonts = sorted(
        set(x.decode("latin1", errors="ignore") for x in re.findall(rb"/BaseFont\s*/([^\s/<>\[\]()]+)", merged))
    )
    if not basefonts:
        raise AssertionError(f"Could not extract any /BaseFont entries from {pdf_path}!")
    bare_hits = [bf for bf in basefonts if bf in BARE_BASE14_FONTS or not re.match(r"^[A-Z]{6}\+.+$", bf)]
    if bare_hits:
        raise AssertionError(
            f"Unembedded or unsubsetted bare font(s) detected in {pdf_path}: {bare_hits} "
            "(run Ghostscript -dCompatibilityLevel=1.4 -dPDFSETTINGS=/prepress -dEmbedAllFonts=true -dSubsetFonts=true)!"
        )
    font_descs = re.findall(rb"<<[^>]*?/Type\s*/FontDescriptor[^>]*?>>", merged, flags=re.DOTALL)
    if not font_descs or any(b"/FontFile" not in fd for fd in font_descs):
        raise AssertionError(f"Missing embedded /FontFile* stream in /FontDescriptor inside {pdf_path}!")

    # Native `pdffonts` full-table check whenever `pdffonts` is available on PATH
    pdffonts_bin = shutil.which("pdffonts")
    if pdffonts_bin:
        pr = subprocess.run([pdffonts_bin, str(pdf_path)], capture_output=True, text=True, check=True)
        font_rows = []
        after_sep = False
        for raw_ln in pr.stdout.splitlines():
            ln = raw_ln.strip()
            if not ln:
                continue
            if ln.startswith("---"):
                after_sep = True
                continue
            if not after_sep:
                continue
            if "Type 3" in ln:
                raise AssertionError(f"pdffonts reports prohibited Type 3 font in {pdf_path}: {ln!r}")
            m_tail = re.search(r"\s+(yes|no)\s+(yes|no)\s+(yes|no)\s+(?:\d+\s+\d+|\[none\])\s*$", ln)
            if not m_tail:
                raise AssertionError(f"Could not parse pdffonts row for {pdf_path}: {ln!r}")
            emb_flag, sub_flag = m_tail.group(1), m_tail.group(2)
            font_rows.append((ln.split()[0], emb_flag, sub_flag))
            if emb_flag != "yes" or sub_flag != "yes":
                raise AssertionError(f"pdffonts reports unembedded/unsubsetted font in {pdf_path}: {ln!r}")
        if not font_rows:
            raise AssertionError(f"pdffonts returned zero font rows for {pdf_path}!")


def _verify_standalone_v91_locks() -> int:
    """Verify every packaged v9.1 SHA-256 lock when running inside the lightweight anonymous review archive."""
    omitted_large_details = {
        "r20_6g_tsn/artifacts/v9_1_predvq_cert19_final_20261208/v9_1_cert19_full_details.json",
        "r20_6g_tsn/artifacts/v9_1_rep20_replication_20261208/v9_1_rep20_full_details.json",
        "r20_6g_tsn/artifacts/v9_1_ext_lyap_cppo_20261209/v9_1_ext_lyap_cppo_blind_details.json",
        "r20_6g_tsn/artifacts/v9_1_predvq_dev104_20261208/v9_1_dev104_full_details.json",
        "r20_6g_tsn/artifacts/v9_1_predvq_dev104_20261208/PROTOCOL_V9_1_DEV104_LOCKED.md",
        "r20_6g_tsn/artifacts/v9_1_predvq_dev104_20261208/EXECUTION_RECEIPT_V9_1_DEV104.json",
        "r20_6g_tsn/artifacts/v9_1_dev64_rl_attrib_joint_sens_20261209/v9_1_dev64_rl_attrib_10seeds.json",
        "r20_6g_tsn/artifacts/v9_1_dev64_indep_retrain_joint64_20261209/v9_1_dev64_indep_retrain_10seeds.json",
        "r20_6g_tsn/artifacts/v9_1_blind_indep_retrain_20261210/v9_1_blind_indep_retrain_details.json",
    }
    lock_manifests = (
        ROOT / "r20_6g_tsn" / "artifacts" / "v9_1_predvq_dev104_20261208" / "V9_1_DEV104_SHA256_LOCK.json",
        ROOT / "r20_6g_tsn" / "artifacts" / "v9_1_predvq_cert19_final_20261208" / "V9_1_CERT19_SHA256_LOCK.json",
        V91_FORT_LOCK,
        V91_REP20_LOCK,
        V91_EXT_LYAP_LOCK,
        V91_DEV64_DIAG_LOCK,
        V91_DEV64_ATTRIB_LOCK,
        V91_DEV64_INDEP_LOCK,
        V91_BLIND_INDEP_LOCK,
    )
    checked = set()
    for mf in lock_manifests:
        if not mf.exists():
            raise FileNotFoundError(f"Missing v9.1 lock manifest in standalone archive: {mf}")
        doc = json.loads(mf.read_text(encoding="utf-8"))
        for raw_k, exp_h in doc["files"].items():
            rel_p = raw_k.split("Uplink_5G_TSN/")[-1] if "Uplink_5G_TSN/" in raw_k else raw_k
            if rel_p in omitted_large_details and not (ROOT / rel_p).exists():
                continue
            cur_h = sha256_file(ROOT / rel_p)
            if cur_h != exp_h:
                raise AssertionError(f"SHA-256 mismatch on standalone v9.1 locked file {rel_p}: expected {exp_h}, got {cur_h}")
            checked.add(rel_p)
    if len(checked) < 35:
        raise AssertionError(f"Expected >=35 verified v9.1 locked files in standalone mode, got {len(checked)}!")
    return len(checked)


def _verify_fortification_locks() -> int:
    if not V91_FORT_LOCK.exists() or not V91_FORT_SUMMARY.exists():
        raise FileNotFoundError(f"Missing DEV64 fortification lock/summary under {V91_FORT_DIR}")
    doc = json.loads(V91_FORT_LOCK.read_text(encoding="utf-8"))
    files = doc["files"]
    for rel_p, exp_h in files.items():
        cur_h = sha256_file(ROOT / rel_p)
        if cur_h != exp_h:
            raise AssertionError(f"SHA-256 mismatch on fortification file {rel_p}: expected {exp_h}, got {cur_h}")
    return len(files)


def _verify_table_bolding_integrity(tex_nc: str) -> None:
    # 1) Table I (`\label{tab:main_blind}`): columns 2..6 are SLA, Async, W-UE, 3-Stress, Tight
    m1 = re.search(r"\\label\{tab:main_blind\}.*?\\begin\{tabular\}\{[^}]+\}(.*?)\\end\{tabular\}", tex_nc, flags=re.DOTALL)
    if not m1:
        raise AssertionError("Could not locate Table I tabular block")
    t1_rows: List[List[Tuple[float, bool, bool, bool]]] = []
    in_ablation_block = False
    for raw_ln in m1.group(1).splitlines():
        ln = raw_ln.strip()
        if "Controlled Self-Ablations" in ln:
            in_ablation_block = True
            continue
        if "&" not in ln or ln.startswith("\\textbf{Type}"):
            continue
        cells = [c.strip() for c in re.split(r"(?<!\\)&", ln.split("\\\\")[0])]
        if len(cells) < 8:
            continue
        parsed_row: List[Tuple[float, bool, bool, bool]] = []
        for c in cells[2:7]:
            is_b = "\\mathbf{" in c
            is_u = "\\underline{" in c
            m_num = re.search(r"(\d+\.\d+)", c)
            assert m_num is not None, f"Could not parse float from Table I cell {c!r}"
            parsed_row.append((float(m_num.group(1)), is_b, is_u, not in_ablation_block))
        t1_rows.append(parsed_row)
    assert len(t1_rows) >= 12
    for col_idx in range(5):
        col_max = max(r[col_idx][0] for r in t1_rows)
        top_max = max(r[col_idx][0] for r in t1_rows if r[col_idx][3])
        for r_idx, r in enumerate(t1_rows):
            val, is_b, is_u, is_top = r[col_idx]
            if is_b and val < col_max - 1e-9:
                raise AssertionError(f"False bolding in Table I row {r_idx} col {col_idx}: {val} < column max {col_max}!")
            if is_u and (not is_top or val < top_max - 1e-9):
                raise AssertionError(f"False top-block underline in Table I row {r_idx} col {col_idx}: {val} < top max {top_max}!")

    # 2) Table II (`\label{tab:gen_cpp}`): columns 2..6 have `SLA / Async`
    m2 = re.search(r"\\label\{tab:gen_cpp\}.*?\\begin\{tabular\}\{[^}]+\}(.*?)\\end\{tabular\}", tex_nc, flags=re.DOTALL)
    if not m2:
        raise AssertionError("Could not locate Table II tabular block")
    for raw_ln in m2.group(1).splitlines():
        ln = raw_ln.strip()
        if "&" not in ln or ln.startswith("\\textbf{Stack}"):
            continue
        cells = [c.strip() for c in re.split(r"(?<!\\)&", ln.split("\\\\")[0])]
        if len(cells) < 7:
            continue
        slas: List[Tuple[float, bool]] = []
        asys: List[Tuple[float, bool]] = []
        for c in cells[2:7]:
            parts = c.split("/")
            assert len(parts) == 2, f"Expected SLA / Async cell in Table II, got {c!r}"
            ms = re.search(r"(\d+\.\d+)", parts[0])
            ma = re.search(r"(\d+\.\d+)", parts[1])
            assert ms and ma
            slas.append((float(ms.group(1)), "\\mathbf{" in parts[0]))
            asys.append((float(ma.group(1)), "\\mathbf{" in parts[1]))
        max_s = max(v for v, _ in slas)
        max_a = max(v for v, _ in asys)
        for v, is_b in slas:
            if is_b and v < max_s - 1e-9:
                raise AssertionError(f"False SLA bolding in Table II line {ln!r}: {v} < row max {max_s}!")
        for v, is_b in asys:
            if is_b and v < max_a - 1e-9:
                raise AssertionError(f"False Async bolding in Table II line {ln!r}: {v} < row max {max_a}!")


def _clopper_pearson_lower_pct(k_success: int, n_trials: int, alpha_tail: float) -> float:
    """Exact binomial Clopper-Pearson lower bound in percent (pure stdlib bisection)."""
    if k_success <= 0:
        return 0.0
    lo, hi = 0.0, 1.0
    for _ in range(120):
        mid = 0.5 * (lo + hi)
        tail = sum(math.comb(n_trials, i) * (mid ** i) * ((1.0 - mid) ** (n_trials - i)) for i in range(k_success, n_trials + 1))
        if tail < alpha_tail:
            lo = mid
        else:
            hi = mid
    return 50.0 * (lo + hi)


def _collect_allowed_pct_and_pp_strings(
    s19: dict, dev19: dict, fort64: dict, s8: dict, r20: dict, ext_lyap: dict, ext_dev: dict, diag64: dict, attrib64: dict, indep64: dict, blind_indep: dict
) -> Set[str]:
    allowed: Set[str] = {"0.00", "0.10", "0.25", "100.0", "100.00"}

    def _walk(obj: object) -> None:
        if isinstance(obj, dict):
            for v in obj.values():
                _walk(v)
        elif isinstance(obj, list):
            for v in obj:
                _walk(v)
        elif isinstance(obj, float) and not isinstance(obj, bool):
            for scale in (1.0, 100.0):
                val = obj * scale
                if -200.0 <= val <= 200.0:
                    allowed.add(f"{abs(val):.1f}")
                    allowed.add(f"{abs(val):.2f}")

    _walk(s19)
    _walk(dev19)
    _walk(fort64)
    _walk(s8)
    _walk(r20)
    _walk(ext_lyap)
    _walk(ext_dev)
    _walk(diag64)
    _walk(attrib64)
    _walk(indep64)
    _walk(blind_indep)
    comb_sla = (
        float(s19["panel_a_cert19_16ue"]["PredVQ_v9_1_Adapt"]["nom_total_rollouts"] - s19["panel_a_cert19_16ue"]["PredVQ_v9_1_Adapt"]["nom_violations"])
        + float(r20["panel_a_rep20_16ue"]["PredVQ_v9_1_Adapt"]["nom_total_rollouts"] - r20["panel_a_rep20_16ue"]["PredVQ_v9_1_Adapt"]["nom_violations"])
    ) / float(
        s19["panel_a_cert19_16ue"]["PredVQ_v9_1_Adapt"]["nom_total_rollouts"]
        + r20["panel_a_rep20_16ue"]["PredVQ_v9_1_Adapt"]["nom_total_rollouts"]
    ) * 100.0
    allowed.update({f"{comb_sla:.1f}", f"{comb_sla:.2f}"})
    n_ep_comb = int(s19["n_episodes"]) + int(r20["n_episodes"])
    k_viol_comb = int(s19["panel_a_cert19_16ue"]["PredVQ_v9_1_Adapt"]["nom_violations"]) + int(
        r20["panel_a_rep20_16ue"]["PredVQ_v9_1_Adapt"]["nom_violations"]
    )
    for alpha_tail in (0.025, 0.05):
        cp_lb = _clopper_pearson_lower_pct(n_ep_comb - k_viol_comb, n_ep_comb, alpha_tail)
        allowed.update({f"{cp_lb:.1f}", f"{cp_lb:.2f}"})
    for rmap in r20.get("panel_d_rep20_cpp17_7regimes", {}).values():
        if isinstance(rmap, dict):
            for mk in ("met", "async_timely"):
                vals = [float(m[mk]) * 100.0 for m in rmap.values() if isinstance(m, dict) and mk in m]
                for x in vals:
                    for y in vals:
                        allowed.update({f"{abs(x - y):.1f}", f"{abs(x - y):.2f}"})

    pa = dict(s19["panel_a_cert19_16ue"])
    pa.update(ext_lyap["cert19"]["panel_a_16ue"])
    pa20 = dict(r20["panel_a_rep20_16ue"])
    pa20.update(ext_lyap["rep20"]["panel_a_16ue"])
    for panel_map in (pa, pa20):
        for a1 in panel_map.values():
            for a2 in panel_map.values():
                if isinstance(a1, dict) and isinstance(a2, dict):
                    for mk in ("nom_sla", "nom_async", "nom_wue", "bler20_sla", "olla_sla", "recov10s_sla", "stress3_sla", "tighten_sla", "tighten_async"):
                        if mk in a1 and mk in a2 and isinstance(a1[mk], dict) and isinstance(a2[mk], dict):
                            diff = abs(float(a1[mk]["mean"]) - float(a2[mk]["mean"])) * 100.0
                            allowed.update({f"{diff:.1f}", f"{diff:.2f}"})

    # Programmatic cross-slice H1 decomposition (`CERT19` vs `CERT18`)
    h1_c19 = float(s19["primary_confirmatory_family_holm_m6"]["hypotheses"]["H1_VQ_Stress_Gain_vs_NoVQ6"]["mean_diff"]) * 100.0
    h1_c18 = float(s8["primary_confirmatory_family_holm_m6"]["hypotheses"]["H1_VQ_Stress_Gain_vs_NoVQ6"]["mean_diff"]) * 100.0
    v8_c19 = float(pa["PredVQ_v8_Adapt"]["stress3_sla"]["mean"]) * 100.0
    v8_c18 = float(s8["panel_a_cert18_16ue"]["PredVQ_RL_Adapt"]["stress3_met"]["mean"]) * 100.0
    nv_c19 = float(pa["NoVQ_v9_1_lam6.0"]["stress3_sla"]["mean"]) * 100.0
    nv_c18 = float(s8["panel_a_cert18_16ue"]["NoVQ_v8_lam6.0"]["stress3_met"]["mean"]) * 100.0
    for dv in (abs(h1_c19 - h1_c18), abs(v8_c19 - v8_c18), abs(nv_c19 - nv_c18)):
        allowed.update({f"{dv:.1f}", f"{dv:.2f}"})

    # DEV64 fortification pairwise differences (including EESM-BLER20 2x2)
    f_arms = fort64["arms"]
    for a1 in f_arms.values():
        for a2 in f_arms.values():
            for mk in ("nom_sla", "nom_async", "stress3_sla", "tighten_sla", "eesm_nom_async", "eesm_bler20_sla"):
                diff = abs(float(a1[mk]["mean"]) - float(a2[mk]["mean"])) * 100.0
                allowed.update({f"{diff:.1f}", f"{diff:.2f}"})

    pb = s19["panel_b_cert19_multi_timing"]
    for cfg_d in pb.values():
        if isinstance(cfg_d, dict):
            for mk in ("nom_sla", "nom_async", "nom_wue", "bler20_sla", "bler20_async"):
                vals = [float(ad[mk]["mean"]) * 100.0 for ad in cfg_d.values() if isinstance(ad, dict) and mk in ad and isinstance(ad[mk], dict) and "mean" in ad[mk]]
                for x in vals:
                    for y in vals:
                        allowed.update({f"{abs(x - y):.1f}", f"{abs(x - y):.2f}"})

    pc = s19["panel_c_cert19_generalization_11regimes"]
    for reg_arms in pc.values():
        if isinstance(reg_arms, dict):
            for mk in ("sla", "async_timely"):
                vals = [float(ad[mk]["mean"]) * 100.0 for ad in reg_arms.values() if isinstance(ad, dict) and mk in ad and isinstance(ad[mk], dict) and "mean" in ad[mk]]
                for x in vals:
                    for y in vals:
                        allowed.update({f"{abs(x - y):.1f}", f"{abs(x - y):.2f}"})

    pd = s19["panel_d_cpp17_7regimes"]
    for rmap in pd.values():
        if isinstance(rmap, dict):
            for mk in ("met", "async_timely", "pre_la_init_bler", "emp_init_bler"):
                vals = [float(m[mk]) * 100.0 for m in rmap.values() if isinstance(m, dict) and mk in m]
                for x in vals:
                    allowed.update({f"{abs(x):.1f}", f"{abs(x):.2f}"})
                    for y in vals:
                        allowed.update({f"{abs(x - y):.1f}", f"{abs(x - y):.2f}"})

    lat = dev19["c99_kernel_latency_v9_1"]
    for sk in ("16ue_nominal", "32ue_congested"):
        pct_exc = 100.0 * float(lat[sk]["python_exceed_500us_count"]) / float(lat[sk]["n_batches"])
        pct_bud = 100.0 * float(lat[sk]["p99_us"]) / 500.0
        allowed.update({f"{pct_exc:.1f}", f"{pct_exc:.2f}", f"{pct_bud:.1f}", f"{pct_bud:.2f}"})

    if V91_CERT19_FULL.exists():
        fd = json.loads(V91_CERT19_FULL.read_text(encoding="utf-8"))
        b20_rows = [ep for sd in fd["sh_r_by"]["PredVQ_v9_1_Adapt"].values() for ep in sd["imp_high_bler_20pct"]]
        cpt_pkt = sum(float(r["plc"]) for r in b20_rows) / float(len(b20_rows)) * 100.0
        pvi_pkt = sum(float(r["vis"]) for r in b20_rows) / float(len(b20_rows)) * 100.0
        allowed.update({f"{cpt_pkt:.2f}", f"{pvi_pkt:.2f}", f"{cpt_pkt:.1f}", f"{pvi_pkt:.1f}"})
        s_st3 = [
            sum(sum(r["met"] for r in fd["sh_r_by"]["PredVQ_v9_1_Adapt"][sd][k]) / len(fd["sh_r_by"]["PredVQ_v9_1_Adapt"][sd][k]) for k in ("imp_high_bler_20pct", "phy_olla_inspired_shock", "ns_bler_recover_28pct_10s")) / 3.0 * 100.0
            for sd in fd["sh_r_by"]["PredVQ_v9_1_Adapt"]
        ]
        s_ti = [
            sum(r["met"] for r in fd["sh_r_by"]["PredVQ_v9_1_Adapt"][sd]["ood_sla_tighten_pure"]) / len(fd["sh_r_by"]["PredVQ_v9_1_Adapt"][sd]["ood_sla_tighten_pure"]) * 100.0
            for sd in fd["sh_r_by"]["PredVQ_v9_1_Adapt"]
        ]
        allowed.update({f"{min(s_st3):.2f}", f"{min(s_ti):.2f}"})
    ref16_p = V91_CERT19_SUMMARY.parent / "v9_1_cert19_cleanroom_16ep_ref.json"
    if ref16_p.exists():
        _walk(json.loads(ref16_p.read_text(encoding="utf-8")))

    e_star_pct = 100.0 * math.log(90.0 / 84.0) / (math.log(0.16 / 0.10) + math.log(90.0 / 84.0))
    allowed.add(f"{e_star_pct:.2f}")

    for hist_p in (
        ROOT / "r20_6g_tsn" / "artifacts" / "v7_cert16_final_20261203" / "summary_v7_cert.json",
        ROOT / "r20_6g_tsn" / "artifacts" / "v7_5_cert17_final_20261205" / "summary_v7_5_cert17.json",
    ):
        if hist_p.exists():
            _walk(json.loads(hist_p.read_text(encoding="utf-8")))

    return allowed


def verify_paper_package_v9_1() -> dict:
    full_repo = (ROOT / "r20_6g_tsn" / "artifacts" / "hetero_vq_v4_stage_e3_3_20261125").exists()
    if full_repo:
        audit_res = run_audit_v91_cert19()
        fort_locks = _verify_fortification_locks()
        rep20_res = run_audit_v91_rep20()
        ext_res = run_audit_v91_ext_lyap_cppo()
        diag_res = run_audit_v91_dev64_diag()
        attrib_res = run_audit_v91_dev64_rl_attrib()
        indep_res = run_audit_v91_dev64_indep_retrain()
        blind_indep_res = run_audit_v91_blind_indep_retrain()
        tot_locks = (
            int(audit_res["total_locks"])
            + fort_locks
            + int(rep20_res["rep20_locks"])
            + int(ext_res["ext_locks"])
            + int(diag_res["diag_locks"])
            + int(attrib_res["attrib_locks"])
            + int(indep_res["indep_locks"])
            + int(blind_indep_res["blind_indep_locks"])
        )
        if tot_locks != 392:
            raise AssertionError(
                f"Expected 392 total SHA-256 locks (387 prior + 5 blind_indep_retrain), got {tot_locks}!"
            )
        lock_tag = f"{tot_locks}/392"
    else:
        tot_locks = _verify_standalone_v91_locks()
        lock_tag = f"{tot_locks} (standalone-v9.1)"
    if not TEX_PATH.exists() or not BIB_PATH.exists():
        raise FileNotFoundError("Missing main.tex or references.bib")

    tex = TEX_PATH.read_text(encoding="utf-8")
    bib = BIB_PATH.read_text(encoding="utf-8")
    tex_nc = "\n".join(re.sub(r"(?<!\\)%.*$", "", ln) for ln in tex.splitlines())

    for bad in FORBIDDEN_TOKENS:
        if bad in tex_nc:
            raise AssertionError(f"Forbidden token or overclaim {bad!r} found in {TEX_PATH}!")
    md_audit_paths = [TEX_PATH.parent / "README.md"]
    if full_repo:
        for nm in ("README.md", "ACTIVE_RESEARCH_STATE.md", "REVIEWER_GUIDE.md", "PAPER_STATUS.md", "CURRENT_DELIVERY.md"):
            req_md_p = ROOT / nm
            if not req_md_p.exists():
                raise FileNotFoundError(f"Missing required root Markdown ledger file in full_repo: {req_md_p}")
            md_audit_paths.append(req_md_p)
    for md_p in md_audit_paths:
        if not md_p.exists():
            continue
        md_txt = md_p.read_text(encoding="utf-8")
        for bad_md in ("严格帕累托", "严格非退化 SLA 帕累托", "严格 `(SLA, Async)` 帕累托", "strict Pareto", "strictly Pareto"):
            if bad_md in md_txt:
                raise AssertionError(f"Forbidden Pareto overclaim {bad_md!r} found in {md_p}!")
        if re.search(
            r"0\s*/\s*(?:55|66)(?:[`*\]］)）]|（[^）]{0,16}）|［[^］]{0,16}］|\[[^\]]{0,16}\]|\([^)]{0,16}\)|\s){0,6}未输",
            md_txt,
        ) or re.search(r"0\s*/\s*(?:55|66)\b[^.\n]{0,25}\bnon-losses\b", md_txt, flags=re.IGNORECASE):
            raise AssertionError(
                f"Inverted ledger polarity ('0/55 未输', '0/66 未输', or '0/55|0/66 non-losses') found in {md_p}!"
            )
        if full_repo and md_p == ROOT / "README.md":
            for stale_tok in ("384/384", "387/387", "13 命令", "15 命令"):
                if stale_tok in md_txt:
                    raise AssertionError(f"Stale token {stale_tok!r} found in root {md_p}!")
            for req_readme_tok in (
                "392/392",
                "17 命令",
                "+1 pp",
                "+0.25 pp",
                "64/66",
                "54/55",
                "开发后诊断台账",
                "0/66",
                "0/55",
                "诊断性失利",
            ):
                if req_readme_tok not in md_txt:
                    raise AssertionError(f"Missing required synchronized summary token {req_readme_tok!r} in root {md_p}!")
    if re.search(r"Clopper-Pearson[^.\n]*99\.81\\%|lower bound[^.\n]*99\.81\\%", tex_nc, flags=re.IGNORECASE):
        raise AssertionError(f"Forbidden naive unclustered 99.81% Clopper-Pearson bound found in {TEX_PATH}!")
    if re.search(r"t_\{\\mathrm\{cut\}\}(?!\s*\()", tex_nc):
        raise AssertionError(
            f"Overloaded bare scalar t_{{\\mathrm{{cut}}}} (without batch argument '(...)') found in {TEX_PATH}; use t_{{\\mathrm{{cut}},0}}!"
        )
    if re.search(r"\\vspace\{\s*-(?:[4-9]|\d{2,})(?:\.\d+)?\s*pt\s*\}\s*\\end\{table\*?\}", tex_nc):
        raise AssertionError(
            f"Overly tight table-bottom negative spacing (< -3pt) found in {TEX_PATH}; use \\vspace{{-3pt}}!"
        )

    _verify_table_bolding_integrity(tex_nc)

    req_cites = (
        "schulman2017ppo",
        "schulman2016gae",
        "achiam2017cpo",
        "bi2020lydroo",
        "stooke2020pid",
        "huang2011delay",
        "page1954cusum",
        "3gpp_ts23501",
        "becker2026noms",
        "rashid2018qmix",
    )
    for req_cite in req_cites:
        if req_cite not in bib or req_cite not in tex_nc:
            raise AssertionError(f"Missing required foundational citation {req_cite!r} in {TEX_PATH} / {BIB_PATH}!")

    req_2026_ids = (
        "arXiv:2511.23373",
        "10.1109/TCCN.2025.3583193",
        "10.1109/JIOT.2026.3673410",
        "10.1109/TWC.2026.3681400",
        "10.1109/JIOT.2026.3696316",
        "10.1109/COMST.2024.3422613",
        "10.1016/j.comcom.2024.107930",
        "10.1109/TNSE.2023.3301879",
        "10.1109/TWC.2021.3085319",
        "10.1109/TAC.2010.2067371",
    )
    for doi_s in req_2026_ids:
        if doi_s not in bib:
            raise AssertionError(f"Missing verified DOI/arXiv identifier {doi_s!r} in {BIB_PATH}!")
    if "Zhang, C." not in bib or "Zhang, Y. and others" in bib:
        raise AssertionError(f"Incorrect first-author initial for zhang2024lyapmarl (arXiv:2411.01766) in {BIB_PATH}!")
    if not re.search(r'CTLdash_repeated_names\s*=\s*"no"', bib):
        raise AssertionError(f"Missing CTLdash_repeated_names = \"no\" in {BIB_PATH}!")
    if "IEEE Std 802.1Qbv-2015" in bib or not re.search(r"number\s*=\s*\{802\.1Qbv-2015\}", bib):
        raise AssertionError(f"Duplicate 'IEEE Std' prefix or malformed ieee8021qbv number in {BIB_PATH}!")
    if re.search(r"\band\s+others\b", bib, flags=re.IGNORECASE):
        raise AssertionError(f"Incomplete 'and others' author list forbidden in {BIB_PATH}; use full verified author metadata!")
    if "incorporated into IEEE Std 802.1Q-2022" not in bib or "(in 802.1Q-2022)" in bib:
        raise AssertionError(
            f"Missing clean 'incorporated into IEEE Std 802.1Q-2022' consolidation note (or stale '(in 802.1Q-2022)') in {BIB_PATH}!"
        )
    if re.search(r"\$[^$]*\\ge[^$]*\\le[^$]*\$", tex_nc, flags=re.DOTALL):
        raise AssertionError("Non-standard chained inequality '$... \\ge ... \\le ...$' forbidden in math mode!")
    if re.search(r"\b(?:or|and)\s+\$\s*(?:\\ge|\\le|\\geq|\\leq)\b", tex_nc, flags=re.IGNORECASE):
        raise AssertionError("Dangling conjunction binary inequality 'or/and $\\ge ...$' without LHS forbidden in math mode!")
    if re.search(r"0/288\s+C\+\+17(?!\s+mismatches)", tex_nc):
        raise AssertionError("Ambiguous bare '0/288 C++17' without 'mismatches' forbidden!")
    m_abs = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", tex_nc, flags=re.DOTALL)
    if not m_abs:
        raise AssertionError(f"Missing abstract environment in {TEX_PATH}!")
    if re.search(r"\b104-ep\b|\[5\s+Py\b", m_abs.group(1)):
        raise AssertionError("Telegraphic shorthand ('104-ep', '[5 Py') forbidden in Abstract!")
    if re.search(r"98\.24\\%", tex_nc):
        raise AssertionError("Stale zero-failure 0/208 Clopper-Pearson bound '98.24%' forbidden alongside 1/6,240 violations; use exact 207/208 bound 97.35%!")
    if re.search(r"\bfails\b", tex_nc):
        raise AssertionError("Informal noun 'fails' forbidden in manuscript prose; use formal 'failures'!")

    required_patterns = [
        (r"kernel-only", "Latency must be qualified as kernel-only"),
        (r"6/6.*8/8", "Both pre-registered 6/6 and post-hoc 8/8 Holm checks must be reported"),
        (r"9\.67.*10\^\{-23\}", "H1 exact binomial sign test p=9.67e-23 must be reported"),
        (r"0/3,?\{?,?\}?120", "Zero nominal violations 0/3,120 must be reported"),
        (r"96\.52\\%", "Cluster-valid N=104 Clopper-Pearson two-sided bound 96.52% required"),
        (r"98\.82\\%", "Cluster-valid N=312 episode-subregime Clopper-Pearson bound 98.82% required"),
        (r"99\.58\\%.*97\.11\\%", "Exact JSON-verified InF-BLER20 per-packet timely rates 99.58% CPT / 97.11% PVI required"),
        (r"10/12.*5/5.*5/6.*(?:0\.0602.*unrecovered|unrecovered.*0\.0602)", "Honest multi-slice provenance & unrecovered predecessor H1 disclosure required"),
        (r"within.*(?:slice|set)", "Explicit disclosure that Holm controls FWER within-set/slice rather than across iterations required"),
        (r"\+1\.79.*\+3\.40.*-3\.11", "Exact 3-part H1 cross-slice decomposition (+1.79 / +3.40 / -3.11 pp) required"),
        (r"mean nominal Async is indistinguishable.*39/0/65.*0\.0138", "Precise mean-indistinguishable vs per-episode 39/0/65 (sign p=0.0138) disclosure required"),
        (r"0\.0607.*0\.0041", "Uniform dual-p disclosure on NoLAObs ablation (p_boot=0.0607, sign p=0.0041) required"),
        (r"\+9\.17.*\+2\.76.*\+11\.93.*\+14\.22.*\+26\.88.*\+72\.03", "2x2 VQ-scoring vs VQ-LA attribution required"),
        (r"all 16 constants \[8 thresholds,\s*8 gains\].*0\.34.*2\.24.*3\.12.*0\.74.*1\.56", "Explicit 16-constant [8 thresholds, 8 gains] groupwise +-20% perturbation bounds required"),
        (r"54/55\$.*non-losses.*0/55.*losses", "Side-by-side 54/55 non-losses (>=95% SLA) and 0/55 losses (non-degraded SLA) boundary ledgers required"),
        (r"5 non-predecessor/non-B\\&B comparators.*0\.25.*0\.10", "Explicit 5-comparator scope and +1/+0.25/-0.10 pp tolerances for boundary ledgers required"),
        (r"74\.68\\%", "Explicit disclosure of 1-Batch B&B 100.0%/74.68% on Python PLC-Heavy required"),
        (r"-0\.77", "Explicit disclosure of -0.77 pp nominal SLA trade-off vs StaticContract on continuous TSCAI required"),
        (r"1\.54.*0\.3478", "Explicit disclosure of -1.54 pp Python EESM-BLER20 SLA vs Prior-Gen required"),
        (r"purely on the 16-UE", "Exact 16-UE training pool (zero 20/24/32-UE training episodes) must be stated"),
        (r"same 104 blind episodes", "Explicit note that 11 generalization regimes reuse the same 104 blind episodes required"),
        (r"NoUnmaskVt.*FixedVmax", "Pre-registered blind component ablations (NoUnmaskVt, FixedVmax) required"),
        (r"-7\.98.*5\.19", "Synchronized-realization C++17 variance decomposition (-7.98 pp / +5.19 pp) required"),
        (r"0/288.*QMIX\+Shell \(\$100\.0/65\.61\\%\$ Nom,\s*\$76\.1\\%\$ EESM20 SLA;\s*Unshielded Nom/EESM20 SLA:\s*\$81\.9\\%/0\.0\\%\$\),\s*1-Batch B\\&B \(\$100\.0/71\.94\\%\$ Nom,\s*\$96\.2/55\.10\\%\$ PLC-Heavy,\s*\$44\.2\\%\$ \\emph\{Exog\.\}\\\s*SLA,\s*\$74\.0\\%\$ EESM20 SLA\)", "Cross-language C++17 snapshot parity 0/288 mismatches (6 arms) and explicit SLA tags in Table II footnote required"),
        (r"Adapted Central\.\\\s*Lyap-CPPO-PID~\\cite\{bi2020lydroo,stooke2020pid\}\s*\(FinalIter.*69\.23.*88\.49.*87\.21.*Adapted Central\.\\\s*Lyap-CPPO-PID~\\cite\{bi2020lydroo,stooke2020pid\}\s*\(Val-Sel\..*99\.58.*72\.20.*81\.60.*78\.08", "Symmetric 2-checkpoint (FinalIter & Val-Sel.) adapted centralized Lyap-CPPO-PID rows in Table I required"),
        (r"47\\%--48\\%.*adapted centralized Lyapunov CPPO-PID.*67\\%--68\\%", "Balanced Abstract disclosure of 47%-48% vs FinalIter and 67%-68% vs matched validation over adapted Lyap-CPPO-PID required"),
        (r"replication (?:\\texttt\{FinalIter\}|FinalIter) reaches \$100\.00\\%\$ \(0\)/\$68\.84\\%\$/\$86\.15\\%\$.*\$89\.42\\%\$.*\(SLA/Async/Stress/Tight\);\s*5s-QMIX \(Unshielded,\s*\$0\\%\$ ovr\.,\s*SLA/Async/W-UE/Stress/Tight\):", "Replication Lyap-CPPO-PID FinalIter 4-tuple schema and 5s-QMIX Unshielded 5-tuple schema required in Table I footnote"),
        (r"read-only supplementary \[non-confirmatory\].*Lyap-CPPO-PID", "Explicit read-only supplementary [non-confirmatory] statistical status for Lyap-CPPO-PID required"),
        (r"ties \$?100\.00\\%\$? nominal SLA.*-0\.03\$?~pp nominal SLA.*1/3,?\{?,?\}?120\$? vs\.\\\s*\$?0/3,?\{?,?\}?120", "Transparent 4-metric Lyap FinalIter disclosure (primary 100.00% SLA tie and replication -0.03 pp [1/3,120 vs 0/3,120]) required"),
        (r"\(SLA/(?:\\allowbreak\s*)?Async/(?:\\allowbreak\s*)?3-Stress/(?:\\allowbreak\s*)?Tight/(?:\\allowbreak\s*)?EESM-Nom/(?:\\allowbreak\s*)?EESM-BLER20\),\s*32 individual one-at-a-time.*16 constants.*0\.00/(?:\\allowbreak\s*)?0\.15/(?:\\allowbreak\s*)?0\.47/(?:\\allowbreak\s*)?2\.97/(?:\\allowbreak\s*)?0\.28/(?:\\allowbreak\s*)?2\.50.*64 simultaneous 16-constant random.*96\.25\\%.*0\.00/(?:\\allowbreak\s*)?0\.17/(?:\\allowbreak\s*)?0\.57/(?:\\allowbreak\s*)?2\.34/(?:\\allowbreak\s*)?0\.38/(?:\\allowbreak\s*)?1\.56.*0\.00/(?:\\allowbreak\s*)?0\.21/(?:\\allowbreak\s*)?0\.68/(?:\\allowbreak\s*)?3\.12/(?:\\allowbreak\s*)?0\.49/(?:\\allowbreak\s*)?2\.50.*32/32.*64/64.*SLA/(?:\\allowbreak\s*)?3-Stress/(?:\\allowbreak\s*)?Tight/(?:\\allowbreak\s*)?EESM-Nom.*0/32.*0/64", "Explicit 6-metric schema up-front before OAT (32-arm) and Wilks-95% 64-draw simultaneous 16-constant random +-20% sensitivity with honest 32/32 & 64/64 vs 0/32 & 0/64 Predecessor breakdown required"),
        (r"-7\.81.*-13\.75.*-22\.50.*-32\.35.*\+14\.69.*\+18\.60.*\+9\.85", "Pinpointed 2-factor C++17 stack-mechanics decomposition (-22.50/+14.69=-7.81 vs -32.35/+18.60=-13.75, +9.85 pp differential) required"),
        (r"64/66.*0/66", "Extended 6-comparator 64/66 non-losses and 0/66 post-dev diagnostic losses disclosure required"),
        (r"2,160|2\{,\}160", "ISO C99 2,160-byte static-context budget required"),
        (r"2\.10.*3\.53", "Native C++17 1-Batch B&B P50 latency boundary (2.10--3.53 us) required"),
        (r"Availability|anonymized", "Code & artifact availability statement required"),
        (r"Core —.*Supporting —", "1-core + 1-supporting contribution structure required"),
        (r"255 active", "Exact 255 active learned weights in 256-float C99 vector disclosure required"),
        (r"post-hoc secondary.*non-confirmatory", "Explicit post-hoc secondary (non-confirmatory) disclosure for m=8 required"),
        (r"non-blind", "Explicit non-blind qualification for 64-ep dev diagnostic attributions required"),
        (r"\+5\.57.*-0\.47", "Same-slice 64-ep dev +-20% comparator margins vs Linear-46 and Prior-Gen required"),
        (r"51\\%--54\\%|54\\%(?:/|\s+and\s+)51\\%", "Operational stress rollout failure reductions (51%--54% vs Linear-46) required"),
        (r"4/4.*3/4", "Explicit 4/4 and 3/4 dev-slice perturbation-robustness attribution required"),
        (r"Predecessor PredVQ \(246w,\s*Multi-Factor.*246-weight", "Honest multi-factor predecessor framing required"),
        (r"Time-Aware Shapers \(TAS\).*100\.00\\% and 99\.97\\% nominal (?:joint )?SLA.*1/6,?\{?,?\}?240.*97\.35\\%", "Up-front (TAS) expansion and side-by-side nominal SLA disclosure with exact 207/208 95% cluster CP bound (97.35%) required in Abstract"),
        (r"\\lambda_\{\\max\}=8\$? on the primary set.*primary-set stress-best \$\\lambda_\{\\max\}=8\$.*85\.35\\%.*?\+8\.65\$?~pp.*?\+9\.13\$?~pp", "Primary-set-qualified comparison against stress-best NoVQ (lambda_max=8: +8.65 pp 3-Stress, +9.13 pp Async) required"),
        (r"zhao2026jointflow.*li2024decage,sheng2026hrllc.*incompatible control planes.*zhang2026ttppo", "Explicit control-plane taxonomy distinguishing [13]-[15] from fixed-TAS [5],[8],[10],[12],[16],[17] required"),
        (r"Co-Design Attribution.*Queue Scaffold vs\.\\\s*Nonlinear RL", "Explicit queue-scaffold vs nonlinear-RL co-design attribution required"),
        (r"Disjoint-Episode Replication.*99\.97\\%.*99\.98\\%.*97\.35\\%.*207/208.*75\.99\\%.*92\.60\\%.*93\.94\\%.*65\.97\\%.*\+2\.31.*\+0\.01.*-2\.02.*\+5\.96.*6/7.*-0\.38", "Full honest disjoint-episode primary, secondary, exact 207/208 cluster-valid CP bound (97.35%), and 6/7 C++17 (-0.38 pp OLLA) replication disclosure required in Section IV-B"),
        (r"\\begin\{proposition\}\[Shield-Free Bounded-Logit Preemption Property\].*unconditionally.*\\Delta\\ell_\{u,U_0\}\\!\\in\\!\\mathbb\{R\}.*conditionally under \$\\Delta\\ell_\{u,U_0\}\\!\\ge\\!\s*0\$.*\\begin\{IEEEproof\}.*4\.82.*empirical operating property.*99\.21\\%.*2\.42.*\[2\.06,2\.88\].*2\.97.*\\end\{IEEEproof\}", "Formal Proposition 2 + IEEEproof cleanly separating unconditional (4.82) from conditional Delta_ell>=0 (2.42, [2.06,2.88] < 2.97) Bounded-Logit Preemption Property required"),
        (r"91\.41\\%.*\+0\.31\$?~pp.*0\.9136.*\+1\.65\$?~pp.*\+1\.78\$?~pp.*\+1\.93\$?~pp.*\+4\.53\$?~pp.*0\.0528.*4\.0.*\+1\.35\$?~pp.*0\.2290.*2\.2.*-1\.24\$?~pp.*-1\.60\$?~pp.*-1\.98\$?~pp.*0\.0728.*0\.0414.*-0\.42.*1\.72\$?~pp.*79\.69\\%.*77\.97\\%.*0\.3348.*0\.1796.*98\.75\\%.*-5\.52\$?~pp.*99\.54\\%.*99\.21\\%.*S_\{a,p\}\\ll V_t.*99\.99\\%.*315\{,\}020", "Complete unconfounded CPPO Linear-46, single-factor cross-batch credit DEV64 attribution, and S_{a,p}<<V_t explanation of 99.99% over 315,020 checks required"),
        (r"Blind 10-Seed Retrain \(Read-Only\).*10 fresh disjoint seeds from scratch.*permuted.*10/10.*0/96\$?\s+C\+\+17 mismatches.*99\.94\\%.*2/3\{,\}120.*95\.84\\%.*205/208.*75\.75.*75\.40\\%.*92\.98.*91\.15\\%.*-1\.03.*-1\.44.*0\.0284.*-0\.77.*-1\.19.*91\.25.*93\.37\\%.*66\.77.*65\.69\\%.*84\.42.*79\.42\\%.*99\.74.*76\.18.*92\.55.*91\.25\\%.*0\.2038.*\+11\.67.*\+12\.37.*\+3\.03.*\+3\.31.*\+6\.03.*\+6\.19.*-46.*-41\\%.*\+4\.23.*\+7\.60.*\+8\.80.*\+8\.74.*-39.*-36\\%.*-32.*-37\\%.*0\.0070.*100\.0\\%.*82\.21.*75\.77\\%.*57\.50.*57\.40\\%", "Complete one-shot read-only blind 10-disjoint-seed retrain disclosure across both frozen blind sets (including honest -1.03/-1.44 pp seed variance, 95.84% CP [205/208], all 5 core margins, Lyap FinalIter, and C++17 32-UE/EESM20/Exog.) required"),
        (r"V_\{\\mathrm\{eff\}\}=V_\{\\max\}=4\.0.*V_\{\\mathrm\{eff\}\}=V_t\\in\[1\.25,V_\{\\max\}\]", "Explicit definition of V_max=4.0 and both branches of V_eff required prior to Eq. (12)"),
        (r"cutoff offset \$t_\{\\mathrm\{cut\},0\}=0\.50\$~ms", "Mathematically consistent intra-batch cutoff offset t_{cut,0}=0.50 ms in Sec. III-A required"),
        (r"unpublished 246-weight predecessor", "Explicit disclosure that the 246-weight predecessor is an unpublished internal prototype required"),
        (r"post-dev diagnostic", "Explicit disclosure that the >=ref-0.10 pp non-degraded SLA ledger is a post-dev diagnostic required"),
        (r"100\.0\\% SLA across all 7 UE-scaled 20--32-UE regimes \(5 Python,\s*2 finer-granularity C\+\+17", "Explicit Abstract disclosure of 100.0% SLA across all 7 UE-scaled 20-32 UE regimes (5 Python, 2 C++17) required"),
        (r"\\Delta_0=4\.60\$~ms.*9\.60\$~ms.*0\.30\$~ms arrival-jitter rescue tolerance only on last-chance \$U_0\$.*4\.30\$~ms", "Consistent gate-open horizon (4.60/9.60 ms) vs U0 jitter-rescue admission (4.30 ms) explanation required"),
        (r"aggregate stack-mechanics gap.*-15\.00.*-10\.58", "Honest aggregate stack-mechanics gap framing required"),
        (r"0\.77/0\.66/0\.67.*93\.27\\%.*90\.38\\%", "Explicit 10-seed cross-seed SD and min disclosure required"),
        (r"auxiliary.*near-zero", "Explicit disclosure of auxiliary eta_pred skip-drift addend near-zero role required"),
        (r"Neither non-learned VQ rules", "Explicit complementarity between VQ rules, VQ-free RL, settled-VQ RL, and Linear-46 RL required"),
        (r"Linear-46.*PredVQ|PredVQ.*Linear-46", "Explicit disclosure that Linear-46 shares PredVQ and uses CEM-ES required"),
        (r"throttle AET", "Exact disclosure that calibrator V_t throttles AET/negative logits required"),
        (r"TSCAI phase-drift", "Explicit disclosure of shared causal TSCAI phase-drift slot gating in F_k(b) required"),
        (r"balanced operating point", "Explicit balanced operating-point framing for PredVQ-RL Adapt required"),
        (r"settled-VQ RL ablations", "Accurate Panel B comparator description as 10-seed retrained settled-VQ RL ablations required"),
        (r"Terminal-truncated", "Accurate terminal-truncated 2.0 s rollout (V_T=0) training disclosure required"),
        (r"1\.28\\sigma_u.*0\.9985.*0\.9913", "Exact 1.28*sigma_u finite-horizon buffer formula and 0.9985/0.998 inactivity note required"),
        (r"\\\{0\\\}(?:\\!)?\\cup(?:\\!)?\\\{r\s*(?:\\!)?\\in\s*(?:\\!)?\\\{(?:1\.\.3|1,\s*2,\s*3)\\\}", "Non-empty max({0} U {r in {1,2,3}: ...}) in Eq. (4) required"),
        (r"C_\{\\mathrm\{fut\}\}=\\max\(C_\{\\mathrm\{full\}\}", "Explicit definition of future-slot capacity C_fut required"),
        (r"\\phi_\{u,p\}=\\min\(1,\s*C_p/\\hat\{B\}_u\)", "Explicit definition of completion ratio phi_{u,p}=min(1, C_p/B_hat_u) required"),
        (r"\\hat\{Q\}_u\^2.*\\hat\{Q\}_u", "Contract-weighted hat{Q}_u in Eq. (12) training cost required"),
        (r"lower-SINR \(less-conservative\) \\texttt\{NR\\_MCS\\_TAB1\} thresholds", "Accurate lower-SINR (less-conservative) NR_MCS_TAB1 threshold physics required"),
        (r"cuts this stack-backoff loss by \$\+9\.85\$~pp over the multi-factor (?:\\texttt\{Predecessor\}|Predecessor).*NoLAObs.*\+4\.33\$~pp", "Accurate multi-factor (+9.85 pp) vs single-factor NoLAObs (+4.33 pp) C++17 backoff attribution required"),
        (r"CEM-trained.*Linear-46", "Explicit CEM-trained Linear-46 qualification required"),
        (r"2,160-B static-context", "Accurate 2,160-B static-context C99 qualification required"),
        (r"t_\{\\mathrm\{cut\}\}\(b\)=bT_\{\\mathrm\{b\}\}\+t_\{\\mathrm\{cut\},0\}.*-t_\{\\mathrm\{cut\},0\}\)/T_\{\\mathrm\{b\}\}.*-\s*t_\{\\mathrm\{cut\},0\}\s*\+\s*t_\{\\mathrm\{open\}\}", "Consistent intra-batch cutoff offset symbol t_{cut,0} across Sec. II-A, Eq. (1), and Eq. (5) required"),
        (r"\\label\{tab:main_blind\}.*?\\end\{flushleft\}\s*\\vspace\{-3pt\}\s*\\end\{table\*\}.*\\label\{tab:gen_cpp\}.*?\\end\{flushleft\}\s*\\vspace\{-3pt\}\s*\\end\{table\*\}", "Relaxed \\vspace{-3pt} bottom spacing required on both Table I and Table II"),
        (r"non-MCS-table stack mechanics \(e\.g\.,\s*fast(?:er)? deadband-free VQ-LA EWMA and 8-HARQ ledger\)", "Accurate composite non-MCS-table stack mechanics qualification in Sec. IV-D required"),
        (r"softplus\s+\$w_\{\\mathrm\{prb\}\},\s*w_\{\\mathrm\{vq\}\}>0\$.*\\begin\{proposition\}\[Shield-Free Bounded-Logit Preemption Property\].*w_\{\\mathrm\{prb\}\},w_\{\\mathrm\{vq\}\}\\!>\\!0.*\\mathcal\{F\}_k\(b\).*online", "Explicit softplus positivity of w_prb, w_vq > 0, menu feasibility (u,U_0) in F_k(b), and online argmax qualification in Proposition 2 required"),
        (r"Linear-46 \(CEM-RL,\s*w/ PredVQ\)\$\^\\S\$.*\$\^\\S\$CEM pre-locked;\s*CPPO Lin-46 \(\$91\.77\\%\$ dev Stress\)\s*stays on dev \(blind lock\);\s*blind 10-seed retrain", "Table I footnote ^\\S explicitly explaining why pre-locked CEM Linear-46 stays in Table I while CPPO Linear-46 stays on dev and pointing to blind 10-seed retrain required"),
        (r"\+5\.57\$?\s+to\s+\$\+8\.18\$?~pp 3-Stress vs\.\\\s*CEM Lin-46 in \$4/4\$;\s*\$3/4\$ vs\.\\\s*Predecessor,\s*thresh\.\\\s*\$\+20\\%\$:\s*\$-0\.47\$~pp", "Explicit 3-Stress metric and thresh. +20% group attribution for +5.57..+8.18 pp and -0.47 pp groupwise perturbation margins required"),
        (r"Blind 10-Seed Retrain \(Read-Only\).*57\.50.*57\.40\\%.*\\emph\{Exog\.\}", "Honest C++17 Exog. BLER20 disclosure (57.50%/57.40%) for blind 10-seed retrain required"),
        (r"\\textbf\{CPT\} \(cyclic periodic.*\\textbf\{PVI\} \(periodic visual inspection.*\\textbf\{AET\} \(async event telemetry", "First-use acronym expansion for CPT, PVI, and AET in Sec. II-B required"),
        (r"\\begin\{abstract\}.*?supplementary post-hoc.*?\\end\{abstract\}", "Abstract must explicitly qualify Lyap-CPPO-PID as a supplementary post-hoc baseline"),
        (r"\\begin\{abstract\}.*?104-episode primary blind set.*?104-episode 5-check mechanism replication set.*?\\end\{abstract\}", "Abstract must explicitly state 104-episode primary and 104-episode 5-check mechanism replication scope without '104-ep' shorthand"),
        (r"802\.1Q-2022", "Modernized IEEE 802.1Qbv (802.1Q-2022) standard citation required in main.tex"),
        (r"not an industrial guarantee", "Explicit scope qualification that CMDP feasibility gate is not an industrial reliability guarantee required"),
        (r"10-seed ratio mean.*\\mathbb\{E\}\[1/w_\{\\mathrm\{vq\}\}\]>1/\\mathbb\{E\}\[w_\{\\mathrm\{vq\}\}\].*\[2\.06,2\.88\]\$?,\s*max \$2\.88\$.*2\.97>2\.88\\ge 2\.42.*for all seeds", "Explicit 10-seed per-seed ratio mean (Jensen E[1/w_vq]>1/E[w_vq]) and [2.06,2.88] < 2.97 all-seed Tight-99% preemption proof required in Proposition 2"),
        (r"retaining \$H_1\$ \+ 4 Linear-46/Predecessor checks,\s*omitting \$H_2\$--\$H_6\$", "Factually accurate disclosure that m=5 replication retains H1 + 4 core mechanism checks and omits H2--H6 from the confirmatory family required"),
        (r"5 Python \[20,\s*\$24\\!\\times\\!2\$,\s*\$32\\!\\times\\!2\$ UE\] \+ 2 C\+\+17 \[32 UE Tight-6,\s*Abund\.-8\] = 7 UE-scaled regimes", "Explicit enumeration of all 7 UE-scaled 20-32 UE regimes (distinguished from 16-UE mix/erasure rows) required in Table II"),
        (r"16-constant recalibration/retrain", "Explicit >2-UL TDD single-frame boundary (16-constant recalibration/retrain) required in Sec. V"),
        (r"factorized MARL,\s*not general MARL", "Explicit scope boundary that QMIX comparison does not generalize to all MARL required"),
        (
            r"\\newif\\ifdoubleblind.*\\ifdoubleblind\s*\\author.*?\\else\s*\\author\{\s*\\IEEEauthorblockN\{(?:\\[{}]|\{[^{}]*\}|[^{}])+\}\s*\\IEEEauthorblockA\{(?:\\[{}]|\{[^{}]*\}|(?!\\\\)[^{}])+\\\\(?:\\[{}]|\{[^{}]*\}|(?!\\\\)[^{}])+\\\\(?:\\[{}]|\{[^{}]*\}|[^{}])+\}(?:\s*\\and\s*\\IEEEauthorblockN\{(?:\\[{}]|\{[^{}]*\}|[^{}])+\}\s*\\IEEEauthorblockA\{(?:\\[{}]|\{[^{}]*\}|[^{}])+\})*(?:\s*\\thanks\{(?:\\[{}]|\{[^{}]*\}|[^{}])*\})*\s*\}\s*\\fi.*\\ifdoubleblind anonymized code archive included\.\\else reproduction code archive available\.\\fi",
            "Atomic \\ifdoubleblind switch with >=4-line IEEE single-blind \\author block (supporting \\IEEEauthorrefmark, \\and, and \\thanks) and Section V code-availability phrasing required",
        ),
        (r"\\textbf\{0 exceedances\}.*Author-built simulators.*\\textbf\{Conclusion:\}.*?0\.00\\%\$\s*override", "Expanded Page 6 prose ('0 exceedances', 'Author-built simulators', '0.00% override' in Conclusion) required"),
    ]
    for pat, msg in required_patterns:
        if not re.search(pat, tex_nc, flags=re.IGNORECASE | re.DOTALL):
            raise AssertionError(f"Missing required semantic check: {msg}")

    s19 = json.loads(V91_CERT19_SUMMARY.read_text(encoding="utf-8"))
    r20 = json.loads(V91_REP20_SUMMARY.read_text(encoding="utf-8"))
    dev19 = json.loads(V91_DEV64_LAT_SUMMARY.read_text(encoding="utf-8"))
    fort64 = json.loads(V91_FORT_SUMMARY.read_text(encoding="utf-8"))
    s8 = json.loads(V8_CERT18_SUMMARY.read_text(encoding="utf-8"))
    ext_lyap = json.loads(V91_EXT_LYAP_BLIND_SUMMARY.read_text(encoding="utf-8"))
    ext_dev = json.loads(V91_EXT_LYAP_DEV_SUMMARY.read_text(encoding="utf-8"))
    diag64 = json.loads(V91_DEV64_DIAG_SUMMARY.read_text(encoding="utf-8"))
    attrib64 = json.loads(V91_DEV64_ATTRIB_SUMMARY.read_text(encoding="utf-8"))
    indep64 = json.loads(V91_DEV64_INDEP_SUMMARY.read_text(encoding="utf-8"))
    blind_indep = json.loads(V91_BLIND_INDEP_SUMMARY.read_text(encoding="utf-8"))
    bi19 = blind_indep["cert19"]
    bi20 = blind_indep["rep20"]
    bicb = blind_indep["combined_cert19_rep20_clopper_pearson"]["IndepRetrain_Adapt"]
    ly19 = ext_lyap["cert19"]
    ly20 = ext_lyap["rep20"]
    om32 = diag64["oat_32arms_max_abs_deltas_pp"]
    td64 = diag64["cpp17_eesm_bler20_telescopic_root_cause_dev64"]
    jm16 = attrib64["joint_16const_random_20pct_perturbation"]["max_abs_deltas_pp"]
    jm64 = indep64["joint_16const_random_20pct_perturbation_64draws"]["max_abs_deltas_pp"]
    jp64 = indep64["joint_16const_random_20pct_perturbation_64draws"]["p95_abs_deltas_pp"]
    iv64 = indep64["paired_indep_vs_orig_dev64"]["Adapt_Indep_vs_Orig"]
    icpp64 = indep64["cpp17_cross_stack_dev64"]
    p_lin_cppo = attrib64["paired_vs_predvq_v9_1_adapt_dev64"]["Linear46_CPPO_BestVal"]
    p_imm_sh = attrib64["paired_vs_predvq_v9_1_adapt_dev64"]["MLP255_ImmShaped_BestVal"]
    p_imm_un = attrib64["paired_vs_predvq_v9_1_adapt_dev64"]["MLP255_ImmUnshaped_BestVal"]
    pre64 = attrib64["bounded_logit_preemption_empirical_audit_dev64"]
    pa = s19["panel_a_cert19_16ue"]
    hyps = s19["primary_confirmatory_family_holm_m6"]["hypotheses"]
    pb = s19["panel_b_cert19_multi_timing"]
    pc = s19["panel_c_cert19_generalization_11regimes"]
    pd = s19["panel_d_cpp17_7regimes"]
    vd = s19["panel_d_eesm_bler20_variance_decomposition"]
    lat = dev19["c99_kernel_latency_v9_1"]
    s2_ckpts = json.loads(V91_STAGE2_WEIGHTS.read_text(encoding="utf-8"))["checkpoints_best_val"]["predvq_v9_1"]
    if len(s2_ckpts) != 10:
        raise AssertionError(f"Expected 10 frozen seed vectors in {V91_STAGE2_WEIGHTS}, got {len(s2_ckpts)}!")
    w_prb_seeds = [0.08 * _softplus(float(vec[254])) for vec in s2_ckpts.values()]
    w_vq_seeds = [_softplus(float(vec[255])) for vec in s2_ckpts.values()]
    qth_40_seeds = [(2.0 * 4.0 + wp) / wq for wp, wq in zip(w_prb_seeds, w_vq_seeds)]
    qth_125_seeds = [(2.0 * 1.25 + wp) / wq for wp, wq in zip(w_prb_seeds, w_vq_seeds)]
    qthp_40_seeds = [(4.0 + wp) / wq for wp, wq in zip(w_prb_seeds, w_vq_seeds)]
    tight99_offset = 1.40 * math.sqrt(2.0) * 1.50
    if not (max(qthp_40_seeds) < tight99_offset):
        raise AssertionError(
            f"Proposition 2 all-seed Tight-99% zero-debt preemption violated: max Q_th^+(4.0)={max(qthp_40_seeds):.4f} >= {tight99_offset:.4f}!"
        )

    expected_exact = [
        f"{pa['PredVQ_v9_1_Adapt']['nom_sla']['mean']*100:.2f}",
        f"{pa['PredVQ_v9_1_Adapt']['nom_async']['mean']*100:.2f}",
        f"[{pa['PredVQ_v9_1_Adapt']['nom_async']['ci95'][0]*100:.2f},{pa['PredVQ_v9_1_Adapt']['nom_async']['ci95'][1]*100:.2f}]",
        f"{pa['PredVQ_v9_1_Adapt']['nom_wue']['mean']*100:.2f}",
        f"{pa['PredVQ_v9_1_Adapt']['bler20_sla']['mean']*100:.2f}",
        f"{pa['PredVQ_v9_1_Adapt']['olla_sla']['mean']*100:.2f}",
        f"{pa['PredVQ_v9_1_Adapt']['recov10s_sla']['mean']*100:.2f}",
        f"{pa['PredVQ_v9_1_Adapt']['stress3_sla']['mean']*100:.2f}",
        f"[{pa['PredVQ_v9_1_Adapt']['stress3_sla']['ci95'][0]*100:.2f},{pa['PredVQ_v9_1_Adapt']['stress3_sla']['ci95'][1]*100:.2f}]",
        f"{pa['PredVQ_v9_1_Adapt']['tighten_sla']['mean']*100:.2f}",
        f"{pa['PredVQ_v9_1_FinalIter']['nom_async']['mean']*100:.2f}",
        f"{pa['PredVQ_v9_1_FinalIter']['stress3_sla']['mean']*100:.2f}",
        f"{pa['PredVQ_v9_1_s0.00']['nom_async']['mean']*100:.2f}",
        f"{pa['PredVQ_v9_1_s0.00']['stress3_sla']['mean']*100:.2f}",
        f"{pa['PredVQ_v9_1_s1.50']['stress3_sla']['mean']*100:.2f}",
        f"{pa['PredVQ_v8_Adapt']['stress3_sla']['mean']*100:.2f}",
        f"{pa['HardPLC_PredVQ_v9_1']['nom_async']['mean']*100:.2f}",
        f"{pa['HardPLC_PredVQ_v9_1']['stress3_sla']['mean']*100:.2f}",
        f"{pa['NoVQ_v9_1_lam6.0']['nom_async']['mean']*100:.2f}",
        f"{pa['NoVQ_v9_1_lam6.0']['stress3_sla']['mean']*100:.2f}",
        f"{pa['LinearIdxV91_46p']['nom_async']['mean']*100:.2f}",
        f"{pa['LinearIdxV91_46p']['stress3_sla']['mean']*100:.2f}",
        f"{pa['QMIX_2Tier_5s_FullShell']['nom_async']['mean']*100:.2f}",
        f"{pa['QMIX_2Tier_5s_Unshielded']['nom_sla']['mean']*100:.2f}",
        f"{pa['FixedPLCPrio_PureVQDPP']['nom_async']['mean']*100:.2f}",
        f"{pa['CausalExact1Batch_BnB_v2']['nom_async']['mean']*100:.2f}",
        f"{pa['Becker2025_HybridCG_10s']['nom_async']['mean']*100:.2f}",
        f"{pa['CG_Type1_PF']['nom_async']['mean']*100:.2f}",
        f"{hyps['H1_VQ_Stress_Gain_vs_NoVQ6']['mean_diff']*100:+.2f}",
        f"{hyps['H2_Contract_vs_StaticClass_Cfg4']['mean_diff']*100:+.2f}",
        f"{hyps['H3_PureRule_Gain_vs_FixedPLCPure']['mean_diff']*100:+.2f}",
        f"{hyps['H4_MARL_Gain_vs_QMIX5s']['mean_diff']*100:+.2f}",
        f"{hyps['H5_ExactBnB_Gain']['mean_diff']*100:+.2f}",
        f"{hyps['H6_Autonomous_vs_HardPLCHybrid_PLCHeavy']['mean_diff']*100:+.2f}",
        f"{pb['cfg3_mixed_intraclass']['PredVQ_v9_1']['nom_async']['mean']*100:.2f}",
        f"{pb['cfg3_mixed_intraclass']['PredVQ_v9_1']['bler20_sla']['mean']*100:.2f}",
        f"{pb['cfg4_continuous_nonaligned']['PredVQ_v9_1']['nom_async']['mean']*100:.2f}",
        f"{pb['cfg4_continuous_nonaligned']['PredVQ_v9_1']['bler20_sla']['mean']*100:.2f}",
        f"{pb['cfg4_continuous_nonaligned']['StaticContract_Alpha98']['nom_async']['mean']*100:.2f}",
        f"{pb['cfg4_continuous_nonaligned']['StaticClass_CPT_Only']['nom_async']['mean']*100:.2f}",
        f"{pb['cfg4_continuous_nonaligned']['StaticClass_CPT_Only']['bler20_sla']['mean']*100:.2f}",
        f"{pc['eesm_nom']['PredVQ_v9_1_Adapt']['async_timely']['mean']*100:.2f}",
        f"{pc['eesm_olla']['PredVQ_v9_1_Adapt']['async_timely']['mean']*100:.2f}",
        f"{pc['eesm_bler20']['PredVQ_v9_1_Adapt']['sla']['mean']*100:.1f}",
        f"{pc['scale_32ue']['PredVQ_v9_1_Adapt']['async_timely']['mean']*100:.2f}",
        f"{pc['congested_32ue']['PredVQ_v9_1_Adapt']['async_timely']['mean']*100:.2f}",
        f"{pc['mix_plc_heavy']['PredVQ_v9_1_Adapt']['async_timely']['mean']*100:.2f}",
        f"{pc['mix_plc_heavy']['CausalExact1Batch_BnB_v2']['async_timely']['mean']*100:.2f}",
        f"{pd['cpp_16ue_nom']['PredVQ_v9_1_Adapt']['async_timely']*100:.2f}",
        f"{pd['cpp_16ue_plc_heavy']['PredVQ_v9_1_Adapt']['met']*100:.1f}",
        f"{pd['cpp_16ue_bler20_imp']['PredVQ_v9_1_Adapt']['met']*100:.1f}",
        f"{pd['cpp_16ue_eesm_bler20']['PredVQ_v9_1_Adapt']['met']*100:.1f}",
        f"{pd['cpp_32ue_tight6']['PredVQ_v9_1_Adapt']['async_timely']*100:.2f}",
        f"{pd['cpp_32ue_abundant8']['PredVQ_v9_1_Adapt']['async_timely']*100:.2f}",
        f"{vd['PredVQ_v9_1_Adapt']['stack_mechanics_delta_pp']:.2f}",
        f"{vd['PredVQ_v9_1_Adapt']['prng_realization_delta_pp']:+.2f}",
        f"{lat['16ue_nominal']['p99_us']:.2f}",
        f"{lat['32ue_congested']['p99_us']:.2f}",
        f"{lat['16ue_nominal']['max_us']:.2f}",
        f"{lat['32ue_congested']['max_us']:.2f}",
        f"{r20['panel_a_rep20_16ue']['PredVQ_v9_1_Adapt']['nom_sla']['mean']*100:.2f}",
        f"{r20['panel_a_rep20_16ue']['PredVQ_v9_1_Adapt']['nom_async']['mean']*100:.2f}",
        f"{r20['panel_a_rep20_16ue']['PredVQ_v9_1_Adapt']['stress3_sla']['mean']*100:.2f}",
        f"{r20['panel_a_rep20_16ue']['PredVQ_v9_1_Adapt']['tighten_sla']['mean']*100:.2f}",
        f"{r20['panel_eesm_rep20_python']['eesm_nom']['PredVQ_v9_1_Adapt']['async_timely']['mean']*100:.2f}",
        f"{r20['primary_replication_family_holm_m5']['hypotheses']['R1_VQ_Stress3_vs_NoVQ6']['mean_diff']*100:+.2f}",
        f"{r20['primary_replication_family_holm_m5']['hypotheses']['R2_Nonlinear_Async_vs_Linear46']['mean_diff']*100:+.2f}",
        f"{r20['primary_replication_family_holm_m5']['hypotheses']['R3_Nonlinear_Stress3_vs_Linear46']['mean_diff']*100:+.2f}",
        f"{r20['primary_replication_family_holm_m5']['hypotheses']['R4_Tight9995_vs_PriorGen']['mean_diff']*100:+.2f}",
        f"{r20['primary_replication_family_holm_m5']['hypotheses']['R5_EESM_Nom_vs_PriorGen']['mean_diff']*100:+.2f}",
        f"{ly19['panel_a_16ue']['Lyap_CPPO_PID']['nom_sla']['mean']*100:.2f}",
        f"{ly19['panel_a_16ue']['Lyap_CPPO_PID']['nom_async']['mean']*100:.2f}",
        f"[{ly19['panel_a_16ue']['Lyap_CPPO_PID']['nom_async']['ci95'][0]*100:.2f},{ly19['panel_a_16ue']['Lyap_CPPO_PID']['nom_async']['ci95'][1]*100:.2f}]",
        f"{ly19['panel_a_16ue']['Lyap_CPPO_PID']['nom_wue']['mean']*100:.2f}",
        f"{ly19['panel_a_16ue']['Lyap_CPPO_PID']['stress3_sla']['mean']*100:.2f}",
        f"[{ly19['panel_a_16ue']['Lyap_CPPO_PID']['stress3_sla']['ci95'][0]*100:.2f},{ly19['panel_a_16ue']['Lyap_CPPO_PID']['stress3_sla']['ci95'][1]*100:.2f}]",
        f"{ly19['panel_a_16ue']['Lyap_CPPO_PID']['tighten_sla']['mean']*100:.2f}",
        f"{ly19['paired_h2h_predvq_v9_1_vs_lyap_cppo_pid']['v91_vs_lyap_nom_async']['mean_diff']*100:+.2f}",
        f"{ly19['paired_h2h_predvq_v9_1_vs_lyap_cppo_pid']['v91_vs_lyap_stress3_sla']['mean_diff']*100:+.2f}",
        f"{ly19['paired_h2h_predvq_v9_1_vs_lyap_cppo_pid']['v91_vs_lyap_tighten_sla']['mean_diff']*100:+.2f}",
        f"{ly20['panel_a_16ue']['Lyap_CPPO_PID']['nom_sla']['mean']*100:.2f}",
        f"{ly20['panel_a_16ue']['Lyap_CPPO_PID']['nom_async']['mean']*100:.2f}",
        f"{ly20['panel_a_16ue']['Lyap_CPPO_PID']['stress3_sla']['mean']*100:.2f}",
        f"{ly20['panel_a_16ue']['Lyap_CPPO_PID']['tighten_sla']['mean']*100:.2f}",
        f"{ly20['paired_h2h_predvq_v9_1_vs_lyap_cppo_pid']['v91_vs_lyap_nom_async']['mean_diff']*100:+.2f}",
        f"{ly20['paired_h2h_predvq_v9_1_vs_lyap_cppo_pid']['v91_vs_lyap_stress3_sla']['mean_diff']*100:+.2f}",
        f"{ly20['paired_h2h_predvq_v9_1_vs_lyap_cppo_pid']['v91_vs_lyap_tighten_sla']['mean_diff']*100:+.2f}",
        f"{ly19['panel_a_16ue']['Lyap_CPPO_PID_FinalIter']['nom_async']['mean']*100:.2f}",
        f"{ly19['panel_a_16ue']['Lyap_CPPO_PID_FinalIter']['stress3_sla']['mean']*100:.2f}",
        f"{ly19['panel_a_16ue']['Lyap_CPPO_PID_FinalIter']['tighten_sla']['mean']*100:.2f}",
        f"{ly20['panel_a_16ue']['Lyap_CPPO_PID_FinalIter']['nom_async']['mean']*100:.2f}",
        f"{ly20['panel_a_16ue']['Lyap_CPPO_PID_FinalIter']['stress3_sla']['mean']*100:.2f}",
        f"{ly20['panel_a_16ue']['Lyap_CPPO_PID_FinalIter']['tighten_sla']['mean']*100:.2f}",
        f"{om32['max_abs_nom_async_delta_pp']:.2f}",
        f"{om32['max_abs_stress3_sla_delta_pp']:.2f}",
        f"{om32['max_abs_tighten_sla_delta_pp']:.2f}",
        f"{om32['max_abs_eesm_nom_async_delta_pp']:.2f}",
        f"{om32['max_abs_eesm_bler20_sla_delta_pp']:.2f}",
        f"{td64['telescopic_by_arm']['PredVQ_v9_1_Adapt']['mac_8harq_ledger_delta_pp']:+.2f}",
        f"{td64['telescopic_by_arm']['PredVQ_v9_1_Adapt']['mcs_thresh_16qam_eesm_delta_pp']:+.2f}",
        f"{td64['telescopic_by_arm']['PredVQ_v9_1_Adapt']['total_sync_stack_mechanics_delta_pp']:+.2f}",
        f"{td64['telescopic_by_arm']['PredVQ_v8_Adapt']['mac_8harq_ledger_delta_pp']:+.2f}",
        f"{td64['telescopic_by_arm']['PredVQ_v8_Adapt']['mcs_thresh_16qam_eesm_delta_pp']:+.2f}",
        f"{td64['telescopic_by_arm']['PredVQ_v8_Adapt']['total_sync_stack_mechanics_delta_pp']:+.2f}",
        f"{td64['v91_vs_v8_reversal_decomposition']['differential_mac_8harq_shift_pp']:+.2f}",
        f"{p_lin_cppo['nom_async']['mean_diff_pp']:+.2f}",
        f"{p_lin_cppo['eesm_nom_async']['mean_diff_pp']:+.2f}",
        f"{p_lin_cppo['eesm_bler20_sla']['mean_diff_pp']:+.2f}",
        f"{-p_imm_sh['nom_async']['mean_diff_pp']:+.2f}",
        f"{-p_imm_sh['stress3_sla']['mean_diff_pp']:+.2f}",
        f"{-p_imm_un['stress3_sla']['mean_diff_pp']:+.2f}",
        f"{pre64['dl_nonneg_overall_pct']:.2f}",
        f"{pre64['dl_nonneg_above_emp_thresh_pct']:.2f}",
        f"{pre64['empirical_aet_preemption_rate_pct']:.2f}",
        f"{int(pre64['above_emp_thresh_with_competing_aet_evals']) // 1000}{{,}}{int(pre64['above_emp_thresh_with_competing_aet_evals']) % 1000:03d}",
        f"{p_imm_sh['eesm_bler20_sla']['arm_mean_pct']:.2f}",
        f"{jm64['max_abs_nom_async_delta_pp']:.2f}",
        f"{jm64['max_abs_stress3_sla_delta_pp']:.2f}",
        f"{jm64['max_abs_eesm_nom_async_delta_pp']:.2f}",
        f"{jp64['p95_abs_nom_async_delta_pp']:.2f}",
        f"{jp64['p95_abs_stress3_sla_delta_pp']:.2f}",
        f"{jp64['p95_abs_tighten_sla_delta_pp']:.2f}",
        f"{jp64['p95_abs_eesm_nom_async_delta_pp']:.2f}",
        f"{jp64['p95_abs_eesm_bler20_sla_delta_pp']:.2f}",
        f"{iv64['nom_sla']['indep_mean_pct']:.2f}",
        f"{iv64['nom_async']['indep_mean_pct']:.2f}",
        f"{iv64['stress3_sla']['indep_mean_pct']:.2f}",
        f"{iv64['tighten_sla']['indep_mean_pct']:.2f}",
        f"{bi19['panel_a_16ue']['IndepRetrain_Adapt']['nom_sla']['mean']*100:.2f}",
        f"{bicb['two_sided_95_cp_lb_pct']:.2f}",
        f"{bi19['panel_a_16ue']['IndepRetrain_Adapt']['nom_async']['mean']*100:.2f}",
        f"{bi20['panel_a_16ue']['IndepRetrain_Adapt']['nom_async']['mean']*100:.2f}",
        f"{bi19['panel_a_16ue']['IndepRetrain_Adapt']['stress3_sla']['mean']*100:.2f}",
        f"{bi20['panel_a_16ue']['IndepRetrain_Adapt']['stress3_sla']['mean']*100:.2f}",
        f"{bi19['paired_h2h']['indep_adapt_vs_orig_adapt_stress3_sla']['mean_diff']*100:+.2f}",
        f"{bi20['paired_h2h']['indep_adapt_vs_orig_adapt_stress3_sla']['mean_diff']*100:+.2f}",
        f"{bi19['panel_a_16ue']['IndepRetrain_Adapt']['tighten_sla']['mean']*100:.2f}",
        f"{bi20['panel_a_16ue']['IndepRetrain_Adapt']['tighten_sla']['mean']*100:.2f}",
        f"{bi19['panel_eesm_python']['eesm_nom']['IndepRetrain_Adapt']['async_timely']['mean']*100:.2f}",
        f"{bi20['panel_eesm_python']['eesm_nom']['IndepRetrain_Adapt']['async_timely']['mean']*100:.2f}",
        f"{bi19['panel_eesm_python']['eesm_bler20']['IndepRetrain_Adapt']['sla']['mean']*100:.2f}",
        f"{bi20['panel_eesm_python']['eesm_bler20']['IndepRetrain_Adapt']['sla']['mean']*100:.2f}",
        f"{bi19['paired_h2h']['indep_adapt_vs_novq6_stress3_sla']['mean_diff']*100:+.2f}",
        f"{bi20['paired_h2h']['indep_adapt_vs_novq6_stress3_sla']['mean_diff']*100:+.2f}",
        f"{bi19['paired_h2h']['indep_adapt_vs_lin46_nom_async']['mean_diff']*100:+.2f}",
        f"{bi20['paired_h2h']['indep_adapt_vs_lin46_nom_async']['mean_diff']*100:+.2f}",
        f"{bi19['paired_h2h']['indep_adapt_vs_lin46_stress3_sla']['mean_diff']*100:+.2f}",
        f"{bi20['paired_h2h']['indep_adapt_vs_lin46_stress3_sla']['mean_diff']*100:+.2f}",
        f"{bi19['paired_h2h']['indep_adapt_vs_v8_tighten_sla']['mean_diff']*100:+.2f}",
        f"{bi20['paired_h2h']['indep_adapt_vs_v8_tighten_sla']['mean_diff']*100:+.2f}",
        f"{bi19['paired_h2h']['indep_adapt_vs_v8_eesm_nom_async']['mean_diff']*100:+.2f}",
        f"{bi20['paired_h2h']['indep_adapt_vs_v8_eesm_nom_async']['mean_diff']*100:+.2f}",
        f"{bi19['panel_d_cpp17_7regimes']['cpp_16ue_eesm_bler20']['IndepRetrain_Adapt']['met']*100:.2f}",
        f"{bi20['panel_d_cpp17_7regimes']['cpp_16ue_eesm_bler20']['IndepRetrain_Adapt']['met']*100:.2f}",
        f"{bi19['panel_d_cpp17_7regimes']['cpp_16ue_bler20_imp']['IndepRetrain_Adapt']['met']*100:.2f}",
        f"{bi20['panel_d_cpp17_7regimes']['cpp_16ue_bler20_imp']['IndepRetrain_Adapt']['met']*100:.2f}",
        f"{r20['panel_a_rep20_16ue']['PredVQ_v9_1_Adapt']['bler20_sla']['mean']*100:.2f}",
        f"{sum(qth_40_seeds)/len(qth_40_seeds):.2f}",
        f"{sum(qth_125_seeds)/len(qth_125_seeds):.2f}",
        f"{sum(qthp_40_seeds)/len(qthp_40_seeds):.2f}",
        f"[{min(qthp_40_seeds):.2f},{max(qthp_40_seeds):.2f}]",
        f"{max(qthp_40_seeds):.2f}",
        f"{sum(w_vq_seeds)/len(w_vq_seeds):.2f}",
        f"[{min(w_vq_seeds):.2f},{max(w_vq_seeds):.2f}]",
        f"{sum(w_prb_seeds)/len(w_prb_seeds):.3f}",
    ]
    for snip in expected_exact:
        if snip not in tex_nc:
            raise AssertionError(f"Expected JSON-verified number {snip!r} missing from {TEX_PATH}!")

    units = [u.strip() for u in re.split(r"(?:\\\\|\\item|\n\s*\n|(?<=[.!?])\s+)", tex_nc) if u.strip()]
    cooccurrence_checks = [
        (r"PredVQ-RL Adapt", r"76\.23"),
        (r"PredVQ-RL Adapt", r"94\.01"),
        (r"PredVQ-RL Adapt", r"91\.92"),
        (r"FinalIter", r"76\.26"),
        (r"s\\!=\\!0\.00|plain settled VQ", r"91\.41"),
        (r"Predecessor PredVQ|Prior-Gen PredVQ", r"92\.21"),
        (r"Hard-PLC.*PredVQ", r"75\.60"),
        (r"NoVQ.*6", r"67\.34"),
        (r"NoVQ.*6", r"81\.31"),
        (r"Linear-46", r"72\.72"),
        (r"QMIX.*Equal Shell|QMIX\+Shell", r"67\.14"),
        (r"QMIX.*Equal Shell|QMIX\+Shell", r"12\.35"),
        (r"QMIX.*Unshielded", r"96\.19"),
        (r"Lyap-CPPO-PID", r"72\.20"),
        (r"Lyap-CPPO-PID", r"81\.60"),
        (r"Hard-PLC.*VQ-DPP", r"62\.00"),
        (r"1-Batch B\\&B", r"73\.30"),
        (r"Static-CG", r"63\.67"),
        (r"Type-1 CG", r"51\.78"),
        (r"NoUnmaskVt", r"83\.9"),
        (r"FixedVmax", r"93\.65"),
        (r"Mixed intra-class", r"90\.96"),
        (r"Continuous non-aligned", r"90\.76"),
        (r"Continuous non-aligned", r"89\.81"),
        (r"Split-MAC", r"82\.57"),
        (r"EESM Nominal", r"67\.02"),
        (r"EESM-BLER20", r"84\.6"),
        (r"16 UE EESM Nominal", r"70\.99"),
        (r"16 UE EESM-BLER20", r"81\.8"),
        (r"Exog\..*BLER20", r"64\.6"),
        (r"32 UE Tight-6", r"72\.67"),
        (r"99\.58\\%", r"97\.11\\%"),
        (r"96\.52\\%", r"98\.82\\%"),
        (r"-7\.98", r"\+5\.19"),
    ]
    for subj_pat, val_pat in cooccurrence_checks:
        if not any(
            re.search(subj_pat, u, flags=re.IGNORECASE | re.DOTALL)
            and re.search(val_pat, u, flags=re.IGNORECASE | re.DOTALL)
            for u in units
        ):
            raise AssertionError(
                f"Context-bound co-occurrence check failed: ({subj_pat!r}, {val_pat!r}) never appear in the same row/sentence!"
            )

    allowed_set = _collect_allowed_pct_and_pp_strings(
        s19, dev19, fort64, s8, r20, ext_lyap, ext_dev, diag64, attrib64, indep64, blind_indep
    )
    found_pcts = re.findall(r"(?<!\d)(\d+\.\d+)\s*\\%", tex_nc)
    found_pps = re.findall(r"[+-](\d+\.\d+)\s*(?:\\text\{\s*pp\}|~pp)", tex_nc)
    unmatched = [num_s for num_s in (found_pcts + found_pps) if num_s not in allowed_set]
    if unmatched:
        raise AssertionError(
            f"Unverified decimal percentage / pp number(s) in {TEX_PATH} not found in locked JSON artifacts: {sorted(set(unmatched))}"
        )

    if not PDF_PATH.exists():
        raise FileNotFoundError(f"Missing compiled manuscript PDF: {PDF_PATH}")
    n_pages = _count_pdf_pages(PDF_PATH)
    if n_pages != 6:
        raise AssertionError(f"IEEE ICC/GLOBECOM page budget violated: expected 6 pages, got {n_pages}!")
    _verify_pdf_times_font_embedding(PDF_PATH, require_tex_times=True, check_letter_mediabox=True)
    fig_dir = PDF_PATH.parent / "figures"
    has_gs = bool(shutil.which("gs") or shutil.which("gswin32c") or shutil.which("gswin64c"))
    for fig_nm in (
        "fig1_tdd_tsn_timing_and_arch.pdf",
        "fig2_timing_contract_and_learning.pdf",
        "fig3_pareto_and_c99_latency.pdf",
    ):
        fp = fig_dir / fig_nm
        if not fp.exists():
            raise FileNotFoundError(f"Missing figure PDF: {fp}")
        if not fp.read_bytes().startswith(b"%PDF-1.4"):
            raise AssertionError(f"{fp} is not PDF 1.4 (expected %PDF-1.4 header)!")
        if has_gs:
            _verify_pdf_times_font_embedding(fp, require_tex_times=False, check_letter_mediabox=False)

    print(
        f"PAPER PACKAGE AUDIT V9.1: PASS | locks={lock_tag} | exact_anchors={len(expected_exact)} | "
        f"cooccurrence_checks={len(cooccurrence_checks)} | exhaustively_verified_pct_pp={len(found_pcts)+len(found_pps)} | "
        f"semantic_checks={len(required_patterns)} | bolding_integrity=PASS | times_fonts=EMBEDDED | forbidden_tokens=0 | pdf_pages={n_pages}"
    )
    return {
        "locks": tot_locks,
        "exact_anchors": len(expected_exact),
        "cooccurrence_checks": len(cooccurrence_checks),
        "exhaustively_verified_pct_pp": len(found_pcts) + len(found_pps),
        "pdf_pages": n_pages,
    }


if __name__ == "__main__":
    verify_paper_package_v9_1()
