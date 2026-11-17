"""Target-blind exact-TBS/CBS/EESM compatibility preflight.

This module deliberately does not simulate channels, traffic, deadlines, policies,
or rewards. TS 38.214 TBS calculation is independent of 5G-LENA's AMC helper;
the latter explicitly documents a continuous, CRC-subtracting approximation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from fractions import Fraction
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple


TBS_TABLE = (
    24, 32, 40, 48, 56, 64, 72, 80, 88, 96, 104, 112, 120, 128, 136, 144,
    152, 160, 168, 176, 184, 192, 208, 224, 240, 256, 272, 288, 304, 320,
    336, 352, 368, 384, 408, 432, 456, 480, 504, 528, 552, 576, 608, 640,
    672, 704, 736, 768, 808, 848, 888, 928, 984, 1032, 1064, 1128, 1160,
    1192, 1224, 1256, 1288, 1320, 1352, 1416, 1480, 1544, 1608, 1672,
    1736, 1800, 1864, 1928, 2024, 2088, 2152, 2216, 2280, 2408, 2472,
    2536, 2600, 2664, 2728, 2792, 2856, 2976, 3104, 3240, 3368, 3496,
    3624, 3752, 3824,
)

MCS_TABLE_1 = tuple(zip(
    (2,) * 10 + (4,) * 7 + (6,) * 12,
    (120, 157, 193, 251, 308, 379, 449, 526, 602, 679,
     340, 378, 434, 490, 553, 616, 658,
     438, 466, 517, 567, 616, 666, 719, 772, 822, 873, 910, 948),
))

LIFTING_SIZES = (
    2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 18, 20, 22,
    24, 26, 28, 30, 32, 36, 40, 44, 48, 52, 56, 60, 64, 72, 80, 88,
    96, 104, 112, 120, 128, 144, 160, 176, 192, 208, 224, 240, 256,
    288, 320, 352, 384,
)


def floor_log2_fraction(value: Fraction) -> int:
    if value <= 0:
        raise ValueError("log2 input must be positive")
    guess = value.numerator.bit_length() - value.denominator.bit_length()
    if Fraction(2) ** guess > value:
        guess -= 1
    return guess


def round_half_up(value: Fraction) -> int:
    return (2 * value.numerator + value.denominator) // (2 * value.denominator)


def calculate_tbs(n_re: int, qm: int, rate_numerator: int, layers: int = 1) -> Tuple[int, Fraction]:
    """TS 38.214 5.1.3.2, called by PUSCH clause 6.1.4.2."""
    n_info = Fraction(n_re * qm * rate_numerator * layers, 1024)
    if n_info <= 3824:
        n = max(3, floor_log2_fraction(n_info) - 6)
        n_info_prime = max(24, (2**n) * (n_info // (2**n)))
        return next(value for value in TBS_TABLE if value >= n_info_prime), n_info

    n = floor_log2_fraction(n_info - 24) - 5
    n_info_prime = max(3840, (2**n) * round_half_up((n_info - 24) / (2**n)))
    rate = Fraction(rate_numerator, 1024)
    if rate <= Fraction(1, 4):
        c = math.ceil((n_info_prime + 24) / 3816)
        tbs = 8 * c * math.ceil((n_info_prime + 24) / (8 * c)) - 24
    elif n_info_prime > 8424:
        c = math.ceil((n_info_prime + 24) / 8424)
        tbs = 8 * c * math.ceil((n_info_prime + 24) / (8 * c)) - 24
    else:
        tbs = 8 * math.ceil((n_info_prime + 24) / 8) - 24
    return tbs, n_info


def base_graph(tbs_bits: int, rate_numerator: int) -> int:
    rate = Fraction(rate_numerator, 1024)
    return 2 if (tbs_bits <= 292 or rate <= Fraction(1, 4)
                 or (tbs_bits <= 3824 and rate <= Fraction(67, 100))) else 1


def code_block_segmentation(tbs_bits: int, graph: int) -> Tuple[int, int, int]:
    """Reproduce the bound NrEesmErrorModel segmentation used before curve lookup."""
    b = tbs_bits + 24
    if graph == 1:
        kcb, kb = 8448, 22
    else:
        kcb = 3840
        kb = 10 if b >= 640 else 9 if b >= 560 else 8 if b >= 192 else 6
    if b <= kcb:
        c, b1 = 1, b
    else:
        c = math.ceil(b / (kcb - 24))
        b1 = b + 24 * c
    k1 = b1 // c
    threshold = Fraction(k1, kb) + Fraction(1, 1000)
    zc = next(value for value in LIFTING_SIZES if value > threshold)
    k = zc * (22 if graph == 1 else 10)
    return k, c, b


def parse_eesm_cbs(source: str) -> Dict[int, Dict[int, Tuple[int, ...]]]:
    """Parse nonzero CBS keys from the two Table-1 base-graph sections."""
    bg2_marker = re.search(r"\{\s*// BG TYPE 2", source)
    beta_marker = source.find("static const std::vector<double> BetaTable1")
    if not bg2_marker or beta_marker < 0:
        raise ValueError("cannot locate EESM Table 1 base-graph sections")
    bg1_start = source.find("// BG TYPE 1")
    sections = {1: source[bg1_start:bg2_marker.start()], 2: source[bg2_marker.start():beta_marker]}
    result: Dict[int, Dict[int, Tuple[int, ...]]] = {}
    for graph, section in sections.items():
        markers = list(re.finditer(r"//\s*MCS\s+(\d+)", section))
        per_mcs: Dict[int, Tuple[int, ...]] = {}
        for index, marker in enumerate(markers):
            mcs = int(marker.group(1))
            end = markers[index + 1].start() if index + 1 < len(markers) else len(section)
            keys = sorted({int(value) for value in re.findall(r"\{\s*(\d+)U\s*,", section[marker.end():end]) if int(value) > 0})
            per_mcs[mcs] = tuple(keys)
        if set(per_mcs) != set(range(29)):
            raise ValueError(f"EESM BG{graph} MCS coverage is not 0..28")
        result[graph] = per_mcs
    return result


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def mapped_cbs(keys: Sequence[int], computed: int) -> int | None:
    if not keys:
        return None
    lower = [key for key in keys if key <= computed]
    return max(lower) if lower else min(keys)


def dominated_flags(records: List[dict]) -> None:
    for record in records:
        record["structurally_dominated"] = any(
            other["mcs"] == record["mcs"]
            and other["n_symbols"] <= record["n_symbols"]
            and other["tbs_bits"] >= record["tbs_bits"]
            and (other["n_symbols"] < record["n_symbols"] or other["tbs_bits"] > record["tbs_bits"])
            for other in records if other is not record and other["technical_profile"]
        )


def run(config_path: Path, output_path: Path | None) -> dict:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    root = config_path.parents[2]
    binding = config["eesm_binding"]
    source_root = root / binding["source_root"]
    fingerprint_checks = {}
    for relative, expected in binding["files"].items():
        actual = sha256(source_root / relative)
        fingerprint_checks[relative] = {"expected": expected.lower(), "actual": actual, "passed": actual == expected.lower()}
    if not all(item["passed"] for item in fingerprint_checks.values()):
        raise ValueError("bound 5G-LENA source fingerprint mismatch")

    source = (source_root / "model/nr-eesm-t1.cc").read_text(encoding="utf-8")
    curves = parse_eesm_cbs(source)
    fixed = config["fixed_inputs"]
    records: List[dict] = []
    for shape in fixed["time_frequency_shapes"]:
        n_prb, n_symbols = shape["n_prb"], shape["n_symbols"]
        if n_prb * n_symbols != fixed["gross_prb_symbols_per_tb"]:
            raise ValueError("candidate violates fixed gross PRB-symbol ledger")
        n_re_prime = 12 * n_symbols - fixed["dmrs_re_per_prb"] - fixed["other_overhead_re_per_prb"]
        n_re = min(156, n_re_prime) * n_prb
        for mcs in fixed["mcs_indices"]:
            qm, rate_num = MCS_TABLE_1[mcs]
            tbs, n_info = calculate_tbs(n_re, qm, rate_num, fixed["layers"])
            graph = base_graph(tbs, rate_num)
            cbs, blocks, b = code_block_segmentation(tbs, graph)
            keys = curves[graph][mcs]
            mapped = mapped_cbs(keys, cbs)
            covered = mapped is not None
            payload_fits = tbs >= 8 * fixed["payload_bytes"]
            records.append({
                "profile_id": f"p{n_prb}s{n_symbols}m{mcs}",
                "mcs": mcs,
                "qm": qm,
                "code_rate_x1024": rate_num,
                "n_prb": n_prb,
                "n_symbols": n_symbols,
                "gross_prb_symbols": n_prb * n_symbols,
                "n_re_prime_per_prb": n_re_prime,
                "n_re": n_re,
                "n_info_fraction": f"{n_info.numerator}/{n_info.denominator}",
                "tbs_bits": tbs,
                "payload_fits": payload_fits,
                "base_graph": graph,
                "b_after_tb_crc_bits": b,
                "code_blocks": blocks,
                "computed_cbs_bits": cbs,
                "eesm_curve_count": len(keys),
                "mapped_cbs_bits": mapped,
                "exact_cbs_curve": mapped == cbs,
                "cbs_mapping_gap_bits": None if mapped is None else cbs - mapped,
                "technical_profile": payload_fits and covered,
            })
    dominated_flags(records)
    technical = [record for record in records if record["technical_profile"]]
    non_dominated = [record for record in technical if not record["structurally_dominated"]]
    surviving_shapes = sorted({(record["n_prb"], record["n_symbols"]) for record in non_dominated})
    exact_matches = sum(record["exact_cbs_curve"] for record in technical)
    result = {
        "schema": "jf-r20-channel-aware-profile-compatibility-v1",
        "decision": ("PASS_TARGET_BLIND_PROFILE_COMPATIBILITY__SRS_AGING_STILL_BLOCKS_E1"
                     if len(technical) >= 2 and len(surviving_shapes) >= 2
                     else "STOP_E0S_INSUFFICIENT_COMPATIBLE_PROFILE_SET"),
        "scientific_scope": "technical compatibility only; no channel, business, adaptive, VQ, learning or RL value",
        "source_binding": {
            "repository": binding["repository"],
            "branch": binding["branch"],
            "commit": binding["commit"],
            "fingerprints": fingerprint_checks,
            "important_separation": "TS 38.214 exact discrete TBS is computed here; 5G-LENA AMC CalculateTbSize is not used",
        },
        "counts": {
            "raw_profiles": len(records),
            "payload_and_eesm_compatible": len(technical),
            "structurally_non_dominated": len(non_dominated),
            "surviving_shapes": [list(shape) for shape in surviving_shapes],
            "exact_cbs_curve_matches": exact_matches,
            "documented_cbs_mappings": len(technical) - exact_matches,
        },
        "invariants": {
            "gross_prb_symbols": fixed["gross_prb_symbols_per_tb"],
            "payload_bits": 8 * fixed["payload_bytes"],
            "business_replays": 0,
            "training_updates": 0,
            "evaluation_or_confirmation_accesses": 0,
        },
        "profiles": records,
    }
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("r20_6g_tsn/configs/jf_r20_channel_aware_profile_compatibility_v1.json"))
    parser.add_argument("--output", type=Path, default=Path("r20_6g_tsn/artifacts/jf_r20_channel_aware_profile_compatibility_v1/results.json"))
    args = parser.parse_args()
    result = run(args.config.resolve(), args.output.resolve())
    print(json.dumps({"decision": result["decision"], "counts": result["counts"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
