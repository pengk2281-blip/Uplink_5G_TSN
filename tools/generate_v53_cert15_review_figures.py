"""Generate the v5.3 CERT15 review figure pack from frozen evidence only.

This script reads summary/panel JSON; it never executes training or CERT15.
Run from the repository root:
    python tools/generate_v53_cert15_review_figures.py
"""

from __future__ import annotations

import csv
import json
import pathlib
import statistics
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
CERT = ROOT / "r20_6g_tsn" / "artifacts" / "v5_3_cert15_final_20261201"
OUT = ROOT / "docs" / "figures_v53_cert15"

INK = "#1f2937"
RED = "#c62828"
BLUE = "#1f5f99"
ORANGE = "#e07b00"
GREEN = "#2e7d32"
GREY = "#777777"
LIGHT = "#d9d9d9"


def load_json(name: str) -> dict[str, Any]:
    return json.loads((CERT / name).read_text(encoding="utf-8"))


def seed_mean(episodes: dict[str, list[dict[str, Any]]], field: str) -> list[float]:
    return [statistics.mean(e[field] for e in eps) for eps in episodes.values()]


def mean_of_seed_means(episodes: dict[str, list[dict[str, Any]]], field: str) -> float:
    return statistics.mean(seed_mean(episodes, field))


def pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value * 100:.2f}"


def value_or_na(value: float | None) -> str:
    return "n/a" if value is None else f"{value * 100:.2f}"


summary = load_json("summary_v53_cert.json")
panel1 = load_json("v53_panel1_main_ablations_cert.json")
panel3 = load_json("v53_panel3_nonbler_tscai_cert.json")

ARM = "Asym_v5_r5"
RAW_ARM = "Asym_v5_Raw"
STRESS_KEYS = [
    "imp_high_bler_20pct",
    "phy_olla_inspired_shock",
    "ns_bler_recover_28pct_10s",
]

main = summary["ind_agg"][ARM]
raw = summary["raw_agg"][RAW_ARM]
main_ci = summary["main_ci"][ARM]
cf = summary["cf_agg"][ARM]
bler = summary["sh_agg"]["imp_high_bler_20pct"][ARM]["all_slas_met_frac_mean"]
olla = summary["sh_agg"]["phy_olla_inspired_shock"][ARM]["all_slas_met_frac_mean"]
tscai415 = summary["nb_agg"]["nonbler_periodic_tscai_drift"][ARM]["met"]
tscai6 = summary["sw_agg"]["tscai_pos_6ms"][ARM]["met"]

OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": INK,
        "axes.linewidth": 0.8,
    }
)


def save(fig: plt.Figure, name: str) -> None:
    fig.savefig(OUT / name, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", OUT / name)


# Figure 1: primary arm outcomes and boundaries.
fig, ax = plt.subplots(figsize=(10.4, 4.6))
labels = [
    "Nominal\nSLA",
    "AET",
    "W-UE",
    "3-Stress",
    "Raw\nSLA",
    "OLLA",
    "BLER20",
    "TSCAI\n+6ms",
]
values = [
    main["all_slas_met_frac_mean"] * 100,
    main["async_event_rate_mean"] * 100,
    main["async_worst_ue_mean"] * 100,
    main_ci["stress3_ci"]["mean"] * 100,
    raw["all_slas_met_frac"] * 100,
    olla * 100,
    bler * 100,
    tscai6 * 100,
]
fail = [False, False, False, False, False, False, True, True]
colors = [RED if f else BLUE for f in fail]
bars = ax.bar(range(len(labels)), values, color=colors, width=0.68, zorder=3)
for i, (bar, value) in enumerate(zip(bars, values)):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        value + 1.8,
        f"{value:.2f}%",
        ha="center",
        va="bottom",
        fontsize=9,
        color=RED if fail[i] else INK,
        fontweight="bold",
    )
ax.scatter([6], [85], marker="_", s=260, color=RED, linewidths=2.2, zorder=5)
ax.scatter([7], [90], marker="_", s=260, color=RED, linewidths=2.2, zorder=5)
ax.set_xticks(range(len(labels)), labels)
ax.set_ylim(0, 114)
ax.set_ylabel("All-SLA-met / AET / W-UE (%)")
ax.set_title(
    "CERT15 primary arm Asym_v5_r5: 16/18 sub-gates pass, 2 boundary failures",
    loc="left",
    fontweight="bold",
    pad=12,
)
ax.grid(axis="y", color=LIGHT, linewidth=0.8, zorder=0)
fig.text(
    0.01,
    0.01,
    "Frozen CERT15 [2704..2767], 10 seeds x 64 episodes; no cache reuse. "
    "Red bars are the two gate failures: BLER20 (85%) and TSCAI +6ms (90%).",
    fontsize=8.2,
    color=GREY,
)
fig.subplots_adjust(bottom=0.20)
save(fig, "fig1_main_arm_outcomes.png")

# Figure 2: AET vs 3-Stress Pareto view.
arms = list(summary["ind_agg"])
points = []
for arm in arms:
    aet = summary["ind_agg"][arm]["async_event_rate_mean"] * 100
    stress = summary["main_ci"][arm]["stress3_ci"]["mean"] * 100
    points.append((aet, stress, arm))

frontier = []
best_stress = -1.0
for aet, stress, arm in sorted(points, key=lambda p: (-p[0], -p[1])):
    if stress >= best_stress - 1e-9:
        frontier.append((aet, stress, arm))
        best_stress = max(best_stress, stress)
frontier = sorted(frontier, key=lambda p: p[0])

fig, ax = plt.subplots(figsize=(7.6, 5.4))
for aet, stress, arm in points:
    is_key = arm in {"Asym_v5_r5", "RD_v5_r5", "Asym_v5_r3", "V46_VQ_v5_r5", "UnifBack3_v5_r5"}
    ax.scatter(
        aet,
        stress,
        s=78 if is_key else 34,
        color=GREY if not is_key else BLUE,
        alpha=0.72 if not is_key else 0.95,
        edgecolor="white" if not is_key else INK,
        linewidth=0.6 if not is_key else 1.0,
        zorder=3,
    )

if frontier:
    ax.plot(
        [p[0] for p in frontier],
        [p[1] for p in frontier],
        color=ORANGE,
        linewidth=1.8,
        marker="o",
        markersize=4,
        label="Pareto frontier",
        zorder=2,
    )

key_offsets = {
    "Asym_v5_r5": (-62, -22),
    "RD_v5_r5": (14, 10),
    "Asym_v5_r3": (10, -14),
    "V46_VQ_v5_r5": (18, 7),
    "UnifBack3_v5_r5": (-48, 16),
}
for aet, stress, arm in points:
    if arm in key_offsets:
        color = RED if arm == "Asym_v5_r5" else INK
        ax.annotate(
            arm.replace("_v5_r5", "").replace("_v5_r3", " (r3)"),
            (aet, stress),
            xytext=key_offsets[arm],
            textcoords="offset points",
            fontsize=8.5,
            color=color,
            fontweight="bold" if arm == "Asym_v5_r5" else "normal",
            arrowprops=dict(arrowstyle="-", color=color, linewidth=0.7),
        )

ax.set_xlim(50, 80)
ax.set_ylim(72, 96)
ax.set_xlabel("In-distribution AET (%)")
ax.set_ylabel("3-Stress all-SLA-met (%)")
ax.set_title("CERT15 AET vs 3-Stress: Asym is not Pareto-dominant", loc="left", fontweight="bold")
ax.grid(color=LIGHT, linewidth=0.8)
ax.legend(loc="lower right", fontsize=8, frameon=False)
fig.text(
    0.01,
    0.01,
    "V46_VQ is on the frontier and slightly dominates Asym on both axes\n"
    "(AET 72.75 vs 72.72; 3-Stress 91.20 vs 90.89). RD is better on 3-Stress/Raw/CF.",
    fontsize=7.8,
    color=RED,
    va="bottom",
)
fig.subplots_adjust(bottom=0.20)
save(fig, "fig2_pareto_aet_stress3.png")

# Figure 3: same-PID VQ ablation with 95% CI and Holm status.
ablation = summary["tests"]["component_ablations"]
small = [
    ("AET", "Abl_SamePID_VQ_AET_Asym_vs_AsymNoVQ"),
    ("W-UE", "Abl_SamePID_VQ_WUE_Asym_vs_AsymNoVQ"),
    ("3-Stress", "Abl_SamePID_VQ_Stress3_Asym_vs_AsymNoVQ"),
]
large = [
    ("Raw SLA", "Abl_SamePID_VQ_RawMet_Asym_vs_AsymNoVQ"),
    ("OLLA", "Abl_SamePID_VQ_PHYOLLA_Asym_vs_AsymNoVQ"),
]


def draw_ablation(ax, rows, xlim, title):
    names = [r[0] for r in rows]
    means = [ablation[r[1]]["mean_diff"] * 100 for r in rows]
    lows = [ablation[r[1]]["ci95_low"] * 100 for r in rows]
    highs = [ablation[r[1]]["ci95_high"] * 100 for r in rows]
    sig = [bool(ablation[r[1]]["sig_holm_005"]) for r in rows]
    err = [
        [m - lo for m, lo in zip(means, lows)],
        [hi - m for hi, m in zip(highs, means)],
    ]
    colors = [GREEN if s else RED for s in sig]
    y = np.arange(len(rows))
    ax.barh(y, means, color=colors, height=0.55, zorder=3)
    ax.errorbar(means, y, xerr=err, fmt="none", ecolor=INK, elinewidth=1.0, capsize=3, zorder=4)
    for i, (m, s, row) in enumerate(zip(means, sig, rows)):
        p = (
            ablation[row[1]]["p_holm_str"]
            .replace("= <", "<")
            .replace("=< ", "<")
            .replace("< ", "<")
        )
        ax.text(
            max(m + 0.8, 0.8),
            i + 0.16,
            f"{m:+.2f} pp; Holm p={p}" + ("" if s else "  (n.s.)"),
            va="bottom",
            fontsize=8.1,
            color=GREEN if s else RED,
        )
    ax.set_yticks(y, names)
    ax.axvline(0, color=INK, linewidth=0.8)
    ax.set_xlim(*xlim)
    ax.set_xlabel("Change vs same-PID Asym_NoVQ (percentage points)")
    ax.set_title(title, loc="left", fontweight="bold")
    ax.grid(axis="x", color=LIGHT, linewidth=0.8, zorder=0)


fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.3), gridspec_kw={"width_ratios": [1.28, 1]})
draw_ablation(ax1, small, (-5, 14), "Same-PID VQ: small/medium axes")
draw_ablation(ax2, large, (0, 75), "Same-PID VQ: large recovery axes")
fig.suptitle(
    "VQ ablation: pressure robustness is significant; AET and W-UE are not",
    x=0.01,
    ha="left",
    fontsize=12,
    fontweight="bold",
)
fig.text(
    0.01,
    0.005,
    "Green = Holm-significant at 0.05; red = not significant. AET +1.91 pp and W-UE +1.32 pp have Holm p=0.097.",
    fontsize=8.2,
    color=GREY,
)
fig.subplots_adjust(bottom=0.26)
save(fig, "fig3_vq_ablation_ci.png")

def short_arm(name: str) -> str:
    return (
        name.replace("_v5_r5", "")
        .replace("_v5_Raw", "")
        .replace("_v5_r3", " (r3)")
        .replace("_v5_", "_")
        .replace("_v52_Tuned", " v52")
    )


# Figure 4: BLER20 and TSCAI failure boundaries.
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.2), gridspec_kw={"width_ratios": [1.15, 1]})
bler_rows = sorted(
    [
        (arm, summary["sh_agg"]["imp_high_bler_20pct"][arm]["all_slas_met_frac_mean"] * 100)
        for arm in summary["ind_agg"]
    ],
    key=lambda x: x[1],
)
names = [short_arm(r[0]) for r in bler_rows]
vals = [r[1] for r in bler_rows]
colors = [RED if r[0] == ARM else BLUE for r in bler_rows]
y = np.arange(len(bler_rows))
ax1.barh(y, vals, color=colors, height=0.65, zorder=3)
ax1.axvline(85, color=RED, linestyle="--", linewidth=1.2)
ax1.text(85.2, len(bler_rows) - 0.2, "gate 85%", color=RED, fontsize=8)
ax1.set_yticks(y, names, fontsize=7.2)
ax1.set_xlim(70, 88)
ax1.set_xlabel("BLER20 all-SLA-met (%)")
ax1.set_title("BLER20: all 19 arms miss the 85% gate", loc="left", fontweight="bold")
ax1.grid(axis="x", color=LIGHT, linewidth=0.8, zorder=0)
ax1.text(
    0.01,
    0.02,
    "Best arm: VQDPP_v5 = 82.81%; Asym = 82.34%.",
    transform=ax1.transAxes,
    fontsize=8,
    color=RED,
)

selected = ["Asym_v5_r5", "Asym_v5_NoTrack_r5", "LinearIdx_v5_r5", "VQDPP_v52_Tuned", "VQDPP_v5_r5", "CG_Type1_PF"]
short = [short_arm(s) for s in selected]
plus415 = [summary["nb_agg"]["nonbler_periodic_tscai_drift"][a]["met"] * 100 for a in selected]
plus6 = [summary["sw_agg"]["tscai_pos_6ms"][a]["met"] * 100 for a in selected]
x = np.arange(len(selected))
w = 0.36
ax2.bar(x - w / 2, plus415, width=w, color=BLUE, label="TSCAI +4.15ms", zorder=3)
ax2.bar(x + w / 2, plus6, width=w, color=ORANGE, label="TSCAI +6ms", zorder=3)
ax2.axhline(90, color=RED, linestyle="--", linewidth=1.2)
ax2.text(len(selected) - 0.5, 90.5, "gate 90%", color=RED, fontsize=8)
ax2.set_xticks(x, short, rotation=22, ha="right")
ax2.set_ylim(0, 108)
ax2.set_ylabel("All-SLA-met (%)")
ax2.set_title("TSCAI: +4.15ms holds; +6ms misses by 1/160", loc="left", fontweight="bold")
ax2.grid(axis="y", color=LIGHT, linewidth=0.8, zorder=0)
ax2.legend(fontsize=8, frameon=False, loc="lower left")
for i, (v4, v6) in enumerate(zip(plus415, plus6)):
    if selected[i] == ARM:
        ax2.text(i - w / 2, v4 + 1.5, f"{v4:.2f}", ha="center", fontsize=7.5, color=RED, fontweight="bold")
        ax2.text(i + w / 2, v6 + 1.5, f"{v6:.2f}", ha="center", fontsize=7.5, color=RED, fontweight="bold")
fig.suptitle(
    "CERT15 failure boundaries are design/statistical boundaries, not a hidden full pass",
    x=0.01,
    ha="left",
    fontsize=12,
    fontweight="bold",
)
fig.text(
    0.01,
    0.01,
    "Asym TSCAI +6ms = 89.38% (143/160 rollouts); BLER20 = 82.34% (threshold 85%).",
    fontsize=8.2,
    color=GREY,
)
save(fig, "fig4_failure_boundaries.png")

# Figure 5: CF override audit.
cf_rows = sorted(
    [(arm, d["cbf_true_override_frac"] * 100, d["cbf_true_override_frac_ci95"]) for arm, d in summary["cf_agg"].items()],
    key=lambda x: x[1],
)
names = [r[0].replace("_v5_r5", "") for r in cf_rows]
vals = [r[1] for r in cf_rows]
lows = [r[2][0] * 100 for r in cf_rows]
highs = [r[2][1] * 100 for r in cf_rows]
err = [[v - lo for v, lo in zip(vals, lows)], [hi - v for hi, v in zip(highs, vals)]]
colors = [RED if r[0] == ARM else (GREEN if r[0] == "Asym_NoVQ_SamePID_v5_r5" else BLUE) for r in cf_rows]
fig, ax = plt.subplots(figsize=(9.4, 4.6))
y = np.arange(len(cf_rows))
ax.barh(y, vals, color=colors, height=0.6, zorder=3)
ax.errorbar(vals, y, xerr=err, fmt="none", ecolor=INK, elinewidth=1.0, capsize=3, zorder=4)
ax.set_yticks(y, names, fontsize=8)
ax.set_xlim(0, 100)
ax.set_xlabel("Batch CF true-override fraction (%)")
ax.set_title("CF audit: Asym 57.07% vs NoVQ 11.09%; V46_VQ 54.73% (p=0.896)", loc="left", fontweight="bold")
ax.grid(axis="x", color=LIGHT, linewidth=0.8, zorder=0)
for i, row in enumerate(cf_rows):
    if row[0] in {ARM, "Asym_NoVQ_SamePID_v5_r5", "V46_VQ_v5_r5"}:
        ax.text(row[1] + 1.5, i, f"{row[1]:.2f}%", va="center", fontsize=8.5, fontweight="bold")
save(fig, "fig5_cf_override.png")

# Table 1: arm-level headline table.
raw_map = {
    "Asym_v5_r5": "Asym_v5_Raw",
    "RD_v5_r5": "RD_v5_Raw",
    "Shield_v5_r5": "Shield_v5_Raw",
    "Asym_NoVQ_SamePID_v5_r5": "Asym_NoVQ_SamePID_v5_Raw",
    "V46_VQ_v5_r5": "V46_VQ_v5_Raw",
    "V46_NoVQ_AggPID_v5_r5": "V46_NoVQ_AggPID_v5_Raw",
    "Naive_Matched_v5_r5": "Naive_Matched_v5_Raw",
    "UnifBack3_v5_r5": "UnifBack3_v5_Raw",
}
rows = []
for arm in summary["ind_agg"]:
    ind = summary["ind_agg"][arm]
    raw_arm = raw_map.get(arm)
    rows.append(
        {
            "Arm": arm,
            "Nominal SLA %": value_or_na(ind["all_slas_met_frac_mean"]),
            "AET %": value_or_na(ind["async_event_rate_mean"]),
            "W-UE %": value_or_na(ind["async_worst_ue_mean"]),
            "3-Stress %": value_or_na(summary["main_ci"][arm]["stress3_ci"]["mean"]),
            "Raw SLA %": value_or_na(summary["raw_agg"][raw_arm]["all_slas_met_frac"]) if raw_arm else "n/a",
            "OLLA %": value_or_na(summary["sh_agg"]["phy_olla_inspired_shock"][arm]["all_slas_met_frac_mean"]),
            "BLER20 %": value_or_na(summary["sh_agg"]["imp_high_bler_20pct"][arm]["all_slas_met_frac_mean"]),
            "TSCAI +4.15ms %": value_or_na(summary["nb_agg"]["nonbler_periodic_tscai_drift"][arm]["met"]) if arm in summary["nb_agg"]["nonbler_periodic_tscai_drift"] else "n/a",
            "TSCAI +6ms %": value_or_na(summary["sw_agg"]["tscai_pos_6ms"][arm]["met"]) if arm in summary["sw_agg"]["tscai_pos_6ms"] else "n/a",
            "CF override %": value_or_na(summary["cf_agg"][arm]["cbf_true_override_frac"]) if arm in summary["cf_agg"] else "n/a",
        }
    )

csv_path = OUT / "table1_main_arms.csv"
with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)
print("wrote", csv_path)

md_path = OUT / "table1_main_arms.md"
header = list(rows[0].keys())
lines = [
    "# CERT15 arm-level headline table",
    "",
    "Source: `summary_v53_cert.json`; raw/panel values are frozen. `ALL_4_COHERENT_GATES_PASS=False`; `Core=False (4/5)`, `TSCAI=False (4/5)`. `n/a` means that arm was not run in that panel.",
    "",
    "| " + " | ".join(header) + " |",
    "|" + "|".join(["---"] + ["---:"] * (len(header) - 1)) + "|",
]
for row in rows:
    lines.append("| " + " | ".join(str(row[h]) for h in header) + " |")
md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
print("wrote", md_path)
