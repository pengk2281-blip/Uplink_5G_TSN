# plot_ceiling_response.py
"""Visualize ceiling exploration scan results as response surface heatmaps.

Usage:
    python plot_ceiling_response.py --input artifacts/legacy_5g/results/ceiling_coarse_scan.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_polling_device_heatmap(df: pd.DataFrame, output_dir: Path) -> None:
    """Heatmap: polling x device_count, color = norm_l1 (best flow_mix per cell)."""
    # Find best flow_mix per (polling, device_count) combo
    best = df.loc[df.groupby(["polling", "device_count"])["norm_l1"].idxmin()]

    pollings = sorted(best["polling"].unique())
    devices = sorted(best["device_count"].unique())

    grid = np.full((len(pollings), len(devices)), np.nan)
    for _, row in best.iterrows():
        pi = pollings.index(row["polling"])
        di = devices.index(row["device_count"])
        grid[pi, di] = row["norm_l1"]

    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(grid, aspect="auto", cmap="RdYlGn_r", origin="lower")
    ax.set_xticks(range(len(devices)))
    ax.set_xticklabels([str(d) for d in devices])
    ax.set_yticks(range(len(pollings)))
    ax.set_yticklabels([f"{p:.2f}" for p in pollings])
    ax.set_xlabel("Device Count")
    ax.set_ylabel("GB Polling CTUs")
    ax.set_title("Normalized L1 Error (best flow_mix per cell)")
    fig.colorbar(im, ax=ax, label="Normalized L1")

    # Annotate cells
    for pi in range(len(pollings)):
        for di in range(len(devices)):
            val = grid[pi, di]
            if not np.isnan(val):
                ax.text(di, pi, f"{val:.3f}", ha="center", va="center",
                        fontsize=7, color="black" if val > 0.5 else "white")

    fig.tight_layout()
    fig.savefig(output_dir / "ceiling_heatmap_polling_device.png", dpi=200)
    plt.close(fig)
    print(f"  Saved: ceiling_heatmap_polling_device.png")


def plot_scenario_sensitivity(df: pd.DataFrame, output_dir: Path) -> None:
    """Line plots: polling vs improvement% for each scenario, colored by device_count."""
    scenarios = [
        ("be_light_value", "be_light_target", "Beta Light (peak)"),
        ("be_heavy_value", "be_heavy_target", "Beta Heavy (peak)"),
        ("po_light_value", "po_light_target", "Poisson Light (overall)"),
        ("po_heavy_value", "po_heavy_target", "Poisson Heavy (overall)"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    devices = sorted(df["device_count"].unique())
    colors = plt.cm.tab10(np.linspace(0, 1, len(devices)))

    for ax, (val_col, tgt_col, title) in zip(axes.flat, scenarios):
        target = df[tgt_col].iloc[0]
        for di, dev in enumerate(devices):
            subset = df[df["device_count"] == dev]
            # Average over flow_mixes
            avg = subset.groupby("polling")[val_col].mean()
            ax.plot(avg.index, avg.values, "o-", color=colors[di],
                    label=f"dev={dev}", markersize=3)
        ax.axhline(y=target, color="red", linestyle="--", alpha=0.7, label=f"target={target:.1f}%")
        ax.axhline(y=target + 5, color="red", linestyle=":", alpha=0.3)
        ax.axhline(y=target - 5, color="red", linestyle=":", alpha=0.3)
        ax.set_xlabel("GB Polling CTUs")
        ax.set_ylabel("Improvement %")
        ax.set_title(title)
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)

    fig.suptitle("Per-Scenario Sensitivity to Polling and Device Count", fontsize=14)
    fig.tight_layout()
    fig.savefig(output_dir / "ceiling_scenario_sensitivity.png", dpi=200)
    plt.close(fig)
    print(f"  Saved: ceiling_scenario_sensitivity.png")


def plot_hit_count_heatmap(df: pd.DataFrame, output_dir: Path) -> None:
    """Heatmap: polling x device_count, color = hit_count (best flow_mix per cell)."""
    best = df.loc[df.groupby(["polling", "device_count"])["hit_count"].idxmax()]

    pollings = sorted(best["polling"].unique())
    devices = sorted(best["device_count"].unique())

    grid = np.full((len(pollings), len(devices)), np.nan)
    for _, row in best.iterrows():
        pi = pollings.index(row["polling"])
        di = devices.index(row["device_count"])
        grid[pi, di] = row["hit_count"]

    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(grid, aspect="auto", cmap="RdYlGn", origin="lower", vmin=0, vmax=4)
    ax.set_xticks(range(len(devices)))
    ax.set_xticklabels([str(d) for d in devices])
    ax.set_yticks(range(len(pollings)))
    ax.set_yticklabels([f"{p:.2f}" for p in pollings])
    ax.set_xlabel("Device Count")
    ax.set_ylabel("GB Polling CTUs")
    ax.set_title("Hit Count (scenarios within 5pp, best flow_mix per cell)")
    fig.colorbar(im, ax=ax, label="Hit Count (0-4)")

    for pi in range(len(pollings)):
        for di in range(len(devices)):
            val = grid[pi, di]
            if not np.isnan(val):
                ax.text(di, pi, f"{int(val)}", ha="center", va="center", fontsize=10, fontweight="bold")

    fig.tight_layout()
    fig.savefig(output_dir / "ceiling_heatmap_hitcount.png", dpi=200)
    plt.close(fig)
    print(f"  Saved: ceiling_heatmap_hitcount.png")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot ceiling exploration response surfaces.")
    parser.add_argument("--input", type=Path, default=Path("artifacts/legacy_5g/results/ceiling_coarse_scan.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/legacy_5g/figures"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    df = pd.read_csv(args.input)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loaded {len(df)} rows from {args.input}")
    plot_polling_device_heatmap(df, args.output_dir)
    plot_scenario_sensitivity(df, args.output_dir)
    plot_hit_count_heatmap(df, args.output_dir)
    print("Done.")


if __name__ == "__main__":
    main()
