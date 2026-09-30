"""Re-plot Fig.11/12 from existing training curves in paper_figures_results.pkl.

Uses the Round 3 plot fix (no /num_subframes normalization).
"""
import pickle
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.style.use("seaborn-v0_8-paper")
matplotlib.rcParams["font.sans-serif"] = ["Times New Roman", "SimHei"]
matplotlib.rcParams["axes.unicode_minus"] = False
matplotlib.rcParams["font.size"] = 12


def _average_reward_curve(values, window: int = 7):
    rewards = np.asarray(values, dtype=float)
    if len(rewards) <= 1 or window <= 1:
        return rewards.tolist()
    smoothed = []
    for i in range(len(rewards)):
        lo = max(0, i - window + 1)
        smoothed.append(float(np.mean(rewards[lo:i + 1])))
    return smoothed


def _paper_reward_series(results, key):
    episodes = list(results["episodes"])
    values = _average_reward_curve(results[key])
    if not episodes:
        return [], []
    if episodes[0] != 0:
        episodes = [0] + episodes
        values = [0.0] + values
    else:
        values[0] = 0.0
    return episodes, values


def plot_fig11_12(output_dir, scenario, fig_num, curves):
    print(f"\nPlotting Fig. {fig_num}: CMA-PPO convergence, {scenario}")
    fig, ax = plt.subplots(figsize=(8, 5))
    beta = curves["beta"]
    poisson = curves["poisson"]

    x, y = _paper_reward_series(beta, "ddqn_rewards")
    ax.plot(x, y, color="#9467bd", linestyle="--", linewidth=2, label="CMA-DDQN, Beta")
    x, y = _paper_reward_series(poisson, "ddqn_rewards")
    ax.plot(x, y, color="#9467bd", linestyle="-", linewidth=2, label="CMA-DDQN, Poisson")
    x, y = _paper_reward_series(beta, "cmappo_rewards")
    ax.plot(x, y, color="#1f77b4", linestyle="--", linewidth=2, label="CMA-PPO, Beta")
    x, y = _paper_reward_series(poisson, "cmappo_rewards")
    ax.plot(x, y, color="#1f77b4", linestyle="-", linewidth=2, label="CMA-PPO, Poisson")

    ax.set_xlabel("Episode")
    ax.set_ylabel("Reward")
    ax.legend(fontsize=10, loc="best")
    ax.grid(False)
    plt.tight_layout()
    out = output_dir / f"fig{fig_num}_convergence_{scenario}.png"
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved {out}")


def main():
    d = pickle.load(open("artifacts/legacy_5g/results/paper_figures_results.pkl", "rb"))
    fig11_12 = d["fig11_12"]
    out_dir = Path("artifacts/legacy_5g/figures")
    out_dir.mkdir(exist_ok=True)
    # Fig.11 = light scenario, Fig.12 = heavy scenario
    if "light" in fig11_12:
        plot_fig11_12(out_dir, "light", 11, fig11_12["light"])
    if "heavy" in fig11_12:
        plot_fig11_12(out_dir, "heavy", 12, fig11_12["heavy"])

    # Print summary table
    print("\n=== Fig.11/12 Summary (raw N_suc counts, Eq.17) ===")
    for scen in fig11_12:
        print(f"\n[{scen}]")
        for dist in fig11_12[scen]:
            data = fig11_12[scen][dist]
            ppo = data["cmappo_rewards"]
            ddqn = data["ddqn_rewards"]
            print(f"  {dist}: PPO first/last = {ppo[0]:.0f}/{ppo[-1]:.0f} "
                  f"(delta={ppo[-1]-ppo[0]:+.0f}, {100*(ppo[-1]-ppo[0])/ppo[0]:+.1f}%)")
            print(f"  {dist}: DDQN first/last = {ddqn[0]:.0f}/{ddqn[-1]:.0f} "
                  f"(delta={ddqn[-1]-ddqn[0]:+.0f}, {100*(ddqn[-1]-ddqn[0])/ddqn[0]:+.1f}%)")
            ppo_adv = ppo[-1] - ddqn[-1]
            print(f"  {dist}: PPO advantage over DDQN at end: {ppo_adv:+.0f} "
                  f"({100*ppo_adv/ddqn[-1]:+.1f}%)")


if __name__ == "__main__":
    main()
