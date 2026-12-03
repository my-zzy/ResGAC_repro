#!/usr/bin/env python3
"""Plot the foot-coordinate counterfactual and recorded Stage C learning curves."""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from resgac.tasks.rewards import swing_height


def main():
    root = Path("outputs/stage_c_investigation")
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.5), layout="constrained")
    phase = torch.linspace(-torch.pi, torch.pi, 1001)[:-1]
    phases = torch.stack((phase, (phase + 2 * torch.pi) % (2 * torch.pi) - torch.pi), -1)
    reference = swing_height(phases)
    cycle = (phase + torch.pi) / (2 * torch.pi)
    ax = axes[0, 0]
    ax.plot(cycle, reference[:, 0] * 100, color="#2667ae", label="Left reference")
    ax.plot(cycle, reference[:, 1] * 100, color="#2667ae", ls="--", label="Right reference")
    ax.axhline(3.6, color="#d95f02", label="Planted ankle origin")
    ax.axhline(-0.1, color="#208451", label="Planted contact point")
    ax.set(xlabel="Gait cycle", ylabel="Height above terrain (cm)", title="Same planted foot, different measured point")
    ax.legend(fontsize=8, loc="upper center", ncol=2)
    ax = axes[0, 1]
    for height, name, color in [(0.036, "Ankle origin", "#d95f02"), (-0.001, "Contact point", "#208451")]:
        reward = 5 * torch.exp(-((height - reference) ** 2).sum(-1) / 0.008)
        ax.plot(cycle, reward, color=color, label=f"{name}: mean {reward.mean():.2f}/5")
    ax.set(
        xlabel="Gait cycle", ylabel="Swing reward rate", ylim=(0, 5.3), title="Standing reward under a moving command"
    )
    ax.legend(fontsize=9)
    for run, name, color in [
        ("fresh_joint_range", "Wider range / ankle point", "#2667ae"),
        ("joint_range_contact_point", "Wider range / contact point", "#208451"),
        ("fresh_unit_beta095", "Unit range / beta2=0.95", "#a657a8"),
    ]:
        path = root / run / "metrics.jsonl"
        if not path.exists():
            continue
        records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        x = np.array([r["stage_iteration"] for r in records])
        for ax, key in [(axes[1, 0], "moving_velocity_along_command"), (axes[1, 1], "moving_foot_airborne_fraction")]:
            y = np.array([r.get(key, np.nan) for r in records])
            ax.plot(x, y, color=color, alpha=0.25, lw=0.8)
            # Five logged samples, approximately 500 training iterations.
            if len(y) >= 5:
                ax.plot(x[4:], np.convolve(y, np.ones(5) / 5, mode="valid"), color=color, label=name)
    axes[1, 0].set(
        xlabel="Stage C iteration",
        ylabel="Velocity along command (m/s)",
        title="Stochastic training signal (not an acceptance test)",
    )
    axes[1, 1].set(
        xlabel="Stage C iteration",
        ylabel="Fraction of feet with Fz < 5 N",
        title="Training liftoff signal (can include failures)",
    )
    axes[1, 0].legend(fontsize=8)
    for ax in axes.flat:
        ax.grid(alpha=0.15)
    fig.suptitle("Stage C: foot-coordinate error and controlled retries", fontsize=15)
    fig.savefig(root / "investigation.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
