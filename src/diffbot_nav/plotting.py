"""Figures for the evaluation results and the learning curve."""
from __future__ import annotations

import csv
import glob
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def plot_comparison(summ, path):
    """Outcome breakdown per controller and success rate by obstacle count.

    ``summ`` maps controller name to a summary dict (see ``evaluation.summarize``).
    """
    names = list(summ.keys())
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    cats = ["success_rate", "collision_rate", "timeout_rate"]
    labels = ["Goal reached", "Collision", "Timeout"]
    colors = ["#2a9d8f", "#e76f51", "#8d99ae"]
    x = np.arange(len(names))
    bottom = np.zeros(len(names))
    for c, lab, col in zip(cats, labels, colors):
        vals = np.array([summ[nm][c] for nm in names]) * 100
        axes[0].bar(x, vals, bottom=bottom, color=col, label=lab, width=0.55)
        for i, v in enumerate(vals):
            if v >= 6:
                axes[0].text(x[i], bottom[i] + v / 2, f"{v:.1f}%", ha="center", va="center", color="white",
                             fontsize=11, fontweight="bold")
        bottom += vals
    axes[0].set_xticks(x, names)
    axes[0].set_ylabel("Share of episodes [%]")
    axes[0].set_title("Outcome of 300 episodes")
    axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3, frameon=False)
    axes[0].set_ylim(0, 100)

    bins = list(next(iter(summ.values()))["success_by_obstacles"].keys())
    w = 0.38
    for i, nm in enumerate(names):
        vals = [summ[nm]["success_by_obstacles"].get(b, 0) * 100 for b in bins]
        axes[1].bar(np.arange(len(bins)) + (i - 0.5) * w, vals, width=w, label=nm,
                    color=["#8d99ae", "#2a9d8f"][i % 2])
    axes[1].set_xticks(np.arange(len(bins)), bins)
    axes[1].set_xlabel("Number of obstacles")
    axes[1].set_ylabel("Success rate [%]")
    axes[1].set_title("Success rate by obstacle count")
    axes[1].set_ylim(0, 100)
    axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, frameon=False)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_learning_curve(path, monitor_dir="logs/train_monitor", window=300):
    """Plot success rate and return against environment steps from the Monitor CSVs of a training run."""
    files = glob.glob(os.path.join(monitor_dir, "*.monitor.csv"))
    if not files:
        return False
    eps = []
    for f in files:
        with open(f) as fh:
            fh.readline()
            for row in csv.DictReader(fh):
                eps.append((float(row["t"]), float(row["r"]), int(row["l"]),
                            row.get("is_success", "False") == "True"))
    eps.sort()
    steps = np.cumsum([e[2] for e in eps])
    rew = np.array([e[1] for e in eps])
    suc = np.array([e[3] for e in eps], dtype=float)
    k = min(window, max(len(eps) // 10, 1))
    ma = lambda a: np.convolve(a, np.ones(k) / k, mode="valid")  # noqa: E731
    fig, ax1 = plt.subplots(figsize=(8, 4))
    ax1.plot(steps[k - 1:] / 1e6, ma(suc) * 100, color="#2a9d8f", label="Success rate (moving average)")
    ax1.set_xlabel("Environment steps [millions]")
    ax1.set_ylabel("Success rate [%]", color="#2a9d8f")
    ax1.set_ylim(0, 100)
    ax2 = ax1.twinx()
    ax2.plot(steps[k - 1:] / 1e6, ma(rew), color="#264653", alpha=0.6, label="Episode return")
    ax2.set_ylabel("Episode return (moving average)", color="#264653")
    ax1.set_title("PPO learning curve")
    ax1.spines[["top"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return True
