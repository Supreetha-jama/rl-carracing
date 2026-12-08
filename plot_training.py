"""
Make training graphs from a run folder.

    python plot_training.py runs/ppo_run1

Writes into runs/ppo_run1/plots/:
  episode_return.png   score per episode + rolling mean (main "is it learning" plot)
  ppo_diagnostics.png  6 panel grid: return, value loss, policy loss,
                       approx KL + clip fraction, entropy + action std, explained variance
"""
import csv
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BLUE, ORANGE, GRAY = "#2a6fdb", "#e07b39", "#9aa0a6"


def load(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return {}
    out = {}
    for k in rows[0]:
        vals = []
        for r in rows:
            try:
                vals.append(float(r[k]))
            except (ValueError, TypeError):
                vals.append(np.nan)
        out[k] = np.array(vals)
    return out


def rolling(x, w):
    if len(x) < w:
        w = max(1, len(x))
    c = np.cumsum(np.insert(x, 0, 0.0))
    r = (c[w:] - c[:-w]) / w
    return np.concatenate([np.full(w - 1, np.nan), r])


def style(ax, title, xlabel="agent steps", ylabel=None):
    ax.set_title(title, fontsize=11, loc="left")
    ax.set_xlabel(xlabel, fontsize=9)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=9)
    ax.grid(alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=8)


def return_plot(ax, ep):
    x, y = ep["global_step"], ep["episode_return"]
    ax.scatter(x, y, s=4, color=GRAY, alpha=0.4, label="episode")
    ax.plot(x, rolling(y, 50), color=BLUE, lw=2, label="rolling mean (50 eps)")
    ax.axhline(900, color=ORANGE, ls="--", lw=1, label="solved (900)")
    ax.legend(fontsize=8, frameon=False, loc="lower right")
    style(ax, "Episode return (CarRacing score)", ylabel="score")


def main(run_dir):
    ep = load(os.path.join(run_dir, "episodes.csv"))
    up = load(os.path.join(run_dir, "updates.csv"))
    if not ep or not up:
        sys.exit("no data yet: train for a few updates first")
    out = os.path.join(run_dir, "plots")
    os.makedirs(out, exist_ok=True)
    x = up["global_step"]

    fig, ax = plt.subplots(figsize=(8, 4.5))
    return_plot(ax, ep)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "episode_return.png"), dpi=160)
    plt.close(fig)

    fig, axs = plt.subplots(2, 3, figsize=(15, 8))
    return_plot(axs[0, 0], ep)

    axs[0, 1].plot(x, up["value_loss"], color=BLUE)
    style(axs[0, 1], "Value loss (critic fit)")

    axs[0, 2].plot(x, up["policy_loss"], color=BLUE)
    style(axs[0, 2], "Policy loss (clipped surrogate)")

    a = axs[1, 0]
    a.plot(x, up["approx_kl"], color=BLUE, label="approx KL(old||new)")
    a2 = a.twinx()
    a2.plot(x, up["clipfrac"], color=ORANGE, label="clip fraction")
    a2.set_ylabel("clip fraction", fontsize=9, color=ORANGE)
    a2.tick_params(labelsize=8)
    style(a, "How far each update moves the policy", ylabel="approx KL")
    a.legend(handles=a.get_lines() + a2.get_lines(), fontsize=8, frameon=False)

    a = axs[1, 1]
    a.plot(x, up["entropy"], color=BLUE, label="entropy")
    a2 = a.twinx()
    a2.plot(x, up["action_std"], color=ORANGE, label="action std")
    a2.set_ylabel("action std", fontsize=9, color=ORANGE)
    a2.tick_params(labelsize=8)
    style(a, "Exploration (policy randomness)", ylabel="entropy")
    a.legend(handles=a.get_lines() + a2.get_lines(), fontsize=8, frameon=False)

    axs[1, 2].plot(x, up["explained_var"], color=BLUE)
    axs[1, 2].set_ylim(-1, 1.05)
    style(axs[1, 2], "Explained variance of value fn (1 = perfect)")

    fig.suptitle(f"PPO on CarRacing: {os.path.basename(os.path.normpath(run_dir))}", fontsize=13)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "ppo_diagnostics.png"), dpi=140)
    plt.close(fig)
    print(f"saved plots to {out}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "runs/latest")
