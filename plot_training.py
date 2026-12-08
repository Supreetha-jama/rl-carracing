# Plots training results from one or more run folders (PPO or DQN).
# Usage: python plot_training.py runs/ppo_run1
#        python plot_training.py runs/dqn_run1 runs/dqn_tuned   (also saves a comparison)
import csv
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BLUE, ORANGE, GRAY, GREEN = "#2a6fdb", "#e07b39", "#9aa0a6", "#3a9d5d"
ACTION_COLORS = [GRAY, BLUE, "#7fa7ef", GREEN, ORANGE]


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
    name = os.path.basename(os.path.normpath(run_dir))

    fig, ax = plt.subplots(figsize=(8, 4.5))
    return_plot(ax, ep)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "episode_return.png"), dpi=160)
    plt.close(fig)

    if "epsilon" in up:
        dqn_diagnostics(ep, up, x, name, out)
        return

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

    fig.suptitle(f"PPO on CarRacing: {name}", fontsize=13)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "ppo_diagnostics.png"), dpi=140)
    plt.close(fig)
    print(f"saved plots to {out}")


def dqn_diagnostics(ep, up, x, name, out):
    fig, axs = plt.subplots(2, 3, figsize=(15, 8))
    return_plot(axs[0, 0], ep)

    axs[0, 1].plot(x, up["loss"], color=BLUE)
    style(axs[0, 1], "TD loss (Huber)")

    axs[0, 2].plot(x, up["q_mean"], color=BLUE)
    style(axs[0, 2], "Average predicted Q value")

    axs[1, 0].plot(x, up["epsilon"], color=BLUE)
    style(axs[1, 0], "Exploration rate (epsilon)")

    cols = [c for c in up if c.startswith("act_")]
    axs[1, 1].stackplot(x, *[up[c] for c in cols], labels=[c[4:] for c in cols],
                        colors=ACTION_COLORS[:len(cols)], alpha=0.9)
    axs[1, 1].set_ylim(0, 1)
    axs[1, 1].legend(fontsize=8, frameon=False, loc="upper right")
    style(axs[1, 1], "Policy: share of each action chosen", ylabel="fraction")

    axs[1, 2].plot(ep["global_step"], rolling(ep["episode_frames"], 50), color=BLUE)
    style(axs[1, 2], "Episode length, rolling mean (frames)")

    fig.suptitle(f"DQN on CarRacing: {name}", fontsize=13)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "dqn_diagnostics.png"), dpi=140)
    plt.close(fig)
    print(f"saved plots to {out}")


def compare(run_dirs):
    colors = [BLUE, ORANGE, GREEN, GRAY]
    fig, axs = plt.subplots(1, 3, figsize=(16, 4.5))
    for i, d in enumerate(run_dirs):
        ep = load(os.path.join(d, "episodes.csv"))
        up = load(os.path.join(d, "updates.csv"))
        name = os.path.basename(os.path.normpath(d))
        c = colors[i % len(colors)]
        axs[0].plot(ep["global_step"], rolling(ep["episode_return"], 50), color=c, lw=2, label=name)
        loss = up["loss"] if "loss" in up else up["value_loss"]
        axs[1].plot(up["global_step"], loss, color=c, label=name)
        if "q_mean" in up:
            axs[2].plot(up["global_step"], up["q_mean"], color=c, label=name)
    axs[0].axhline(900, color=GRAY, ls="--", lw=1, label="solved (900)")
    style(axs[0], "Episode return, 50 episode rolling mean", ylabel="score")
    style(axs[1], "Loss")
    style(axs[2], "Average predicted Q value")
    for ax in axs:
        ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    path = os.path.join(os.path.dirname(os.path.normpath(run_dirs[0])), "comparison.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"saved comparison to {path}")


if __name__ == "__main__":
    dirs = sys.argv[1:] or ["runs/latest"]
    for d in dirs:
        main(d)
    if len(dirs) > 1:
        compare(dirs)
