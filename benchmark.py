# Trains several RL algorithms on CarRacing at the same time, evaluates them, and plots the results.
# Usage: python benchmark.py
#        python benchmark.py --plot-only
import argparse
import csv
import json
import os
import subprocess
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from dqn_carracing import ACTION_NAMES, QNetwork
from ppo_carracing import Agent, make_env, pick_device

RUNS = {
    "ppo": ["ppo_carracing.py", "--num-envs", "8", "--threads", "4"],
    "ppo_kl": ["ppo_carracing.py", "--num-envs", "8", "--threads", "4", "--target-kl", "0.02"],
    "dqn": ["dqn_carracing.py", "--threads", "3"],
    "dqn_double": ["dqn_carracing.py", "--threads", "3", "--double", "1"],
}
COLORS = {"ppo": "#2a6fdb", "ppo_kl": "#8fb3f0", "dqn": "#e07b39", "dqn_double": "#3a9d5d"}
ACTION_COLORS = ["#9aa0a6", "#2a6fdb", "#7fa7ef", "#3a9d5d", "#e07b39"]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=150_000)
    p.add_argument("--only", nargs="+", default=list(RUNS))
    p.add_argument("--runs-dir", default="runs")
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--eval-episodes", type=int, default=10)
    p.add_argument("--plot-only", action="store_true")
    return p.parse_args()


def train_all(names, a):
    procs = {}
    for name in names:
        run_dir = os.path.join(a.runs_dir, name)
        os.makedirs(run_dir, exist_ok=True)
        cmd = [sys.executable] + RUNS[name] + ["--run-name", name, "--runs-dir", a.runs_dir,
                                               "--total-timesteps", str(a.steps),
                                               "--device", a.device, "--seed", str(a.seed)]
        log = open(os.path.join(run_dir, "log.txt"), "w")
        procs[name] = (subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT), log)
        print(f"started {name}", flush=True)

    while procs:
        time.sleep(60)
        for name in list(procs):
            proc, log = procs[name]
            with open(os.path.join(a.runs_dir, name, "log.txt")) as f:
                lines = f.read().strip().splitlines()
            print(f"[{name}] {lines[-1] if lines else 'starting'}", flush=True)
            if proc.poll() is not None:
                log.close()
                print(f"finished {name} (exit code {proc.returncode})", flush=True)
                del procs[name]


def evaluate(name, a):
    run_dir = os.path.join(a.runs_dir, name)
    path = os.path.join(run_dir, "best.pt")
    if not os.path.exists(path):
        path = os.path.join(run_dir, "latest.pt")
    if not os.path.exists(path):
        return None
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ckpt["args"]
    device = pick_device(a.device)
    is_dqn = ckpt.get("algo") == "dqn"
    env = make_env(cfg["env_id"], cfg["frame_skip"], cfg["frame_stack"], 0, continuous=not is_dqn)
    if is_dqn:
        model = QNetwork(cfg["frame_stack"], env.action_space.n, bool(cfg["dueling"]))
    else:
        model = Agent(cfg["frame_stack"], env.action_space.shape[0])
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()

    scores = []
    for i in range(a.eval_episodes):
        obs, _ = env.reset(seed=1000 + i)
        done = False
        while not done:
            x = torch.as_tensor(obs, device=device).unsqueeze(0)
            with torch.no_grad():
                if is_dqn:
                    act = int(model(x).argmax(dim=1).item())
                else:
                    act = np.clip(model.act_deterministic(x)[0].cpu().numpy(),
                                  env.action_space.low, env.action_space.high)
            obs, _, term, trunc, info = env.step(act)
            done = term or trunc
        scores.append(float(info["episode"]["r"]))
    env.close()
    result = {"mean": float(np.mean(scores)), "std": float(np.std(scores)), "scores": scores}
    with open(os.path.join(run_dir, "eval.json"), "w") as f:
        json.dump(result, f, indent=2)
    print(f"eval {name}: {result['mean']:.1f} +/- {result['std']:.1f}", flush=True)
    return result


def load_csv(path):
    if not os.path.exists(path):
        return {}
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


def rolling(x, w=50):
    w = max(1, min(w, len(x)))
    c = np.cumsum(np.insert(x, 0, 0.0))
    return np.concatenate([np.full(w - 1, np.nan), (c[w:] - c[:-w]) / w])


def style(ax, title, ylabel=None):
    ax.set_title(title, fontsize=11, loc="left")
    ax.set_xlabel("agent steps", fontsize=9)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=9)
    ax.grid(alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=8)


def plot_all(names, a):
    out = os.path.join(a.runs_dir, "benchmark")
    os.makedirs(out, exist_ok=True)
    data = {n: (load_csv(os.path.join(a.runs_dir, n, "episodes.csv")),
                load_csv(os.path.join(a.runs_dir, n, "updates.csv"))) for n in names}
    names = [n for n in names if data[n][0] and data[n][1]]
    if not names:
        print("no results to plot yet")
        return

    # rewards
    fig, ax = plt.subplots(figsize=(9, 5))
    for n in names:
        ep = data[n][0]
        ax.plot(ep["global_step"], rolling(ep["episode_return"]), color=COLORS.get(n, "#555555"), lw=2, label=n)
    ax.axhline(900, color="#666666", ls="--", lw=1, label="solved (900)")
    ax.legend(frameon=False, fontsize=9)
    style(ax, "Episode return, 50 episode rolling average", "score")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "rewards.png"), dpi=150)
    plt.close(fig)

    # loss
    fig, axs = plt.subplots(1, len(names), figsize=(5 * len(names), 4), squeeze=False)
    for ax, n in zip(axs[0], names):
        up = data[n][1]
        if "value_loss" in up:
            ax.plot(up["global_step"], up["value_loss"], color=COLORS.get(n, "#555555"), label="value loss")
            ax.plot(up["global_step"], up["policy_loss"], color="#9aa0a6", label="policy loss")
            ax.legend(frameon=False, fontsize=8)
        else:
            ax.plot(up["global_step"], up["loss"], color=COLORS.get(n, "#555555"))
        style(ax, f"{n}: loss")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "loss.png"), dpi=150)
    plt.close(fig)

    # policies
    fig, axs = plt.subplots(1, len(names), figsize=(5 * len(names), 4), squeeze=False)
    for ax, n in zip(axs[0], names):
        up = data[n][1]
        if "action_std" in up:
            ax.plot(up["global_step"], up["action_std"], color=COLORS.get(n, "#555555"))
            style(ax, f"{n}: action std (exploration)")
        else:
            cols = [c for c in up if c.startswith("act_")]
            ax.stackplot(up["global_step"], *[up[c] for c in cols],
                         labels=[c[4:] for c in cols], colors=ACTION_COLORS[:len(cols)], alpha=0.9)
            ax.set_ylim(0, 1)
            ax.legend(frameon=False, fontsize=7, loc="upper right")
            style(ax, f"{n}: action choices", "fraction")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "policies.png"), dpi=150)
    plt.close(fig)

    # summary
    rows = []
    for n in names:
        ep = data[n][0]
        r = rolling(ep["episode_return"], 20)
        ev_path = os.path.join(a.runs_dir, n, "eval.json")
        ev = json.load(open(ev_path)) if os.path.exists(ev_path) else None
        rows.append([n, float(np.nanmax(r)), float(r[-1]),
                     ev["mean"] if ev else np.nan, ev["std"] if ev else np.nan])
    with open(os.path.join(out, "summary.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run", "best_train_avg20", "final_train_avg20", "eval_mean", "eval_std"])
        w.writerows([[x if isinstance(x, str) else round(x, 1) for x in row] for row in rows])

    fig, ax = plt.subplots(figsize=(7, 4.5))
    x = np.arange(len(rows))
    ax.bar(x - 0.2, [r[1] for r in rows], 0.4, color="#9aa0a6", label="best training average (20 eps)")
    ax.bar(x + 0.2, [r[3] for r in rows], 0.4, yerr=[r[4] for r in rows],
           color=[COLORS.get(r[0], "#555555") for r in rows], capsize=4, label="evaluation mean ± std")
    ax.set_xticks(x, [r[0] for r in rows])
    ax.axhline(900, color="#666666", ls="--", lw=1)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.set_title("Benchmark summary", fontsize=11, loc="left")
    ax.set_ylabel("score", fontsize=9)
    ax.grid(alpha=0.25, axis="y")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "summary.png"), dpi=150)
    plt.close(fig)

    print("\nrun         best_avg20  final_avg20  eval")
    for r in rows:
        print(f"{r[0]:<11} {r[1]:>10.1f} {r[2]:>12.1f}  {r[3]:.1f} +/- {r[4]:.1f}")
    print(f"\nsaved graphs to {out}", flush=True)


def main():
    a = parse_args()
    if not a.plot_only:
        unknown = [n for n in a.only if n not in RUNS]
        if unknown:
            sys.exit(f"unknown runs: {unknown}, choose from {list(RUNS)}")
        train_all(a.only, a)
        for name in a.only:
            evaluate(name, a)
    plot_all(a.only, a)


if __name__ == "__main__":
    main()
