# DQN (Mnih et al., 2013) on Gymnasium CarRacing-v3 with discrete actions.
# Usage: python dqn_carracing.py --run-name dqn_run1
import argparse
import copy
import csv
import json
import os
import random
import time
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from ppo_carracing import ParallelEnvs, layer_init, pick_device

ACTION_NAMES = ["nothing", "left", "right", "gas", "brake"]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--env-id", default="CarRacing-v3")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--total-timesteps", type=int, default=500_000)
    p.add_argument("--num-envs", type=int, default=4)
    p.add_argument("--buffer-size", type=int, default=100_000)
    p.add_argument("--lr", type=float, default=2.5e-4)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--learning-starts", type=int, default=10_000)
    p.add_argument("--train-freq", type=int, default=1, help="gradient steps per env step")
    p.add_argument("--target-update", type=int, default=1000, help="gradient steps between target syncs")
    p.add_argument("--eps-start", type=float, default=1.0)
    p.add_argument("--eps-end", type=float, default=0.05)
    p.add_argument("--eps-fraction", type=float, default=0.2)
    p.add_argument("--double", type=int, default=0, help="use Double DQN targets")
    p.add_argument("--dueling", type=int, default=0, help="use a dueling network head")
    p.add_argument("--max-grad-norm", type=float, default=10.0)
    p.add_argument("--frame-skip", type=int, default=4)
    p.add_argument("--frame-stack", type=int, default=4)
    p.add_argument("--neg-patience", type=int, default=50)
    p.add_argument("--log-every", type=int, default=2000)
    p.add_argument("--run-name", default=None)
    p.add_argument("--runs-dir", default="runs")
    p.add_argument("--device", default="auto")
    p.add_argument("--threads", type=int, default=0)
    return p.parse_args()


class QNetwork(nn.Module):
    def __init__(self, in_ch, n_actions, dueling=False):
        super().__init__()
        self.dueling = dueling
        self.conv = nn.Sequential(
            layer_init(nn.Conv2d(in_ch, 32, 8, stride=4)), nn.ReLU(),
            layer_init(nn.Conv2d(32, 64, 4, stride=2)), nn.ReLU(),
            layer_init(nn.Conv2d(64, 64, 3, stride=1)), nn.ReLU(),
            nn.Flatten(),
        )
        if dueling:
            self.value = nn.Sequential(layer_init(nn.Linear(3136, 512)), nn.ReLU(), layer_init(nn.Linear(512, 1)))
            self.adv = nn.Sequential(layer_init(nn.Linear(3136, 512)), nn.ReLU(), layer_init(nn.Linear(512, n_actions)))
        else:
            self.q = nn.Sequential(layer_init(nn.Linear(3136, 512)), nn.ReLU(), layer_init(nn.Linear(512, n_actions)))

    def forward(self, obs):
        h = self.conv(obs.float() / 255.0)
        if self.dueling:
            a = self.adv(h)
            return self.value(h) + a - a.mean(dim=1, keepdim=True)
        return self.q(h)


class ReplayBuffer:
    def __init__(self, capacity, obs_shape):
        self.obs = np.zeros((capacity,) + obs_shape, dtype=np.uint8)
        self.next_obs = np.zeros((capacity,) + obs_shape, dtype=np.uint8)
        self.act = np.zeros(capacity, dtype=np.int64)
        self.rew = np.zeros(capacity, dtype=np.float32)
        self.done = np.zeros(capacity, dtype=np.float32)
        self.capacity, self.pos, self.full = capacity, 0, False

    def add(self, o, no, a, r, d):
        i = self.pos
        self.obs[i], self.next_obs[i], self.act[i], self.rew[i], self.done[i] = o, no, a, r, d
        self.pos = (self.pos + 1) % self.capacity
        self.full = self.full or self.pos == 0

    def __len__(self):
        return self.capacity if self.full else self.pos

    def sample(self, n, device):
        idx = np.random.randint(0, len(self), n)
        t = lambda x: torch.as_tensor(x[idx], device=device)
        return t(self.obs), t(self.next_obs), t(self.act), t(self.rew), t(self.done)


def main():
    args = parse_args()
    run_name = args.run_name or f"dqn_{args.env_id}_s{args.seed}_{int(time.time())}"
    run_dir = os.path.join(args.runs_dir, run_name)
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump({**vars(args), "algo": "dqn"}, f, indent=2)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.threads:
        torch.set_num_threads(args.threads)
    device = pick_device(args.device)
    print(f"device: {device} | run dir: {run_dir}")

    env_kwargs = dict(env_id=args.env_id, skip=args.frame_skip, stack=args.frame_stack,
                      neg_patience=args.neg_patience, continuous=False)
    envs = ParallelEnvs(args.num_envs, env_kwargs, args.seed)
    n_actions = envs.n_actions

    q_net = QNetwork(args.frame_stack, n_actions, bool(args.dueling)).to(device)
    target_net = copy.deepcopy(q_net)
    optimizer = optim.Adam(q_net.parameters(), lr=args.lr, eps=1e-4)
    buffer = ReplayBuffer(args.buffer_size, envs.obs_shape)

    upd_f = open(os.path.join(run_dir, "updates.csv"), "w", newline="")
    ep_f = open(os.path.join(run_dir, "episodes.csv"), "w", newline="")
    upd_w, ep_w = csv.writer(upd_f), csv.writer(ep_f)
    upd_w.writerow(["global_step", "time_s", "sps", "epsilon", "loss", "q_mean", "mean_return_last20"]
                   + [f"act_{a}" for a in ACTION_NAMES[:n_actions]])
    ep_w.writerow(["global_step", "frames", "episode_return", "episode_frames"])

    N = args.num_envs
    num_iters = args.total_timesteps // N
    eps_steps = args.eps_fraction * args.total_timesteps
    recent, losses, q_means = deque(maxlen=20), deque(maxlen=500), deque(maxlen=500)
    act_counts = np.zeros(n_actions)
    best, global_step, frames_seen, grad_steps = -np.inf, 0, 0, 0
    start = time.time()
    obs = envs.initial_obs()

    try:
        for it in range(num_iters):
            global_step += N
            eps = max(args.eps_end, args.eps_start - (args.eps_start - args.eps_end) * global_step / eps_steps)

            # epsilon greedy action selection
            with torch.no_grad():
                greedy = q_net(torch.as_tensor(obs, device=device)).argmax(dim=1).cpu().numpy()
            explore = np.random.rand(N) < eps
            actions = np.where(explore, np.random.randint(n_actions, size=N), greedy)
            act_counts += np.bincount(actions, minlength=n_actions)

            next_obs, rew, term, trunc, final_obs, eps_info = envs.step(actions)
            for i in range(N):
                real_next = final_obs[i] if (term[i] or trunc[i]) else next_obs[i]
                buffer.add(obs[i], real_next, actions[i], np.clip(rew[i], -1.0, 1.0), float(term[i]))
            obs = next_obs

            for ep in eps_info:
                if ep is not None:
                    frames_seen += ep["l"]
                    recent.append(ep["r"])
                    ep_w.writerow([global_step, frames_seen, round(ep["r"], 2), ep["l"]])

            # Q-learning update
            if global_step > args.learning_starts:
                for _ in range(args.train_freq):
                    b_obs, b_next, b_act, b_rew, b_done = buffer.sample(args.batch_size, device)
                    with torch.no_grad():
                        if args.double:
                            next_a = q_net(b_next).argmax(dim=1, keepdim=True)
                            next_q = target_net(b_next).gather(1, next_a).squeeze(1)
                        else:
                            next_q = target_net(b_next).max(dim=1).values
                        target = b_rew + args.gamma * (1.0 - b_done) * next_q
                    pred = q_net(b_obs).gather(1, b_act.unsqueeze(1)).squeeze(1)
                    loss = F.smooth_l1_loss(pred, target)

                    optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(q_net.parameters(), args.max_grad_norm)
                    optimizer.step()

                    grad_steps += 1
                    losses.append(loss.item())
                    q_means.append(pred.mean().item())
                    if grad_steps % args.target_update == 0:
                        target_net.load_state_dict(q_net.state_dict())

            # logging and checkpoints
            if global_step % args.log_every < N:
                elapsed = time.time() - start
                mean_ret = float(np.mean(recent)) if recent else float("nan")
                mean_loss = float(np.mean(losses)) if losses else float("nan")
                mean_q = float(np.mean(q_means)) if q_means else float("nan")
                fractions = act_counts / max(act_counts.sum(), 1)
                upd_w.writerow([global_step, round(elapsed, 1), int(global_step / elapsed), round(eps, 4),
                                mean_loss, mean_q, mean_ret] + [round(x, 4) for x in fractions])
                upd_f.flush()
                ep_f.flush()
                act_counts[:] = 0
                print(f"step {global_step} | ret(20) {mean_ret:8.1f} | eps {eps:.3f} | "
                      f"loss {mean_loss:.4f} | q {mean_q:.2f} | sps {int(global_step / elapsed)}")

                ckpt = {"model": q_net.state_dict(), "args": vars(args), "algo": "dqn"}
                torch.save(ckpt, os.path.join(run_dir, "latest.pt"))
                if len(recent) == recent.maxlen and mean_ret > best:
                    best = mean_ret
                    torch.save(ckpt, os.path.join(run_dir, "best.pt"))
    finally:
        envs.close()
        upd_f.close()
        ep_f.close()
    print(f"done. best 20-episode mean return: {best:.1f}")


if __name__ == "__main__":
    main()
