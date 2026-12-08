"""
PPO (Schulman et al., 2017, https://arxiv.org/abs/1707.06347) from scratch
for Gymnasium CarRacing (continuous actions, pixel observations).

Everything RL-specific is written by hand here: the parallel env workers,
frame preprocessing, the actor-critic CNN, GAE, reward normalization and the
clipped surrogate update. Only gymnasium (the simulator) and PyTorch
(autograd / layers / Adam) are used as libraries.

Usage:
    python ppo_carracing.py --total-timesteps 1000000 --run-name ppo_run1
    python plot_training.py runs/ppo_run1
"""
import argparse
import csv
import json
import multiprocessing as mp
import os
import random
import time
from collections import deque

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Normal


# --------------------------------------------------------------------------
# Arguments
# --------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--env-id", default="CarRacing-v3")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--total-timesteps", type=int, default=1_000_000,
                   help="agent steps summed over all envs (each agent step = frame-skip frames)")
    p.add_argument("--num-envs", type=int, default=8)
    p.add_argument("--num-steps", type=int, default=256, help="rollout length T per env")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--anneal-lr", type=int, default=1)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--num-minibatches", type=int, default=8)
    p.add_argument("--update-epochs", type=int, default=10, help="K in the paper")
    p.add_argument("--clip-coef", type=float, default=0.2, help="epsilon in the paper")
    p.add_argument("--clip-vloss", type=int, default=1)
    p.add_argument("--ent-coef", type=float, default=0.0, help="c2 in the paper")
    p.add_argument("--vf-coef", type=float, default=0.5, help="c1 in the paper")
    p.add_argument("--max-grad-norm", type=float, default=0.5)
    p.add_argument("--target-kl", type=float, default=None,
                   help="optional early stop of the epoch loop if approx KL exceeds this")
    p.add_argument("--init-logstd", type=float, default=-0.5)
    p.add_argument("--frame-skip", type=int, default=4)
    p.add_argument("--frame-stack", type=int, default=4)
    p.add_argument("--neg-patience", type=int, default=50,
                   help="end episode after this many agent steps in a row with negative reward (0 = off)")
    p.add_argument("--run-name", default=None)
    p.add_argument("--device", default="auto", help="auto | cpu | cuda | mps")
    p.add_argument("--save-every", type=int, default=25, help="checkpoint every N updates")
    return p.parse_args()


def pick_device(name):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# --------------------------------------------------------------------------
# Environment: preprocessing wrapper + hand-written parallel workers
# --------------------------------------------------------------------------
class CarRacingWrapper(gym.Wrapper):
    """96x96 RGB -> 84x84 grayscale, frame skip (action repeat), frame stack.

    Also tracks the true episode score (sum of all raw rewards, every frame)
    so the logged return is the standard CarRacing score (900+ = solved).
    """

    def __init__(self, env, skip=4, stack=4, neg_patience=50):
        super().__init__(env)
        self.skip, self.stack, self.neg_patience = skip, stack, neg_patience
        self.frames = deque(maxlen=stack)
        self.observation_space = gym.spaces.Box(0, 255, (stack, 84, 84), np.uint8)

    @staticmethod
    def process(frame):
        gray = frame[..., 0] * 0.299 + frame[..., 1] * 0.587 + frame[..., 2] * 0.114
        # drop the bottom dashboard (rows 84..95) and center-crop width to 84
        return gray[:84, 6:90].astype(np.uint8)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.ep_return, self.ep_frames, self.neg_count = 0.0, 0, 0
        f = self.process(obs)
        for _ in range(self.stack):
            self.frames.append(f)
        return np.stack(self.frames), info

    def step(self, action):
        total, terminated, truncated = 0.0, False, False
        for _ in range(self.skip):
            obs, r, terminated, truncated, _ = self.env.step(action)
            total += r
            self.ep_frames += 1
            if terminated or truncated:
                break
        self.ep_return += total
        self.frames.append(self.process(obs))

        # early stop when the car is lost off-track (saves lots of sim time)
        self.neg_count = self.neg_count + 1 if total < 0 else 0
        if self.neg_patience and self.neg_count >= self.neg_patience:
            truncated = True

        info = {}
        if terminated or truncated:
            info["episode"] = {"r": self.ep_return, "l": self.ep_frames}
        return np.stack(self.frames), total, terminated, truncated, info


def make_env(env_id, skip, stack, neg_patience, render_mode=None):
    try:
        env = gym.make(env_id, continuous=True, render_mode=render_mode)
    except gym.error.Error:
        # older gymnasium (<1.0) names it CarRacing-v2
        env = gym.make("CarRacing-v2", continuous=True, render_mode=render_mode)
    return CarRacingWrapper(env, skip, stack, neg_patience)


def env_worker(remote, env_kwargs, seed):
    """Runs one env in its own process. Auto-resets and returns the
    final observation separately so truncated episodes can be bootstrapped."""
    env = make_env(**env_kwargs)
    obs, _ = env.reset(seed=seed)
    while True:
        cmd, data = remote.recv()
        if cmd == "step":
            obs, r, term, trunc, info = env.step(data)
            final_obs = None
            if term or trunc:
                final_obs = obs
                obs, _ = env.reset()
            remote.send((obs, r, term, trunc, final_obs, info.get("episode")))
        elif cmd == "get_obs":
            remote.send(obs)
        elif cmd == "close":
            env.close()
            remote.close()
            break


class ParallelEnvs:
    def __init__(self, n, env_kwargs, seed):
        ctx = mp.get_context("spawn")
        self.remotes, self.procs = [], []
        for i in range(n):
            parent, child = ctx.Pipe()
            p = ctx.Process(target=env_worker, args=(child, env_kwargs, seed + i), daemon=True)
            p.start()
            child.close()
            self.remotes.append(parent)
            self.procs.append(p)
        probe = make_env(**env_kwargs)
        self.action_low = probe.action_space.low
        self.action_high = probe.action_space.high
        self.obs_shape = probe.observation_space.shape
        self.act_dim = probe.action_space.shape[0]
        probe.close()

    def initial_obs(self):
        for r in self.remotes:
            r.send(("get_obs", None))
        return np.stack([r.recv() for r in self.remotes])

    def step(self, actions):
        for r, a in zip(self.remotes, actions):
            r.send(("step", a))
        out = [r.recv() for r in self.remotes]
        obs, rew, term, trunc, final_obs, eps = zip(*out)
        return (np.stack(obs), np.array(rew, dtype=np.float32), np.array(term),
                np.array(trunc), list(final_obs), list(eps))

    def close(self):
        for r in self.remotes:
            try:
                r.send(("close", None))
            except (BrokenPipeError, EOFError):
                pass
        for p in self.procs:
            p.join(timeout=5)


# --------------------------------------------------------------------------
# Reward normalization (scale rewards by running std of discounted return)
# --------------------------------------------------------------------------
class RunningMeanStd:
    def __init__(self):
        self.mean, self.var, self.count = 0.0, 1.0, 1e-4

    def update(self, x):
        b_mean, b_var, b_count = np.mean(x), np.var(x), len(x)
        delta = b_mean - self.mean
        tot = self.count + b_count
        self.mean += delta * b_count / tot
        m2 = self.var * self.count + b_var * b_count + delta ** 2 * self.count * b_count / tot
        self.var, self.count = m2 / tot, tot


class RewardScaler:
    def __init__(self, n, gamma, clip=10.0):
        self.rms, self.ret, self.gamma, self.clip = RunningMeanStd(), np.zeros(n), gamma, clip

    def __call__(self, r, done):
        self.ret = self.ret * self.gamma + r
        self.rms.update(self.ret)
        self.ret[done] = 0.0
        return np.clip(r / np.sqrt(self.rms.var + 1e-8), -self.clip, self.clip)

    @property
    def scale(self):
        return float(np.sqrt(self.rms.var + 1e-8))


# --------------------------------------------------------------------------
# Actor-critic network (Nature-DQN CNN torso, Gaussian policy head)
# --------------------------------------------------------------------------
def layer_init(layer, std=np.sqrt(2), bias=0.0):
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias)
    return layer


class Agent(nn.Module):
    def __init__(self, in_ch, act_dim, init_logstd=-0.5):
        super().__init__()
        self.torso = nn.Sequential(
            layer_init(nn.Conv2d(in_ch, 32, 8, stride=4)), nn.ReLU(),
            layer_init(nn.Conv2d(32, 64, 4, stride=2)), nn.ReLU(),
            layer_init(nn.Conv2d(64, 64, 3, stride=1)), nn.ReLU(),
            nn.Flatten(),
            layer_init(nn.Linear(64 * 7 * 7, 512)), nn.ReLU(),
        )
        self.actor_mean = layer_init(nn.Linear(512, act_dim), std=0.01)
        self.actor_logstd = nn.Parameter(torch.full((act_dim,), init_logstd))
        self.critic = layer_init(nn.Linear(512, 1), std=1.0)

    def features(self, obs):
        return self.torso(obs.float() / 255.0)

    def get_value(self, obs):
        return self.critic(self.features(obs)).squeeze(-1)

    def dist(self, h):
        mean = self.actor_mean(h)
        return Normal(mean, self.actor_logstd.exp().expand_as(mean))

    def get_action_and_value(self, obs, action=None):
        h = self.features(obs)
        d = self.dist(h)
        if action is None:
            action = d.sample()
        return action, d.log_prob(action).sum(-1), d.entropy().sum(-1), self.critic(h).squeeze(-1)

    @torch.no_grad()
    def act_deterministic(self, obs):
        return self.actor_mean(self.features(obs))


# --------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------
def main():
    args = parse_args()
    run_name = args.run_name or f"ppo_{args.env_id}_s{args.seed}_{int(time.time())}"
    run_dir = os.path.join("runs", run_name)
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = pick_device(args.device)
    print(f"device: {device} | run dir: {run_dir}")

    env_kwargs = dict(env_id=args.env_id, skip=args.frame_skip,
                      stack=args.frame_stack, neg_patience=args.neg_patience)
    envs = ParallelEnvs(args.num_envs, env_kwargs, args.seed)
    low, high = envs.action_low, envs.action_high

    agent = Agent(args.frame_stack, envs.act_dim, args.init_logstd).to(device)
    optimizer = optim.Adam(agent.parameters(), lr=args.lr, eps=1e-5)
    scaler = RewardScaler(args.num_envs, args.gamma)

    T, N = args.num_steps, args.num_envs
    batch_size = T * N
    minibatch_size = batch_size // args.num_minibatches
    num_updates = args.total_timesteps // batch_size

    obs_buf = torch.zeros((T, N) + envs.obs_shape, dtype=torch.uint8, device=device)
    act_buf = torch.zeros((T, N, envs.act_dim), device=device)
    logp_buf = torch.zeros((T, N), device=device)
    rew_buf = torch.zeros((T, N), device=device)
    done_buf = torch.zeros((T, N), device=device)
    val_buf = torch.zeros((T, N), device=device)

    upd_f = open(os.path.join(run_dir, "updates.csv"), "w", newline="")
    ep_f = open(os.path.join(run_dir, "episodes.csv"), "w", newline="")
    upd_w = csv.writer(upd_f)
    ep_w = csv.writer(ep_f)
    upd_w.writerow(["update", "global_step", "frames", "time_s", "sps", "lr", "policy_loss",
                    "value_loss", "entropy", "approx_kl", "clipfrac", "explained_var",
                    "action_std", "mean_return_last20", "reward_scale"])
    ep_w.writerow(["global_step", "frames", "episode_return", "episode_frames"])

    recent = deque(maxlen=20)
    best = -np.inf
    global_step, frames_seen = 0, 0
    start = time.time()
    next_obs = torch.as_tensor(envs.initial_obs(), device=device)
    next_done = torch.zeros(N, device=device)

    try:
        for update in range(1, num_updates + 1):
            if args.anneal_lr:
                optimizer.param_groups[0]["lr"] = args.lr * (1.0 - (update - 1.0) / num_updates)

            # ---------------- 1) collect a rollout with pi_old ----------------
            for t in range(T):
                global_step += N
                obs_buf[t] = next_obs
                done_buf[t] = next_done
                with torch.no_grad():
                    action, logp, _, value = agent.get_action_and_value(next_obs)
                act_buf[t], logp_buf[t], val_buf[t] = action, logp, value

                # the Gaussian is unbounded; clip only what we send to the env
                env_action = np.clip(action.cpu().numpy(), low, high)
                o, r, term, trunc, final_obs, eps = envs.step(env_action)
                done = term | trunc
                r_scaled = scaler(r, done)

                # time-limit / early-stop truncation is not a real terminal:
                # bootstrap with V(final obs) instead of treating it as 0
                for i in np.where(trunc & ~term)[0]:
                    with torch.no_grad():
                        fo = torch.as_tensor(final_obs[i], device=device).unsqueeze(0)
                        r_scaled[i] += args.gamma * agent.get_value(fo).item()

                rew_buf[t] = torch.as_tensor(r_scaled, dtype=torch.float32, device=device)
                next_obs = torch.as_tensor(o, device=device)
                next_done = torch.as_tensor(done, dtype=torch.float32, device=device)

                for ep in eps:
                    if ep is not None:
                        frames_seen += ep["l"]
                        recent.append(ep["r"])
                        ep_w.writerow([global_step, frames_seen, round(ep["r"], 2), ep["l"]])

            # ---------------- 2) GAE advantages (Schulman et al., 2015) ------
            with torch.no_grad():
                next_value = agent.get_value(next_obs)
                adv = torch.zeros_like(rew_buf)
                lastgaelam = 0
                for t in reversed(range(T)):
                    if t == T - 1:
                        nonterminal, nextvalues = 1.0 - next_done, next_value
                    else:
                        nonterminal, nextvalues = 1.0 - done_buf[t + 1], val_buf[t + 1]
                    delta = rew_buf[t] + args.gamma * nextvalues * nonterminal - val_buf[t]
                    adv[t] = lastgaelam = delta + args.gamma * args.gae_lambda * nonterminal * lastgaelam
                returns = adv + val_buf

            b_obs = obs_buf.reshape((-1,) + envs.obs_shape)
            b_act = act_buf.reshape(-1, envs.act_dim)
            b_logp, b_adv = logp_buf.reshape(-1), adv.reshape(-1)
            b_ret, b_val = returns.reshape(-1), val_buf.reshape(-1)

            # ---------------- 3) K epochs of minibatch SGD on L^CLIP+VF+S -----
            clipfracs, kls = [], []
            for epoch in range(args.update_epochs):
                perm = torch.randperm(batch_size, device=device)
                for s in range(0, batch_size, minibatch_size):
                    mb = perm[s:s + minibatch_size]
                    _, new_logp, entropy, new_v = agent.get_action_and_value(b_obs[mb], b_act[mb])
                    logratio = new_logp - b_logp[mb]
                    ratio = logratio.exp()  # r_t(theta)

                    with torch.no_grad():
                        approx_kl = ((ratio - 1) - logratio).mean()
                        kls.append(approx_kl.item())
                        clipfracs.append(((ratio - 1.0).abs() > args.clip_coef).float().mean().item())

                    mb_adv = b_adv[mb]
                    mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)

                    # clipped surrogate (Eq. 7), written as a loss to minimize
                    pg1 = -mb_adv * ratio
                    pg2 = -mb_adv * torch.clamp(ratio, 1 - args.clip_coef, 1 + args.clip_coef)
                    pg_loss = torch.max(pg1, pg2).mean()

                    if args.clip_vloss:
                        v_clipped = b_val[mb] + torch.clamp(new_v - b_val[mb], -args.clip_coef, args.clip_coef)
                        v_loss = 0.5 * torch.max((new_v - b_ret[mb]) ** 2, (v_clipped - b_ret[mb]) ** 2).mean()
                    else:
                        v_loss = 0.5 * ((new_v - b_ret[mb]) ** 2).mean()

                    ent = entropy.mean()
                    loss = pg_loss - args.ent_coef * ent + args.vf_coef * v_loss  # Eq. 9

                    optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(agent.parameters(), args.max_grad_norm)
                    optimizer.step()

                if args.target_kl is not None and np.mean(kls[-args.num_minibatches:]) > args.target_kl:
                    break

            # ---------------- 4) logging / checkpoints ------------------------
            y_pred, y_true = b_val.cpu().numpy(), b_ret.cpu().numpy()
            var_y = np.var(y_true)
            explained_var = np.nan if var_y == 0 else 1 - np.var(y_true - y_pred) / var_y
            elapsed = time.time() - start
            mean_ret = float(np.mean(recent)) if recent else float("nan")
            upd_w.writerow([update, global_step, frames_seen, round(elapsed, 1),
                            int(global_step / elapsed), optimizer.param_groups[0]["lr"],
                            pg_loss.item(), v_loss.item(), ent.item(), float(np.mean(kls)),
                            float(np.mean(clipfracs)), explained_var,
                            agent.actor_logstd.exp().mean().item(), mean_ret, scaler.scale])
            upd_f.flush()
            ep_f.flush()
            print(f"upd {update}/{num_updates} | step {global_step} | ret(20) {mean_ret:8.1f} | "
                  f"kl {np.mean(kls):.4f} | clip {np.mean(clipfracs):.3f} | "
                  f"ev {explained_var:.2f} | sps {int(global_step / elapsed)}")

            ckpt = {"model": agent.state_dict(), "args": vars(args), "update": update}
            if update % args.save_every == 0 or update == num_updates:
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
