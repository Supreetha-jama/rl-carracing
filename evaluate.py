# Evaluates a trained PPO or DQN agent using its greedy action.
# Usage: python evaluate.py runs/dqn_run1/best.pt --episodes 10
import argparse

import numpy as np
import torch

from dqn_carracing import QNetwork
from ppo_carracing import Agent, make_env, pick_device


def main():
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint")
    p.add_argument("--episodes", type=int, default=10)
    p.add_argument("--render", action="store_true")
    p.add_argument("--seed", type=int, default=1000)
    p.add_argument("--device", default="auto")
    a = p.parse_args()

    ckpt = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    cfg = ckpt["args"]
    is_dqn = ckpt.get("algo") == "dqn"
    device = pick_device(a.device)
    # no early stopping during evaluation
    env = make_env(cfg["env_id"], cfg["frame_skip"], cfg["frame_stack"], 0,
                   render_mode="human" if a.render else None, continuous=not is_dqn)
    if is_dqn:
        agent = QNetwork(cfg["frame_stack"], env.action_space.n, bool(cfg["dueling"])).to(device)
    else:
        agent = Agent(cfg["frame_stack"], env.action_space.shape[0]).to(device)
    agent.load_state_dict(ckpt["model"])
    agent.eval()

    scores = []
    for i in range(a.episodes):
        obs, _ = env.reset(seed=a.seed + i)
        done = False
        while not done:
            x = torch.as_tensor(obs, device=device).unsqueeze(0)
            with torch.no_grad():
                if is_dqn:
                    act = int(agent(x).argmax(dim=1).item())
                else:
                    act = agent.act_deterministic(x)[0].cpu().numpy()
                    act = np.clip(act, env.action_space.low, env.action_space.high)
            obs, _, term, trunc, info = env.step(act)
            done = term or trunc
        scores.append(info["episode"]["r"])
        print(f"episode {i + 1}: score {scores[-1]:.1f}")
    env.close()
    print(f"\nmean {np.mean(scores):.1f} +/- {np.std(scores):.1f} over {len(scores)} episodes")


if __name__ == "__main__":
    main()
