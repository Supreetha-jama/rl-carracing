# PPO from scratch on CarRacing

Implementation of **Proximal Policy Optimization** ([Schulman et al., 2017](https://arxiv.org/abs/1707.06347)) written from scratch in PyTorch and trained on Gymnasium's `CarRacing-v3` (continuous steering, gas, brake from 96x96 pixels).

## What is implemented by hand

| Piece | Where | Paper link |
|---|---|---|
| Clipped surrogate objective `L^CLIP` | `ppo_carracing.py`, step 3 | Eq. 7 |
| Combined loss `L^CLIP - c1 L^VF + c2 S` | step 3 | Eq. 9 |
| N parallel actors, T step rollouts, K epochs of minibatch SGD | `ParallelEnvs`, main loop | Algorithm 1 |
| Generalized Advantage Estimation | step 2 | Eq. 11 to 12 |
| Gaussian actor + value critic sharing a CNN | `Agent` | Section 5 |
| Frame skip, grayscale, crop, frame stack | `CarRacingWrapper` | (standard preprocessing) |
| Reward scaling, value clipping, LR annealing, advantage normalization, truncation bootstrapping | main loop | (common PPO implementation details) |

## Setup (Mac / Linux)

Box2D can fail to build on very new Python versions, so use Python 3.11 or 3.12.

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install swig            # needed to build box2d
pip install -r requirements.txt
```

## Train

```bash
python ppo_carracing.py --run-name ppo_run1                          # default: 1M agent steps (4M frames)
python ppo_carracing.py --run-name smoke --total-timesteps 20000     # quick smoke test first
```

Uses Apple MPS / CUDA automatically if available (`--device cpu` to force CPU). Logs go to `runs/<run-name>/` (`updates.csv`, `episodes.csv`, `best.pt`, `latest.pt`).

## Graphs

```bash
python plot_training.py runs/ppo_run1
```

Creates `runs/ppo_run1/plots/episode_return.png` and `ppo_diagnostics.png`:

- **Episode return**: the CarRacing score (900+ averaged = solved). Should trend up.
- **Value loss / explained variance**: how well the critic predicts returns. Explained variance climbing toward 1 means the advantages are getting reliable.
- **Approx KL and clip fraction**: how far each update moves the policy. This is the thing PPO's clipping controls; KL around 0.01 to 0.03 and clip fraction around 0.1 to 0.2 is healthy. Large spikes mean updates are too aggressive (lower `--lr` or `--clip-coef`).
- **Entropy / action std**: exploration. Should decline slowly as the policy gets confident; a collapse to near zero early means premature convergence.

## Evaluate

```bash
python evaluate.py runs/ppo_run1/best.pt --episodes 10           # deterministic scores
python evaluate.py runs/ppo_run1/best.pt --episodes 3 --render   # watch it drive
```

## Key hyperparameters

| | value |
|---|---|
| envs x rollout length | 8 x 256 = 2048 steps per update |
| epochs / minibatches | 10 / 8 (minibatch 256) |
| clip epsilon | 0.2 |
| gamma / GAE lambda | 0.99 / 0.95 |
| Adam lr | 3e-4, linearly annealed |
| value coef / entropy coef | 0.5 / 0.0 |
| frame skip / stack | 4 / 4 |
