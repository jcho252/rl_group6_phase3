# Smart Building Climate Control with Reinforcement Learning

**Course:** AISE 4030 – Reinforcement Learning
**Phase:** 3 (Complete Implementation, Training & Comparative Analysis)
**Group:** Group 6
**Date:** March 2026

---

## Project Overview

This project develops two deep reinforcement learning agents to control HVAC systems in a smart building, maintaining occupant comfort while minimizing energy costs. A 24-hour simulation is used as the training environment, with stochastic outdoor temperature, occupancy, and time-of-use energy pricing.

Two algorithms are trained and compared:
- **DQN (Deep Q-Network)** — baseline, off-policy, value-based, epsilon-greedy exploration
- **PPO (Proximal Policy Optimization with GAE)** — advanced, on-policy, actor-critic, entropy-based exploration

---

## Repository Structure

```
group6_phase2/
├── config.yaml             # All hyperparameters for both algorithms
├── environment.py          # Custom Gymnasium environment (SmartBuildingClimateControl)
├── q_network.py            # Q-network MLP for DQN
├── replay_buffer.py        # Experience replay buffer (off-policy, DQN)
├── dqn_agent.py            # DQN agent: action selection, update, train/eval loops
├── actor_critic.py         # Actor-Critic MLP for PPO (shared backbone)
├── rollout_buffer.py       # On-policy rollout buffer with GAE
├── ppo_agent.py            # PPO agent: rollout collection, clipped update, train/eval
├── training_script.py      # Main entry point (--algo dqn | ppo | --compare)
├── utils.py                # Config loading, seed, logging, plotting utilities
├── requirements.txt        # Python dependencies
├── README.md               # This file
├── dqn_results/            # DQN outputs: training_history.json, training_metrics.csv,
│   ├── models/             #   model checkpoints, final_eval.json
│   └── ...
├── ppo_results/            # PPO outputs: same structure as above
└── comparison_results/     # Side-by-side comparison plots (4 figures)
```

---

## Environment

| Property | Value |
|----------|-------|
| State space | 5D continuous: [T_in, T_out, occupancy, time, a_{t-1}] |
| Action space | Discrete(5): Full Cool, Low Cool, Idle, Low Heat, Full Heat |
| Episode length | 288 steps (24 h at 5-min intervals) |
| Discount factor | γ = 0.99 |
| Comfort range | [21°C, 24°C], setpoint 22.5°C |

Reward function:
```
r_t = -(w_soft * C_soft + w_hard * C_hard + w_energy * price(t) * |a_t| + w_smooth * |a_t - a_{t-1}|)
```

---

## Setup

### Requirements

- Python 3.10+
- NVIDIA GPU with CUDA 12.6 (recommended) or CPU

### Install Dependencies

```bash
pip install -r requirements.txt
```

For GPU training (CUDA 12.6):
```bash
pip install torch==2.10.0+cu126 torchvision==0.25.0+cu126 torchaudio==2.10.0+cu126 \
    --index-url https://download.pytorch.org/whl/cu126
```

---

## Usage

### Train DQN (Baseline)
```bash
python training_script.py --algo dqn
```

### Train PPO (Advanced)
```bash
python training_script.py --algo ppo
```

### Generate Comparison Plots
```bash
python training_script.py --compare
```
(Requires both agents to be trained first.)

### Evaluate a Pre-trained Model
```python
from dqn_agent import DQNAgent
from environment import SmartBuildingClimateControl
from utils import load_config

config = load_config("config.yaml")
env = SmartBuildingClimateControl(config)
agent = DQNAgent(env.observation_space.shape, env.action_space.n, config, "cuda")
agent.load_model("dqn_results/models/final_model.pth")
result = agent.evaluate(env, num_episodes=50)
print(f"Mean reward: {result['mean_reward']:.2f} +/- {result['std_reward']:.2f}")
env.close()
```

---

## Reproducing Results

| Setting | Value |
|---------|-------|
| Random seed | 42 (set in config.yaml) |
| Training episodes | 1000 per algorithm |
| Evaluation episodes | 50 (exploitation mode, no exploration) |
| Hardware | NVIDIA RTX 4060, CUDA 12.6 |
| OS | Windows 11 |

Run in this order: `--algo dqn` → `--algo ppo` → `--compare`

---

## Results Summary

| Algorithm | Final Mean Reward | Std Dev | Eval Episodes |
|-----------|------------------|---------|---------------|
| DQN (baseline) | -115.70 | ±2.37 | 50 |
| PPO (advanced) | -271.91 | ±24.25 | 50 |

DQN converged to a more stable policy. PPO required reward normalization (scale = 0.001) for numerical stability due to the large magnitude of raw environment rewards.

---

## Model Weights

Trained `.pth` checkpoint files are not included in the zip archive due to file size.

Checkpoints are saved during training every 100 episodes to `{algorithm}_results/models/`.

---

## Team Members

| Name | Student Number |
|------|---------------|
| Bryce Nielsen | 251296057 |
| Jaemin Cho | 251303645 |
| Kayla DiPaolo | 251285216 |
| Gavin Biggs | 251277980 |
| Joshua Swantko | 251292333 |

---

## References

- Mnih et al. (2015). Human-level control through deep reinforcement learning. *Nature*, 518, 529–533.
- Schulman et al. (2017). Proximal Policy Optimization Algorithms. *arXiv:1707.06347*.
- Schulman et al. (2015). High-Dimensional Continuous Control Using Generalized Advantage Estimation. *arXiv:1506.02438*.
- Gymnasium Documentation: https://gymnasium.farama.org/
- PyTorch Documentation: https://pytorch.org/
