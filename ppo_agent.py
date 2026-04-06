"""
AISE 4030 - Reinforcement Learning Project Phase 3
PPO Agent Module (Advanced Algorithm)

Implements Proximal Policy Optimization (Schulman et al., 2017) for the
Smart Building Climate Control environment. PPO is an actor-critic, on-policy
policy gradient algorithm that uses a clipped surrogate objective to prevent
destructively large policy updates.

Key advantages over DQN (baseline):
- Directly optimizes the policy (no value-function greedy bottleneck)
- Clipped objective keeps updates conservative and training stable
- Entropy bonus sustains exploration without a hand-tuned epsilon schedule
- Generalized Advantage Estimation (GAE) reduces variance in gradient estimates

Author: Group 6
Date: March 2026
"""

import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from typing import Any, Dict, Optional, Tuple

from actor_critic import ActorCriticNetwork
from rollout_buffer import RolloutBuffer


class PPOAgent:
    """
    Proximal Policy Optimization (PPO) agent for discrete HVAC control.

    The agent collects a fixed-length on-policy rollout from the environment,
    computes Generalized Advantage Estimation (GAE) advantages, then performs
    n_epochs passes over the rollout data in randomized mini-batches using the
    clipped PPO objective:

        L_CLIP = E[ min(r_t * A_t,  clip(r_t, 1-e, 1+e) * A_t) ]

    where r_t = pi_theta(a|s) / pi_theta_old(a|s) is the importance ratio.

    The total loss also includes a value function MSE term and an entropy
    bonus to discourage premature policy collapse.
    """

    def __init__(
        self,
        observation_space_shape: Tuple[int, ...],
        action_space_size: int,
        config: Dict[str, Any],
        device: Optional[str] = None,
    ):
        """
        Initialize the PPO Agent.

        Args:
            observation_space_shape (Tuple[int, ...]): Shape of the observation space.
            action_space_size (int): Number of discrete actions.
            config (Dict[str, Any]): Configuration dictionary with all hyperparameters.
            device (Optional[str]): Computation device ("cpu", "cuda", "mps", or None for auto).
        """
        self.observation_space_shape = observation_space_shape
        self.action_space_size = action_space_size
        self.config = config

        # Resolve device
        if device is None or device == "auto":
            if torch.cuda.is_available():
                self.device = torch.device("cuda")
            elif torch.backends.mps.is_available():
                self.device = torch.device("mps")
            else:
                self.device = torch.device("cpu")
        else:
            self.device = torch.device(device)

        # Extract PPO hyperparameters from config
        ppo_cfg = config.get("ppo", {})
        env_cfg = config.get("environment", {})

        self.learning_rate = ppo_cfg.get("learning_rate", 3e-4)
        self.gamma = env_cfg.get("gamma", 0.99)
        self.gae_lambda = ppo_cfg.get("gae_lambda", 0.95)
        self.n_steps = ppo_cfg.get("n_steps", 288)
        self.batch_size = ppo_cfg.get("batch_size", 64)
        self.n_epochs = ppo_cfg.get("n_epochs", 10)
        self.clip_range = ppo_cfg.get("clip_range", 0.2)
        self.value_loss_coef = ppo_cfg.get("value_loss_coef", 0.5)
        self.entropy_coef = ppo_cfg.get("entropy_coef", 0.05)
        self.entropy_coef_end = ppo_cfg.get("entropy_coef_end", 0.001)
        self.entropy_decay = ppo_cfg.get("entropy_decay", 0.9995)
        self.max_grad_norm = ppo_cfg.get("max_grad_norm", 0.5)
        # Reward scaling: raw env rewards (~-75000/ep) are divided by this
        # constant before storing in the rollout buffer so the critic MSE loss
        # stays numerically stable and does not overwhelm the actor gradient.
        self.reward_scale = ppo_cfg.get("reward_scale", 0.001)

        # Actor-Critic network
        hidden_layers = ppo_cfg.get("hidden_layers", [128, 128])
        activation = ppo_cfg.get("activation", "relu")
        self.actor_critic = ActorCriticNetwork(
            input_dim=int(np.prod(observation_space_shape)),
            num_actions=action_space_size,
            hidden_layers=hidden_layers,
            activation=activation,
        ).to(self.device)

        # Single optimizer for both actor and critic (shared backbone)
        self.optimizer = optim.Adam(
            self.actor_critic.parameters(), lr=self.learning_rate, eps=1e-5
        )

        # On-policy rollout buffer (wiped after each update)
        self.rollout_buffer = RolloutBuffer(
            buffer_size=self.n_steps,
            observation_shape=observation_space_shape,
            device=str(self.device),
        )

        # Training tracking
        self.episodes_trained = 0
        self.total_steps = 0

    # Action Selection

    def select_action(
        self,
        observation: np.ndarray,
        training: bool = True,
    ) -> int:
        """
        Select an action for the given observation.

        In training mode, samples stochastically from the policy distribution
        (exploration via entropy). In evaluation mode, selects the greedy
        action with highest probability (pure exploitation).

        Args:
            observation (np.ndarray): Current state observation, shape observation_shape.
            training (bool): If True, sample from policy. If False, use greedy action.

        Returns:
            int: Selected discrete action index (0 to action_space_size - 1).
        """
        obs_tensor = torch.FloatTensor(observation).unsqueeze(0).to(self.device)
        with torch.no_grad():
            if training:
                action, _, _ = self.actor_critic.get_action(obs_tensor)
            else:
                action = self.actor_critic.get_greedy_action(obs_tensor)
        return action.item()

    # Rollout Collection

    def collect_rollout(
        self,
        env,
        max_steps: int,
    ) -> Tuple[float, int, np.ndarray, bool]:
        """
        Run one episode in the environment and fill the rollout buffer.

        At each step, queries the actor-critic for an action, log probability,
        and value estimate. After the episode ends (or max_steps is reached),
        returns the last observation and done flag so the caller can compute
        the bootstrap value for GAE.

        Args:
            env: Gymnasium environment instance.
            max_steps (int): Maximum steps to collect (typically episode length).

        Returns:
            Tuple[float, int, np.ndarray, bool]:
                - episode_reward: Total undiscounted reward accumulated this episode.
                - episode_length: Number of steps taken.
                - last_obs: Final observation (used for GAE bootstrap value).
                - done: Whether the episode terminated before max_steps.
        """
        self.rollout_buffer.reset()
        observation, _ = env.reset()
        episode_reward = 0.0
        episode_length = 0
        done = False

        for _ in range(max_steps):
            obs_tensor = torch.FloatTensor(observation).unsqueeze(0).to(self.device)

            with torch.no_grad():
                action, log_prob, value = self.actor_critic.get_action(obs_tensor)

            action_int = action.item()
            log_prob_float = log_prob.item()
            value_float = value.item()

            next_obs, reward, terminated, truncated, _ = env.step(action_int)
            done = terminated or truncated

            self.rollout_buffer.add(
                observation=observation,
                action=action_int,
                reward=reward * self.reward_scale,
                value=value_float,
                log_prob=log_prob_float,
                done=done,
            )
            self.total_steps += 1
            episode_reward += reward
            episode_length += 1
            observation = next_obs

            if done:
                break

        return episode_reward, episode_length, observation, done

    # PPO Update

    def update(self, last_obs: np.ndarray, done: bool) -> Dict[str, float]:
        """
        Compute GAE advantages and run n_epochs of PPO mini-batch updates.

        Steps:
        1. Bootstrap last value if episode did not terminate naturally.
        2. Compute GAE advantages and discounted returns.
        3. For each epoch, shuffle the rollout into mini-batches.
        4. For each mini-batch, compute clipped PPO loss, value loss,
           entropy bonus, backpropagate, and clip gradients.

        Args:
            last_obs (np.ndarray): Observation following the last collected step.
                Used to compute the bootstrap value V(s_T) for GAE.
            done (bool): Whether the episode ended naturally (done=True means
                bootstrap value = 0).

        Returns:
            Dict[str, float]: Dictionary with mean losses and diagnostics:
                actor_loss, critic_loss, entropy, approx_kl, clip_fraction.
        """
        # Compute bootstrap value for the last state
        if done:
            last_value = 0.0
        else:
            last_obs_tensor = (
                torch.FloatTensor(last_obs).unsqueeze(0).to(self.device)
            )
            with torch.no_grad():
                last_value = self.actor_critic.get_value(last_obs_tensor).item()

        self.rollout_buffer.compute_returns_and_advantages(
            last_value=last_value,
            gamma=self.gamma,
            gae_lambda=self.gae_lambda,
        )

        # Accumulate losses across all epochs and mini-batches
        total_actor_loss = 0.0
        total_critic_loss = 0.0
        total_entropy = 0.0
        total_approx_kl = 0.0
        total_clip_fraction = 0.0
        num_updates = 0

        for _ in range(self.n_epochs):
            for batch in self.rollout_buffer.get_mini_batches(self.batch_size):
                obs_b, actions_b, old_log_probs_b, advantages_b, returns_b = batch

                # Evaluate actions under current policy
                new_log_probs, values, entropy = self.actor_critic.evaluate_actions(
                    obs_b, actions_b
                )

                # Importance ratio: pi_new / pi_old
                ratio = torch.exp(new_log_probs - old_log_probs_b)

                # Clipped surrogate objective (PPO-CLIP)
                surr1 = ratio * advantages_b
                surr2 = (
                    torch.clamp(ratio, 1.0 - self.clip_range, 1.0 + self.clip_range)
                    * advantages_b
                )
                actor_loss = -torch.mean(torch.min(surr1, surr2))

                # Value function loss (MSE against computed returns)
                critic_loss = nn.functional.mse_loss(values, returns_b)

                # Entropy bonus (encourages exploration)
                entropy_loss = -torch.mean(entropy)

                # Combined loss
                loss = (
                    actor_loss
                    + self.value_loss_coef * critic_loss
                    + self.entropy_coef * entropy_loss
                )

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(
                    self.actor_critic.parameters(), self.max_grad_norm
                )
                self.optimizer.step()

                # Diagnostics
                with torch.no_grad():
                    approx_kl = torch.mean(old_log_probs_b - new_log_probs).item()
                    clip_fraction = torch.mean(
                        (torch.abs(ratio - 1.0) > self.clip_range).float()
                    ).item()

                total_actor_loss += actor_loss.item()
                total_critic_loss += critic_loss.item()
                total_entropy += torch.mean(entropy).item()
                total_approx_kl += approx_kl
                total_clip_fraction += clip_fraction
                num_updates += 1

        n = max(num_updates, 1)
        return {
            "actor_loss": total_actor_loss / n,
            "critic_loss": total_critic_loss / n,
            "entropy": total_entropy / n,
            "approx_kl": total_approx_kl / n,
            "clip_fraction": total_clip_fraction / n,
        }

    # Exploration Schedule

    def update_exploration_schedule(self) -> None:
        """
        Anneal the entropy coefficient over training.

        PPO uses entropy as an implicit exploration mechanism. A larger entropy
        coefficient early in training encourages wider exploration; reducing it
        over time allows the policy to commit to learned behaviors. The coefficient
        decays multiplicatively each episode down to a minimum value.
        """
        self.entropy_coef = max(
            self.entropy_coef * self.entropy_decay, self.entropy_coef_end
        )

    # Training Loop

    def train_episode(self, env, max_steps: int) -> Dict[str, Any]:
        """
        Run one full training episode: collect rollout, update policy, decay entropy.

        Args:
            env: Gymnasium environment instance.
            max_steps (int): Maximum steps per episode (environment episode length).

        Returns:
            Dict[str, Any]: Episode statistics including reward, losses, and diagnostics.
        """
        # Collect one episode of experience
        episode_reward, episode_length, last_obs, done = self.collect_rollout(
            env, max_steps
        )

        # PPO update on collected rollout
        update_stats = self.update(last_obs, done)

        # Anneal entropy coefficient
        self.update_exploration_schedule()
        self.episodes_trained += 1

        return {
            "episode": self.episodes_trained,
            "reward": episode_reward,
            "steps": episode_length,
            "actor_loss": update_stats["actor_loss"],
            "critic_loss": update_stats["critic_loss"],
            "entropy": update_stats["entropy"],
            "entropy_coef": self.entropy_coef,
            "approx_kl": update_stats["approx_kl"],
            "clip_fraction": update_stats["clip_fraction"],
            "total_steps": self.total_steps,
        }

    # Evaluation / Deployment

    def evaluate(
        self,
        env,
        num_episodes: int = 50,
        max_steps: int = 288,
    ) -> Dict[str, Any]:
        """
        Evaluate the agent in pure exploitation mode (no exploration).

        Loads the actor-critic into eval mode, disables gradient computation,
        and always selects the greedy action. Reports mean and standard deviation
        of cumulative episode reward over num_episodes runs.

        Args:
            env: Gymnasium environment instance.
            num_episodes (int): Number of evaluation episodes. Default: 50
                (Phase 3 requires >= 50 for final performance metric).
            max_steps (int): Maximum steps per episode. Default: 288

        Returns:
            Dict[str, Any]: Evaluation statistics including mean_reward, std_reward,
                mean_steps, and num_episodes.
        """
        self.actor_critic.eval()
        episode_rewards = []
        episode_steps = []

        for _ in range(num_episodes):
            observation, _ = env.reset()
            episode_reward = 0.0

            for step in range(max_steps):
                action = self.select_action(observation, training=False)
                observation, reward, terminated, truncated, _ = env.step(action)
                episode_reward += reward
                if terminated or truncated:
                    break

            episode_rewards.append(episode_reward)
            episode_steps.append(step + 1)

        self.actor_critic.train()

        return {
            "mean_reward": float(np.mean(episode_rewards)),
            "std_reward": float(np.std(episode_rewards)),
            "mean_steps": float(np.mean(episode_steps)),
            "num_episodes": num_episodes,
            "all_rewards": episode_rewards,
        }

    # Save / Load

    def save_model(self, filepath: str) -> None:
        """
        Save the actor-critic network and optimizer state to disk.

        Args:
            filepath (str): Destination file path (e.g., "ppo_results/models/final.pth").
        """
        parent = os.path.dirname(filepath)
        if parent:
            os.makedirs(parent, exist_ok=True)

        checkpoint = {
            "actor_critic_state": self.actor_critic.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "episodes_trained": self.episodes_trained,
            "total_steps": self.total_steps,
            "entropy_coef": self.entropy_coef,
        }
        torch.save(checkpoint, filepath)

    def load_model(self, filepath: str) -> None:
        """
        Load a previously saved checkpoint into the agent.

        Args:
            filepath (str): Path to the checkpoint file to load.
        """
        checkpoint = torch.load(filepath, map_location=self.device, weights_only=False)
        self.actor_critic.load_state_dict(checkpoint["actor_critic_state"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state"])
        self.episodes_trained = checkpoint["episodes_trained"]
        self.total_steps = checkpoint["total_steps"]
        self.entropy_coef = checkpoint["entropy_coef"]

    # Diagnostics

    def get_agent_info(self) -> Dict[str, Any]:
        """
        Return a summary of the agent's configuration and current training state.

        Returns:
            Dict[str, Any]: Dictionary with algorithm name, device, hyperparameters,
                and training progress counters.
        """
        return {
            "algorithm": "PPO",
            "device": str(self.device),
            "observation_space": self.observation_space_shape,
            "action_space_size": self.action_space_size,
            "learning_rate": self.learning_rate,
            "gamma": self.gamma,
            "gae_lambda": self.gae_lambda,
            "clip_range": self.clip_range,
            "entropy_coef": self.entropy_coef,
            "n_steps": self.n_steps,
            "n_epochs": self.n_epochs,
            "batch_size": self.batch_size,
            "episodes_trained": self.episodes_trained,
            "total_steps": self.total_steps,
        }
