"""
AISE 4030 - Reinforcement Learning Project Phase 3
Rollout Buffer for PPO (On-Policy Trajectory Storage)

Stores transitions collected during a fixed-length on-policy rollout, then
computes Generalized Advantage Estimation (GAE) advantages and discounted
returns. Yields randomized mini-batches for the PPO update epochs.

Unlike the off-policy ReplayBuffer used by DQN, this buffer is wiped after
every update because PPO is an on-policy algorithm: transitions collected
under the old policy become stale once the policy parameters change.

Author: Group 6
Date: March 2026
"""

import numpy as np
import torch
from typing import Dict, Generator, Tuple


class RolloutBuffer:
    """
    Fixed-size on-policy rollout buffer for PPO.

    Collects (observation, action, reward, value, log_prob, done) tuples for
    exactly buffer_size steps. After collection, GAE advantages and returns
    are computed in one vectorized backward pass. The buffer then yields
    randomized mini-batches for n_epochs PPO update passes before being reset.

    Key difference from ReplayBuffer:
    - No random sampling from past data: only the current rollout is used.
    - Buffer is cleared after every update (on-policy requirement).
    - Stores log_probs and values needed to compute PPO importance ratios.
    """

    def __init__(
        self,
        buffer_size: int,
        observation_shape: Tuple[int, ...],
        device: str = "cpu",
    ):
        """
        Initialize the RolloutBuffer.

        Args:
            buffer_size (int): Number of transitions to collect per rollout (n_steps).
                Should match or be a multiple of the environment episode length.
            observation_shape (Tuple[int, ...]): Shape of each observation vector.
            device (str): PyTorch device string ("cpu", "cuda", or "mps").
        """
        self.buffer_size = buffer_size
        self.observation_shape = observation_shape
        self.device = device
        self.pos = 0
        self.full = False

        # Pre-allocate numpy arrays for speed
        self.observations = np.zeros(
            (buffer_size, *observation_shape), dtype=np.float32
        )
        self.actions = np.zeros(buffer_size, dtype=np.int64)
        self.rewards = np.zeros(buffer_size, dtype=np.float32)
        self.values = np.zeros(buffer_size, dtype=np.float32)
        self.log_probs = np.zeros(buffer_size, dtype=np.float32)
        self.dones = np.zeros(buffer_size, dtype=np.float32)

        # Computed by compute_returns_and_advantages()
        self.advantages = np.zeros(buffer_size, dtype=np.float32)
        self.returns = np.zeros(buffer_size, dtype=np.float32)

    def add(
        self,
        observation: np.ndarray,
        action: int,
        reward: float,
        value: float,
        log_prob: float,
        done: bool,
    ) -> None:
        """
        Append a single environment transition to the buffer.

        Args:
            observation (np.ndarray): Current observation, shape observation_shape.
            action (int): Discrete action index taken by the agent.
            reward (float): Scalar reward received after taking the action.
            value (float): Critic estimate V(s) for the current observation.
            log_prob (float): Log probability of the action under the current policy.
            done (bool): True if the episode ended after this transition.
        """
        self.observations[self.pos] = observation
        self.actions[self.pos] = action
        self.rewards[self.pos] = reward
        self.values[self.pos] = value
        self.log_probs[self.pos] = log_prob
        self.dones[self.pos] = float(done)

        self.pos += 1
        if self.pos >= self.buffer_size:
            self.full = True

    def compute_returns_and_advantages(
        self,
        last_value: float,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
    ) -> None:
        """
        Compute discounted returns and GAE advantages for all stored transitions.

        Generalized Advantage Estimation (Schulman et al., 2015):
            delta_t = r_t + gamma * V(s_{t+1}) * (1 - done_t) - V(s_t)
            A_t = delta_t + (gamma * lambda) * (1 - done_t) * A_{t+1}
            G_t = A_t + V(s_t)      (return = advantage + baseline)

        lambda=1 approaches full Monte Carlo returns (low bias, high variance).
        lambda=0 reduces to 1-step TD (high bias, low variance).
        lambda=0.95 is the standard PPO setting balancing both.

        Args:
            last_value (float): Critic estimate V(s_T) for the state following the
                last stored transition. Pass 0.0 if the episode terminated naturally.
            gamma (float): Discount factor. Default: 0.99
            gae_lambda (float): GAE smoothing parameter lambda. Default: 0.95
        """
        n = self.pos
        last_gae = 0.0

        for t in reversed(range(n)):
            if t == n - 1:
                next_non_terminal = 1.0 - self.dones[t]
                next_value = last_value
            else:
                next_non_terminal = 1.0 - self.dones[t]
                next_value = self.values[t + 1]

            delta = (
                self.rewards[t]
                + gamma * next_value * next_non_terminal
                - self.values[t]
            )
            self.advantages[t] = last_gae = (
                delta + gamma * gae_lambda * next_non_terminal * last_gae
            )

        self.returns[:n] = self.advantages[:n] + self.values[:n]

    def get_mini_batches(
        self,
        batch_size: int,
    ) -> Generator[Tuple[torch.Tensor, ...], None, None]:
        """
        Yield randomly shuffled mini-batches of transitions for PPO update epochs.

        Advantages are normalized (zero mean, unit variance) before batching to
        reduce gradient variance across mini-batches.

        Args:
            batch_size (int): Number of transitions per mini-batch.

        Yields:
            Tuple[torch.Tensor, ...]: A tuple of
                (observations, actions, old_log_probs, advantages, returns)
                with all tensors placed on self.device.
        """
        n = self.pos

        # Normalize advantages for training stability
        adv = self.advantages[:n].copy()
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        indices = np.random.permutation(n)

        for start in range(0, n, batch_size):
            batch_idx = indices[start : start + batch_size]
            yield (
                torch.FloatTensor(self.observations[batch_idx]).to(self.device),
                torch.LongTensor(self.actions[batch_idx]).to(self.device),
                torch.FloatTensor(self.log_probs[batch_idx]).to(self.device),
                torch.FloatTensor(adv[batch_idx]).to(self.device),
                torch.FloatTensor(self.returns[batch_idx]).to(self.device),
            )

    def reset(self) -> None:
        """
        Clear all stored transitions and reset the position counter.

        Must be called after every PPO update to discard the stale on-policy data.
        """
        self.pos = 0
        self.full = False

    def is_full(self) -> bool:
        """
        Return True when the buffer holds buffer_size transitions and is ready for update.

        Returns:
            bool: True if buffer_size transitions have been collected.
        """
        return self.pos >= self.buffer_size

    def get_buffer_info(self) -> Dict[str, object]:
        """
        Return a summary of the current buffer state.

        Returns:
            Dict[str, object]: Dictionary containing buffer_size, current_fill,
                and is_full flag.
        """
        return {
            "buffer_size": self.buffer_size,
            "current_fill": self.pos,
            "is_full": self.is_full(),
        }
