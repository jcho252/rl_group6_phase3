"""
AISE 4030 - Reinforcement Learning Project Phase 2
Experience Replay Buffer Module

This module implements an experience replay buffer for storing and sampling
transition tuples (state, action, reward, next_state, done). The buffer enables
off-policy learning by breaking temporal correlations in the training data.

Author: Group 6
Date: March 2026
"""

import numpy as np
import torch
from collections import deque
from typing import Tuple, Dict, Any


class ReplayBuffer:
    """
    Experience Replay Buffer for off-policy RL algorithms like DQN.
    
    Stores transitions (s, a, r, s', done) in a fixed-size circular buffer.
    Enables sampling of random batches to break temporal correlations and
    improve learning stability.
    """
    
    def __init__(
        self,
        capacity: int,
        observation_shape: Tuple[int, ...],
        action_shape: Tuple[int, ...] = (1,),
        device: torch.device = None,
    ):
        """
        Initialize the Replay Buffer.
        
        Args:
            capacity (int): Maximum number of transitions to store.
            observation_shape (Tuple[int, ...]): Shape of observation vectors.
            action_shape (Tuple[int, ...]): Shape of action vectors (default: (1,) for discrete).
            device (torch.device): Device to store tensors (cpu or cuda).
                If None, defaults to cpu.
        """
        self.capacity = capacity
        self.observation_shape = observation_shape
        self.action_shape = action_shape
        self.device = device or torch.device("cpu")
        
        # Initialize storage buffers
        self.observations = np.zeros((capacity, *observation_shape), dtype=np.float32)
        self.actions = np.zeros((capacity, *action_shape), dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.next_observations = np.zeros((capacity, *observation_shape), dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=np.bool_)
        
        # Pointer to current position in circular buffer
        self.ptr = 0
        self.size = 0
    
    def add(
        self,
        observation: np.ndarray,
        action: int,
        reward: float,
        next_observation: np.ndarray,
        done: bool,
    ) -> None:
        """
        Add a transition to the replay buffer.
        
        Args:
            observation (np.ndarray): Current state observation.
            action (int): Action taken.
            reward (float): Reward received.
            next_observation (np.ndarray): Next state observation.
            done (bool): Whether episode terminated.
        """
        # Store transition at current pointer
        self.observations[self.ptr] = observation
        self.actions[self.ptr] = action
        self.rewards[self.ptr] = reward
        self.next_observations[self.ptr] = next_observation
        self.dones[self.ptr] = done
        
        # Move pointer and update size
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)
    
    def sample(self, batch_size: int) -> Dict[str, torch.Tensor]:
        """
        Sample a random batch of transitions from the buffer.
        
        Args:
            batch_size (int): Number of transitions to sample.
        
        Returns:
            Dict[str, torch.Tensor]: Dictionary containing:
                - "observations": (batch_size, *obs_shape)
                - "actions": (batch_size,)
                - "rewards": (batch_size,)
                - "next_observations": (batch_size, *obs_shape)
                - "dones": (batch_size,)
        """
        # Sample random indices
        indices = np.random.randint(0, self.size, size=batch_size)
        
        # Gather samples
        batch = {
            "observations": torch.FloatTensor(self.observations[indices]).to(self.device),
            "actions": torch.LongTensor(self.actions[indices]).to(self.device),
            "rewards": torch.FloatTensor(self.rewards[indices]).to(self.device),
            "next_observations": torch.FloatTensor(self.next_observations[indices]).to(self.device),
            "dones": torch.BoolTensor(self.dones[indices]).to(self.device),
        }
        
        return batch
    
    def is_ready(self, batch_size: int) -> bool:
        """
        Check if buffer has enough samples to create a batch.
        
        Args:
            batch_size (int): Required batch size.
        
        Returns:
            bool: True if buffer.size >= batch_size.
        """
        return self.size >= batch_size
    
    def get_buffer_info(self) -> Dict[str, Any]:
        """
        Get information about the current buffer state.
        
        Returns:
            Dict[str, Any]: Dictionary with buffer statistics.
        """
        return {
            "capacity": self.capacity,
            "current_size": self.size,
            "fill_percentage": (self.size / self.capacity) * 100,
            "device": str(self.device),
        }
    
    def clear(self) -> None:
        """
        Clear all stored transitions (reset buffer).
        """
        self.ptr = 0
        self.size = 0
        self.observations.fill(0)
        self.actions.fill(0)
        self.rewards.fill(0)
        self.next_observations.fill(0)
        self.dones.fill(False)
    
    def __len__(self) -> int:
        """
        Get current number of stored transitions.
        
        Returns:
            int: Number of transitions currently in buffer.
        """
        return self.size


class PrioritizedReplayBuffer(ReplayBuffer):
    """
    Prioritized Experience Replay Buffer (for Phase 3+ advanced experiments).
    
    Samples transitions with probability proportional to their TD-error (surprise).
    This focuses learning on more important transitions and can improve training
    efficiency compared to uniform sampling.
    
    Note: This is an extension for Phase 3 but is included here as skeleton.
    """
    
    def __init__(
        self,
        capacity: int,
        observation_shape: Tuple[int, ...],
        action_shape: Tuple[int, ...] = (1,),
        device: torch.device = None,
        alpha: float = 0.6,
        beta_start: float = 0.4,
    ):
        """
        Initialize Prioritized Replay Buffer.
        
        Args:
            capacity (int): Buffer capacity.
            observation_shape (Tuple[int, ...]): Observation shape.
            action_shape (Tuple[int, ...]): Action shape.
            device (torch.device): Device for tensors.
            alpha (float): Prioritization exponent (0 = uniform, 1 = full prioritization).
            beta_start (float): Initial importance sampling exponent.
        """
        super().__init__(capacity, observation_shape, action_shape, device)
        
        self.priorities = np.zeros(capacity, dtype=np.float32)
        self.alpha = alpha
        self.beta = beta_start
        self.max_priority = 1.0
    
    def add(
        self,
        observation: np.ndarray,
        action: int,
        reward: float,
        next_observation: np.ndarray,
        done: bool,
    ) -> None:
        """
        Add transition with maximum priority.
        
        Args:
            observation (np.ndarray): Current state.
            action (int): Action taken.
            reward (float): Reward received.
            next_observation (np.ndarray): Next state.
            done (bool): Episode termination flag.
        """
        super().add(observation, action, reward, next_observation, done)
        
        # New transitions get maximum priority
        self.priorities[self.ptr - 1] = self.max_priority
    
    def update_priorities(self, indices: np.ndarray, td_errors: np.ndarray) -> None:
        """
        Update priorities based on TD-errors.
        
        Args:
            indices (np.ndarray): Indices of updated transitions.
            td_errors (np.ndarray): TD-error values for each transition.
        """
        # Convert TD-errors to priorities (higher error = higher priority)
        priorities = np.abs(td_errors) + 1e-6  # Small epsilon for numerical stability
        self.priorities[indices] = priorities
        self.max_priority = np.max(priorities)
    
    def sample(self, batch_size: int) -> Dict[str, Any]:
        """
        Sample batch with probabilities proportional to priorities.
        
        Args:
            batch_size (int): Batch size to sample.
        
        Returns:
            Dict[str, Any]: Batch dict with importance sampling weights.
        """
        # Calculate sampling probabilities
        priorities = self.priorities[:self.size]
        probabilities = priorities ** self.alpha
        probabilities /= probabilities.sum()
        
        # Sample indices according to priorities
        indices = np.random.choice(self.size, size=batch_size, p=probabilities)
        
        # Calculate importance sampling weights
        weights = (self.size * probabilities[indices]) ** (-self.beta)
        weights /= weights.max()  # Normalize
        
        # Get batch
        batch = {
            "observations": torch.FloatTensor(self.observations[indices]).to(self.device),
            "actions": torch.LongTensor(self.actions[indices]).to(self.device),
            "rewards": torch.FloatTensor(self.rewards[indices]).to(self.device),
            "next_observations": torch.FloatTensor(self.next_observations[indices]).to(self.device),
            "dones": torch.BoolTensor(self.dones[indices]).to(self.device),
            "weights": torch.FloatTensor(weights).to(self.device),
            "indices": indices,
        }
        
        return batch
