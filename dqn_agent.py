"""
AISE 4030 - Reinforcement Learning Project Phase 2
DQN Agent Module (Baseline Algorithm)

This module implements the skeleton for a Deep Q-Network (DQN) agent.
The agent learns an approximation of the optimal action-value function
using neural networks and experience replay.

Author: Group 6
Date: March 2026
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from typing import Tuple, Dict, Any, Optional
import os

from q_network import QNetwork
from replay_buffer import ReplayBuffer


class DQNAgent:
    """
    Deep Q-Network (DQN) Agent for reinforcement learning.
    
    The DQN agent learns to control HVAC in a smart building by approximating
    the action-value function Q(s, a) using a neural network trained with
    experience replay and target networks.
    
    Key Components:
    - Q-Network: Main network for action selection
    - Target Network: Separate network for computing target Q-values
    - Replay Buffer: Stores transitions for batch learning
    - Epsilon-Greedy Exploration: Balances exploration vs exploitation
    """
    
    def __init__(
        self,
        observation_space_shape: Tuple[int, ...],
        action_space_size: int,
        config: Dict[str, Any],
        device: Optional[str] = None,
    ):
        """
        Initialize the DQN Agent.
        
        Args:
            observation_space_shape (Tuple[int, ...]): Shape of observation space.
            action_space_size (int): Number of discrete actions.
            config (Dict[str, Any]): Configuration dictionary with hyperparameters.
            device (Optional[str]): Computation device ("cpu", "cuda", "mps", or None for auto).
        """
        self.observation_space_shape = observation_space_shape
        self.action_space_size = action_space_size
        self.config = config
        
        # Set device
        if device is None or device == "auto":
            if torch.cuda.is_available():
                self.device = torch.device("cuda")
            elif torch.backends.mps.is_available():
                self.device = torch.device("mps")
            else:
                self.device = torch.device("cpu")
        else:
            self.device = torch.device(device)
        
        # Extract hyperparameters from config
        dqn_config = config.get("dqn", {})
        self.learning_rate = dqn_config.get("learning_rate", 0.001)
        self.gamma = config.get("environment", {}).get("gamma", 0.99)
        self.epsilon_start = dqn_config.get("epsilon_start", 1.0)
        self.epsilon_end = dqn_config.get("epsilon_end", 0.01)
        self.epsilon_decay = dqn_config.get("epsilon_decay", 0.995)
        self.target_update_frequency = dqn_config.get("target_network_update_frequency", 10000)
        self.use_double_dqn = dqn_config.get("use_double_dqn", False)
        
        # Initialize networks
        hidden_layers = dqn_config.get("hidden_layers", [128, 128])
        self.q_network = QNetwork(
            input_dim=int(np.prod(observation_space_shape)),
            output_dim=action_space_size,
            hidden_layers=hidden_layers,
            activation="relu",
            output_activation="linear",
        ).to(self.device)
        
        # Target network (copy of Q-network)
        self.target_network = QNetwork(
            input_dim=int(np.prod(observation_space_shape)),
            output_dim=action_space_size,
            hidden_layers=hidden_layers,
            activation="relu",
            output_activation="linear",
        ).to(self.device)
        
        # Copy initial weights to target network
        self._update_target_network()
        
        # Optimizer and loss function
        self.optimizer = optim.Adam(self.q_network.parameters(), lr=self.learning_rate)
        self.loss_fn = nn.MSELoss()
        
        # Experience replay buffer
        replay_buffer_size = dqn_config.get("replay_buffer_size", 100000)
        batch_size = dqn_config.get("batch_size", 32)
        self.replay_buffer = ReplayBuffer(
            capacity=replay_buffer_size,
            observation_shape=observation_space_shape,
            device=self.device,
        )
        self.batch_size = batch_size
        self.update_frequency = dqn_config.get("update_frequency", 4)
        
        # Exploration schedule
        self.epsilon = self.epsilon_start
        self.epsilon_schedule = dqn_config.get("epsilon_schedule", "exponential")
        
        # Training tracking
        self.total_steps = 0
        self.episodes_trained = 0
        self.training_history = {
            "episodes": [],
            "rewards": [],
            "q_losses": [],
            "epsilons": [],
            "buffer_sizes": [],
        }
    
    def select_action(
        self,
        observation: np.ndarray,
        training: bool = True,
    ) -> int:
        """
        Select an action using epsilon-greedy policy.
        
        During training: Epsilon-greedy (exploration + exploitation)
        During evaluation: Greedy (pure exploitation)
        
        Args:
            observation (np.ndarray): Current state observation.
            training (bool): Whether in training mode (enables exploration).
        
        Returns:
            int: Selected action (0 to action_space_size - 1).
        """
        if training and np.random.rand() < self.epsilon:
            # Exploration: random action
            return np.random.randint(self.action_space_size)
        else:
            # Exploitation: greedy action
            with torch.no_grad():
                obs_tensor = torch.FloatTensor(observation).unsqueeze(0).to(self.device)
                q_values = self.q_network(obs_tensor)
                action = torch.argmax(q_values, dim=1).item()
            return action
    
    def store_transition(
        self,
        observation: np.ndarray,
        action: int,
        reward: float,
        next_observation: np.ndarray,
        done: bool,
    ) -> None:
        """
        Store a transition in the replay buffer.
        
        Args:
            observation (np.ndarray): Current state.
            action (int): Action taken.
            reward (float): Reward received.
            next_observation (np.ndarray): Next state.
            done (bool): Whether episode terminated.
        """
        self.replay_buffer.add(observation, action, reward, next_observation, done)
    
    def update_exploration_schedule(self) -> None:
        """
        Update exploration parameter epsilon based on decay schedule.
        
        Supports exponential and linear decay schedules.
        Called once per episode to gradually reduce exploration.
        """
        if self.epsilon_schedule == "exponential":
            # Exponential decay: epsilon *= decay_rate
            self.epsilon *= self.epsilon_decay
        elif self.epsilon_schedule == "linear":
            # Linear decay: epsilon -= (start - end) / num_episodes
            decay_per_episode = (self.epsilon_start - self.epsilon_end) / 100
            self.epsilon -= decay_per_episode
        
        # Clamp epsilon to valid range
        self.epsilon = np.clip(self.epsilon, self.epsilon_end, self.epsilon_start)
    
    def _compute_td_target(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        Compute TD target using Bellman equation.
        
        TD Target = r + γ * max_a' Q_target(s', a')
        
        Args:
            batch (Dict[str, torch.Tensor]): Batch of transitions from replay buffer.
        
        Returns:
            torch.Tensor: TD target values for the batch.
        """
        rewards = batch["rewards"]
        dones = batch["dones"]
        next_observations = batch["next_observations"]
        
        with torch.no_grad():
            if self.use_double_dqn:
                # Double DQN: Use main network to select action, target to evaluate
                next_q_values_main = self.q_network(next_observations)
                best_actions = torch.argmax(next_q_values_main, dim=1)
                next_q_values = self.target_network(next_observations)
                next_q_values = next_q_values.gather(1, best_actions.unsqueeze(1)).squeeze(1)
            else:
                # Standard DQN: Use target network for both selection and evaluation
                next_q_values = self.target_network(next_observations)
                next_q_values = torch.max(next_q_values, dim=1)[0]
            
            # Zero out next Q-values for terminal states
            next_q_values = next_q_values * (~dones).float()
            
            # Compute TD target
            td_target = rewards + self.gamma * next_q_values
        
        return td_target
    
    def update(self) -> Optional[float]:
        """
        Perform one update step on the Q-network using a batch from replay buffer.
        
        This includes:
        1. Sample random batch from replay buffer
        2. Compute TD targets
        3. Compute TD loss
        4. Backpropagation and parameter update
        5. Update target network if needed
        
        Returns:
            Optional[float]: Loss value if update was performed, None if buffer not ready.
        """
        # Check if we have enough samples
        if not self.replay_buffer.is_ready(self.batch_size):
            return None
        
        # Sample batch
        batch = self.replay_buffer.sample(self.batch_size)
        
        # Compute TD targets
        td_target = self._compute_td_target(batch)
        
        # Compute current Q-values
        q_values = self.q_network(batch["observations"])
        q_values = q_values.gather(1, batch["actions"]).squeeze(1)
        
        # Compute loss
        loss = self.loss_fn(q_values, td_target)
        
        # Backward pass and optimization
        self.optimizer.zero_grad()
        loss.backward()
        # Gradient clipping for stability
        torch.nn.utils.clip_grad_norm_(self.q_network.parameters(), max_norm=1.0)
        self.optimizer.step()
        
        # Update target network periodically
        if self.total_steps % self.target_update_frequency == 0:
            self._update_target_network()

        return loss.item()
    
    def _update_target_network(self) -> None:
        """
        Update target network weights to match main Q-network.
        
        This is done periodically (every target_update_frequency steps)
        to stabilize training.
        """
        self.target_network.load_state_dict(self.q_network.state_dict())
    
    def train_episode(self, env, max_steps: int) -> Dict[str, Any]:
        """
        Train the agent for one episode.
        
        Args:
            env: Gymnasium environment.
            max_steps (int): Maximum steps per episode.
        
        Returns:
            Dict[str, Any]: Episode statistics.
        """
        observation, _ = env.reset()
        episode_reward = 0.0
        episode_loss = 0.0
        num_updates = 0
        
        for step in range(max_steps):
            # Select and execute action
            action = self.select_action(observation, training=True)
            next_observation, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            
            # Store transition
            self.store_transition(observation, action, reward, next_observation, done)
            self.total_steps += 1

            # Update agent every update_frequency steps
            if self.total_steps % self.update_frequency == 0:
                loss = self.update()
                if loss is not None:
                    episode_loss += loss
                    num_updates += 1

            episode_reward += reward
            observation = next_observation
            
            if done:
                break
        
        # Update exploration schedule
        self.update_exploration_schedule()
        self.episodes_trained += 1
        
        # Record statistics
        avg_loss = episode_loss / max(num_updates, 1)
        stats = {
            "episode": self.episodes_trained,
            "reward": episode_reward,
            "steps": step + 1,
            "avg_loss": avg_loss,
            "epsilon": self.epsilon,
            "total_steps": self.total_steps,
            "buffer_size": len(self.replay_buffer),
        }
        
        return stats
    
    def evaluate(self, env, num_episodes: int = 5, max_steps: int = 288) -> Dict[str, Any]:
        """
        Evaluate the agent in deployment mode (no exploration).
        
        Args:
            env: Gymnasium environment.
            num_episodes (int): Number of evaluation episodes.
            max_steps (int): Maximum steps per episode.
        
        Returns:
            Dict[str, Any]: Evaluation statistics.
        """
        episode_rewards = []
        episode_steps = []
        
        for _ in range(num_episodes):
            observation, _ = env.reset()
            episode_reward = 0.0
            
            for step in range(max_steps):
                action = self.select_action(observation, training=False)
                next_observation, reward, terminated, truncated, _ = env.step(action)
                done = terminated or truncated
                
                episode_reward += reward
                observation = next_observation
                
                if done:
                    break
            
            episode_rewards.append(episode_reward)
            episode_steps.append(step + 1)
        
        eval_stats = {
            "mean_reward": np.mean(episode_rewards),
            "std_reward": np.std(episode_rewards),
            "mean_steps": np.mean(episode_steps),
            "num_episodes": num_episodes,
            "all_rewards": episode_rewards,
        }
        
        return eval_stats
    
    def save_model(self, filepath: str) -> None:
        """
        Save agent model to disk.
        
        Args:
            filepath (str): Path to save the model.
        """
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        checkpoint = {
            "q_network_state": self.q_network.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "total_steps": self.total_steps,
            "episodes_trained": self.episodes_trained,
            "epsilon": self.epsilon,
        }
        torch.save(checkpoint, filepath)
    
    def load_model(self, filepath: str) -> None:
        """
        Load agent model from disk.
        
        Args:
            filepath (str): Path to load the model from.
        """
        checkpoint = torch.load(filepath, map_location=self.device, weights_only=False)
        self.q_network.load_state_dict(checkpoint["q_network_state"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state"])
        self.total_steps = checkpoint["total_steps"]
        self.episodes_trained = checkpoint["episodes_trained"]
        self.epsilon = checkpoint["epsilon"]
        self._update_target_network()
    
    def get_agent_info(self) -> Dict[str, Any]:
        """
        Get information about the agent configuration and training state.
        
        Returns:
            Dict[str, Any]: Agent information.
        """
        return {
            "algorithm": "DQN",
            "device": str(self.device),
            "observation_space": self.observation_space_shape,
            "action_space_size": self.action_space_size,
            "learning_rate": self.learning_rate,
            "gamma": self.gamma,
            "epsilon": self.epsilon,
            "total_steps": self.total_steps,
            "episodes_trained": self.episodes_trained,
            "replay_buffer_info": self.replay_buffer.get_buffer_info(),
        }
