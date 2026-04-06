"""
AISE 4030 - Reinforcement Learning Project Phase 3
Actor-Critic Network Architecture for PPO

This module defines the neural network architecture used by the PPO agent.
A shared backbone extracts features from observations, which are then passed to
separate actor (policy) and critic (value) heads.

Designed for discrete action spaces with 5 HVAC control levels.

Author: Group 6
Date: March 2026
"""

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical
from typing import List, Tuple


class ActorCriticNetwork(nn.Module):
    """
    Shared Actor-Critic Network for PPO with a discrete action space.

    Architecture:
    - Shared backbone: MLP layers that learn a common state representation
    - Actor head:  Linear -> logits over num_actions (sampled via Categorical)
    - Critic head: Linear -> scalar state value V(s)

    The shared backbone encourages the actor and critic to develop a common
    feature representation, which improves sample efficiency relative to
    fully separate networks.
    """

    def __init__(
        self,
        input_dim: int,
        num_actions: int,
        hidden_layers: List[int] = None,
        activation: str = "relu",
    ):
        """
        Initialize the Actor-Critic Network.

        Args:
            input_dim (int): Dimension of the input observation space.
            num_actions (int): Number of discrete actions available.
            hidden_layers (List[int]): Hidden layer sizes for the shared backbone.
                Default: [128, 128]
            activation (str): Activation function for hidden layers ("relu" or "tanh").
                Default: "relu"
        """
        super(ActorCriticNetwork, self).__init__()

        if hidden_layers is None:
            hidden_layers = [128, 128]

        self.input_dim = input_dim
        self.num_actions = num_actions

        # Select activation function
        if activation.lower() == "tanh":
            act_fn = nn.Tanh
        else:
            act_fn = nn.ReLU

        # Shared feature extraction backbone
        backbone_layers = []
        layer_dims = [input_dim] + hidden_layers
        for i in range(len(layer_dims) - 1):
            backbone_layers.append(nn.Linear(layer_dims[i], layer_dims[i + 1]))
            backbone_layers.append(act_fn())
        self.backbone = nn.Sequential(*backbone_layers)

        # Actor head: outputs logits over discrete actions
        self.actor_head = nn.Linear(hidden_layers[-1], num_actions)

        # Critic head: outputs scalar state value
        self.critic_head = nn.Linear(hidden_layers[-1], 1)

        self._initialize_weights()

    def _initialize_weights(self) -> None:
        """
        Initialize network weights using orthogonal initialization.

        Orthogonal initialization is standard for PPO and helps maintain
        gradient magnitudes through deep networks. Smaller gain values are
        used for output layers to keep initial action distributions close
        to uniform and initial value estimates close to zero.
        """
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.orthogonal_(module.weight, gain=np.sqrt(2))
                nn.init.constant_(module.bias, 0.0)

        # Smaller gains for output heads
        nn.init.orthogonal_(self.actor_head.weight, gain=0.01)
        nn.init.orthogonal_(self.critic_head.weight, gain=1.0)

    def forward(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass through both actor and critic heads.

        Args:
            obs (torch.Tensor): Input observations, shape (batch_size, input_dim).

        Returns:
            Tuple[torch.Tensor, torch.Tensor]:
                - action_logits: Unnormalized log-probabilities, shape (batch_size, num_actions).
                - values: Critic state-value estimates, shape (batch_size, 1).
        """
        features = self.backbone(obs)
        action_logits = self.actor_head(features)
        values = self.critic_head(features)
        return action_logits, values

    def get_action(
        self, obs: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Sample an action from the current policy and return diagnostics.

        Used during rollout collection (training mode). Samples stochastically
        from the Categorical distribution defined by the actor logits.

        Args:
            obs (torch.Tensor): Current observation, shape (input_dim,) or
                (batch_size, input_dim).

        Returns:
            Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                - action: Sampled discrete action index.
                - log_prob: Log probability of the sampled action under current policy.
                - value: Critic estimate V(s) for the current observation.
        """
        action_logits, value = self.forward(obs)
        dist = Categorical(logits=action_logits)
        action = dist.sample()
        log_prob = dist.log_prob(action)
        return action, log_prob, value.squeeze(-1)

    def get_greedy_action(self, obs: torch.Tensor) -> torch.Tensor:
        """
        Select the action with the highest probability (greedy exploitation).

        Used during evaluation and deployment. No randomness: always picks
        the action with the highest logit.

        Args:
            obs (torch.Tensor): Current observation, shape (input_dim,) or
                (batch_size, input_dim).

        Returns:
            torch.Tensor: Greedy action index.
        """
        action_logits, _ = self.forward(obs)
        return torch.argmax(action_logits, dim=-1)

    def evaluate_actions(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Re-evaluate a batch of previously collected actions under the current policy.

        Called during the PPO update step. Recomputes log probabilities and values
        under the updated policy parameters so the importance ratio r_t = pi/pi_old
        can be computed.

        Args:
            obs (torch.Tensor): Batch of observations, shape (batch_size, input_dim).
            actions (torch.Tensor): Batch of actions taken, shape (batch_size,).

        Returns:
            Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                - log_probs: Log probabilities of the given actions under current policy,
                    shape (batch_size,).
                - values: Critic value estimates, shape (batch_size,).
                - entropy: Per-sample entropy of the action distribution, shape (batch_size,).
        """
        action_logits, values = self.forward(obs)
        dist = Categorical(logits=action_logits)
        log_probs = dist.log_prob(actions)
        entropy = dist.entropy()
        return log_probs, values.squeeze(-1), entropy

    def get_value(self, obs: torch.Tensor) -> torch.Tensor:
        """
        Get the critic's value estimate V(s) for a given observation.

        Used to compute the bootstrap value for the last state in GAE.

        Args:
            obs (torch.Tensor): Input observation, shape (input_dim,) or
                (batch_size, input_dim).

        Returns:
            torch.Tensor: State value estimate, scalar or shape (batch_size,).
        """
        _, value = self.forward(obs)
        return value.squeeze(-1)
