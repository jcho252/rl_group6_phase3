"""
AISE 4030 - Reinforcement Learning Project Phase 2
Q-Network Architecture Module

This module defines the neural network architecture for the baseline DQN agent.
The network is a multi-layer perceptron (MLP) that maps observations to Q-values
for each discrete action.

Author: Group 6
Date: March 2026
"""

import torch
import torch.nn as nn
from typing import List, Tuple
import numpy as np


class QNetwork(nn.Module):
    """
    Multi-Layer Perceptron (MLP) Q-Network for DQN.
    
    Architecture:
    - Input layer: Observation space dimension (5 for climate control)
    - Hidden layers: Configurable (default [128, 128])
    - Output layer: Action space dimension (5 discrete actions)
    
    The network approximates Q(s, a) - the expected return when taking action 'a'
    in state 's' and following the learned policy thereafter.
    """
    
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_layers: List[int] = None,
        activation: str = "relu",
        output_activation: str = "linear",
    ):
        """
        Initialize the Q-Network.
        
        Args:
            input_dim (int): Dimension of the input observation space.
            output_dim (int): Dimension of the output action space.
            hidden_layers (List[int]): List of hidden layer dimensions.
                Default: [128, 128]
            activation (str): Activation function for hidden layers.
                Options: "relu", "tanh", "sigmoid". Default: "relu"
            output_activation (str): Activation function for output layer.
                Options: "linear" (none), "relu", "tanh". Default: "linear"
        """
        super(QNetwork, self).__init__()
        
        if hidden_layers is None:
            hidden_layers = [128, 128]
        
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.hidden_layers = hidden_layers
        self.activation = activation
        self.output_activation = output_activation
        
        # Build the network layers
        self.layers = nn.ModuleList()
        
        # Input to first hidden layer
        layer_dims = [input_dim] + hidden_layers + [output_dim]
        
        for i in range(len(layer_dims) - 1):
            self.layers.append(nn.Linear(layer_dims[i], layer_dims[i + 1]))
        
        # Select activation function
        if activation.lower() == "relu":
            self.activation_fn = nn.ReLU()
        elif activation.lower() == "tanh":
            self.activation_fn = nn.Tanh()
        elif activation.lower() == "sigmoid":
            self.activation_fn = nn.Sigmoid()
        else:
            raise ValueError(f"Unknown activation function: {activation}")
        
        # Output activation
        if output_activation.lower() == "linear":
            self.output_activation_fn = None  # No activation
        elif output_activation.lower() == "relu":
            self.output_activation_fn = nn.ReLU()
        elif output_activation.lower() == "tanh":
            self.output_activation_fn = nn.Tanh()
        else:
            raise ValueError(f"Unknown output activation: {output_activation}")
        
        # Initialize network weights
        self._initialize_weights()
    
    def _initialize_weights(self) -> None:
        """
        Initialize network weights using Xavier uniform initialization.
        
        This helps prevent vanishing/exploding gradients during training.
        """
        for layer in self.layers:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.constant_(layer.bias, 0.0)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the Q-Network.
        
        Args:
            x (torch.Tensor): Input observations, shape (batch_size, input_dim)
                or (input_dim,) for single observations.
        
        Returns:
            torch.Tensor: Q-values for each action, shape (batch_size, output_dim)
                or (output_dim,) for single observations.
        """
        # Store whether input was batched
        was_single = x.dim() == 1
        if was_single:
            x = x.unsqueeze(0)  # Add batch dimension
        
        # Forward through hidden layers with activation
        for i, layer in enumerate(self.layers[:-1]):
            x = layer(x)
            x = self.activation_fn(x)
        
        # Output layer
        x = self.layers[-1](x)
        
        # Apply output activation if specified
        if self.output_activation_fn is not None:
            x = self.output_activation_fn(x)
        
        # Remove batch dimension if input was single
        if was_single:
            x = x.squeeze(0)
        
        return x
    
    def get_q_values(self, observations: torch.Tensor) -> torch.Tensor:
        """
        Get Q-values for given observations.
        
        Wrapper around forward() for clarity in agent code.
        
        Args:
            observations (torch.Tensor): Batch of observations.
        
        Returns:
            torch.Tensor: Q-values for each state-action pair.
        """
        return self.forward(observations)
    
    def get_best_action(self, observations: torch.Tensor) -> torch.Tensor:
        """
        Select the action with highest Q-value (greedy policy).
        
        Args:
            observations (torch.Tensor): Batch of observations, shape (batch_size, input_dim)
                or (input_dim,) for single observation.
        
        Returns:
            torch.Tensor: Best action indices, shape (batch_size,) or scalar.
        """
        q_values = self.forward(observations)
        
        # Handle single observation
        if q_values.dim() == 1:
            return torch.argmax(q_values, dim=0)
        
        # Handle batch
        return torch.argmax(q_values, dim=1)


class DuelingQNetwork(nn.Module):
    """
    Dueling DQN Network Architecture (for advanced experiments in Phase 3+).
    
    Separates value and advantage streams:
    - Value stream: Estimates V(s) - how good the state is
    - Advantage stream: Estimates A(s, a) - how good each action is
    - Combined: Q(s, a) = V(s) + A(s, a) - mean(A(s, a'))
    
    This improves training stability when many actions have similar values.
    """
    
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_layers: List[int] = None,
        activation: str = "relu",
    ):
        """
        Initialize the Dueling Q-Network.
        
        Args:
            input_dim (int): Dimension of input observation space.
            output_dim (int): Dimension of output action space.
            hidden_layers (List[int]): Hidden layer dimensions.
            activation (str): Activation function for hidden layers.
        """
        super(DuelingQNetwork, self).__init__()
        
        if hidden_layers is None:
            hidden_layers = [128, 128]
        
        self.input_dim = input_dim
        self.output_dim = output_dim
        
        # Select activation function
        if activation.lower() == "relu":
            self.activation_fn = nn.ReLU()
        elif activation.lower() == "tanh":
            self.activation_fn = nn.Tanh()
        else:
            self.activation_fn = nn.ReLU()
        
        # Shared layers (feature extraction)
        shared_layers = [input_dim] + hidden_layers
        self.shared = nn.ModuleList()
        for i in range(len(shared_layers) - 1):
            self.shared.append(nn.Linear(shared_layers[i], shared_layers[i + 1]))
        
        # Value stream
        self.value_fc = nn.Linear(hidden_layers[-1], 128)
        self.value_head = nn.Linear(128, 1)
        
        # Advantage stream
        self.advantage_fc = nn.Linear(hidden_layers[-1], 128)
        self.advantage_head = nn.Linear(128, output_dim)
        
        # Initialize weights
        self._initialize_weights()
    
    def _initialize_weights(self) -> None:
        """Initialize all network weights."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.constant_(module.bias, 0.0)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through Dueling Q-Network.
        
        Args:
            x (torch.Tensor): Input observations.
        
        Returns:
            torch.Tensor: Q-values combining value and advantage streams.
        """
        # Shared feature extraction
        for layer in self.shared:
            x = layer(x)
            x = self.activation_fn(x)
        
        # Value stream
        value = x
        for layer in [self.value_fc]:
            value = layer(value)
            value = self.activation_fn(value)
        value = self.value_head(value)
        
        # Advantage stream
        advantage = x
        for layer in [self.advantage_fc]:
            advantage = layer(advantage)
            advantage = self.activation_fn(advantage)
        advantage = self.advantage_head(advantage)
        
        # Combine: Q = V + (A - mean(A))
        # This helps with learning stability
        q_values = value + (advantage - advantage.mean(dim=-1, keepdim=True))
        
        return q_values
