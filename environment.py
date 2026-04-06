"""
AISE 4030 - Reinforcement Learning Project Phase 2
Smart Building Climate Control Environment Module

This module defines a custom Gymnasium environment that simulates heating and cooling
behavior in a smart building. The environment models thermal dynamics, occupancy variations,
outdoor weather conditions, and time-dependent energy costs.

Author: Group 6
Date: March 2026
"""

import gymnasium as gym
from gymnasium import spaces
import numpy as np
from typing import Tuple, Dict, Any
import math


class SmartBuildingClimateControl(gym.Env):
    """
    Custom Gymnasium environment for smart building HVAC control.

    The agent controls HVAC actions (heating/cooling) to maintain indoor temperature
    within a comfort range [21 C, 24 C] while minimizing energy consumption. The environment
    models thermal inertia, stochastic weather variations, and occupancy-driven heat gains.

    State Space:  [T_indoor, T_outdoor, occupancy, time_of_day, previous_action]
    Action Space: Discrete with 5 levels (Full Cool, Low Cool, Idle, Low Heat, Full Heat)
    """

    metadata = {
        "render_modes": ["human"],
        "render_fps": 30,
    }

    def __init__(self, config: Dict[str, Any] = None):
        """
        Initialize the Smart Building Climate Control environment.

        Args:
            config (Dict[str, Any]): Configuration dictionary containing environment parameters.
                If None, default parameters are used.
        """
        super().__init__()

        # Load configuration
        self.config = config or self._get_default_config()

        # Environment parameters
        self.simulation_step_size = self.config["environment"]["simulation_step_size"]
        self.episode_duration = self.config["environment"]["episode_duration"]
        self.steps_per_episode = int(self.episode_duration / self.simulation_step_size)

        # State space configuration
        self.state_bounds = self.config["environment"]["state"]["state_bounds"]
        self.observation_shape = self.config["environment"]["state"]["observation_shape"]

        # Action space: Discrete (5 levels mapped to continuous values)
        self.action_mapping = {
            0: -1.0,    # Full Cool
            1: -0.5,    # Low Cool
            2:  0.0,    # Idle
            3:  0.5,    # Low Heat
            4:  1.0,    # Full Heat
        }
        self.action_space = spaces.Discrete(5)

        # Observation space: Box with 5 continuous values
        low = np.array([
            self.state_bounds["indoor_temp"][0],
            self.state_bounds["outdoor_temp"][0],
            self.state_bounds["occupancy"][0],
            self.state_bounds["time"][0],
            self.state_bounds["prev_action"][0],
        ], dtype=np.float32)

        high = np.array([
            self.state_bounds["indoor_temp"][1],
            self.state_bounds["outdoor_temp"][1],
            self.state_bounds["occupancy"][1],
            self.state_bounds["time"][1],
            self.state_bounds["prev_action"][1],
        ], dtype=np.float32)

        self.observation_space = spaces.Box(
            low=low, high=high, shape=tuple(self.observation_shape), dtype=np.float32
        )

        # Reward function parameters
        self.comfort_min = self.config["environment"]["reward"]["comfort_min"]
        self.comfort_max = self.config["environment"]["reward"]["comfort_max"]
        self.comfort_setpoint = self.config["environment"]["reward"]["comfort_setpoint"]
        self.w_soft = self.config["environment"]["reward"]["w_soft"]
        self.w_hard = self.config["environment"]["reward"]["w_hard"]
        self.w_energy = self.config["environment"]["reward"]["w_energy"]
        self.w_smoothness = self.config["environment"]["reward"]["w_smoothness"]

        # Discount factor
        self.gamma = self.config["environment"]["gamma"]

        # Stochasticity parameters
        self.outdoor_temp_noise = self.config["environment"]["stochasticity"]["outdoor_temp_noise"]
        self.occupancy_randomness = self.config["environment"]["stochasticity"]["occupancy_randomness"]
        self.hvac_efficiency_noise = self.config["environment"]["stochasticity"]["hvac_efficiency_noise"]

        # Initialize state
        self.current_step = 0
        self.T_indoor = 22.0
        self.T_outdoor = self._get_outdoor_temperature(0.0)
        self.previous_action = 0.0

        # Episode metric tracking
        self.episode_cumulative_reward = 0.0
        self.comfort_violations = 0
        self.energy_cost = 0.0

    def _get_default_config(self) -> Dict[str, Any]:
        """
        Provide default configuration if none is supplied.

        Returns:
            Dict[str, Any]: Default configuration dictionary.
        """
        return {
            "environment": {
                "simulation_step_size": 300,
                "episode_duration": 86400,
                "state": {
                    "observation_shape": [5],
                    "state_bounds": {
                        "indoor_temp": [15.0, 30.0],
                        "outdoor_temp": [-10.0, 40.0],
                        "occupancy": [0.0, 1.0],
                        "time": [0.0, 1.0],
                        "prev_action": [-1.0, 1.0],
                    },
                },
                "reward": {
                    "comfort_min": 21.0,
                    "comfort_max": 24.0,
                    "comfort_setpoint": 22.5,
                    "w_soft": 1.0,
                    "w_hard": 10.0,
                    "w_energy": 1.0,
                    "w_smoothness": 0.5,
                },
                "stochasticity": {
                    "outdoor_temp_noise": 0.5,
                    "occupancy_randomness": 0.1,
                    "hvac_efficiency_noise": 0.05,
                },
                "gamma": 0.99,
            }
        }

    def _get_outdoor_temperature(self, normalized_time: float) -> float:
        """
        Generate outdoor temperature based on time of day with sinusoidal variation.

        Models a typical daily temperature cycle: coolest around 6am, warmest around 2pm.

        Args:
            normalized_time (float): Normalized time [0, 1] representing fraction of day elapsed.

        Returns:
            float: Outdoor temperature in degrees Celsius.
        """
        base_temp = 20.0
        amplitude = 10.0
        hour = normalized_time * 24.0
        outdoor_temp = base_temp + amplitude * math.sin(2 * math.pi * (hour - 6) / 24.0)
        noise = np.random.normal(0, self.outdoor_temp_noise)
        return outdoor_temp + noise

    def _get_occupancy_level(self, normalized_time: float) -> float:
        """
        Generate occupancy level based on time of day.

        Low occupancy at night, medium during morning/evening transitions,
        high during business hours. Noise reflects real-world variation.

        Args:
            normalized_time (float): Normalized time [0, 1].

        Returns:
            float: Occupancy level in [0, 1].
        """
        hour = normalized_time * 24.0
        if 22.0 <= hour or hour < 6.0:
            base_occ = 0.1   # Night: low occupancy
        elif 9.0 <= hour < 18.0:
            base_occ = 0.8   # Business hours: high occupancy
        else:
            base_occ = 0.4   # Transition periods: medium occupancy

        noise = np.random.normal(0, self.occupancy_randomness)
        occupancy = np.clip(base_occ + noise, 0.0, 1.0)
        return occupancy

    def _get_current_energy_price(self, normalized_time: float) -> float:
        """
        Get current energy price based on time-of-use pricing.

        Three pricing tiers match the config.yaml pricing profile:
        off-peak (midnight-6am), mid-peak (6-9am and 9pm-midnight), peak (9am-9pm).

        Args:
            normalized_time (float): Normalized time [0, 1].

        Returns:
            float: Energy price in $/kWh.
        """
        hour = int(normalized_time * 24.0)

        if 0 <= hour < 6:
            return 0.10   # Off-peak (midnight to 6am)
        elif 6 <= hour < 9 or 21 <= hour < 24:
            return 0.15   # Mid-peak (6-9am and 9pm-midnight)
        else:
            return 0.25   # Peak (9am to 9pm)

    def _update_indoor_temperature(self, action_continuous: float, occupancy: float) -> float:
        """
        Update indoor temperature based on HVAC action, outdoor temperature, and occupancy.

        Uses a first-order RC thermal model with a time constant of approximately 2 hours.
        Internal heat gains from occupancy and HVAC power are balanced against building
        envelope heat loss to compute the net temperature change per time step.

        Args:
            action_continuous (float): Continuous HVAC action in [-1, 1].
                Negative values cool, positive values heat, zero is idle.
            occupancy (float): Current occupancy level in [0, 1].

        Returns:
            float: Updated indoor temperature in degrees Celsius.
        """
        # Internal heat gain from occupancy (5 people baseline, ~100W each)
        internal_heat_gain = occupancy * 100.0 * 5.0

        # HVAC power with efficiency noise
        hvac_power = action_continuous * 5000.0  # Max 5 kW
        hvac_noise = np.random.normal(1.0, self.hvac_efficiency_noise)
        hvac_power *= hvac_noise

        # Building envelope heat transfer (proportional to indoor-outdoor difference)
        envelope_conductance = 100.0  # W/C
        heat_loss = envelope_conductance * (self.T_indoor - self.T_outdoor)

        # Net heat flow and resulting temperature change (RC thermal model)
        net_heat_flow = internal_heat_gain + hvac_power - heat_loss
        thermal_capacity = 500000.0  # J/C
        dT = (net_heat_flow / thermal_capacity) * self.simulation_step_size

        new_temperature = np.clip(self.T_indoor + dT, 10.0, 35.0)
        return new_temperature

    def _calculate_reward(self, temperature: float, action_continuous: float) -> float:
        """
        Calculate the step reward based on comfort, energy usage, and action smoothness.

        Implements the reward function from the Phase 1 MDP formulation:
            r_t = -(w_soft * C_soft + w_hard * C_hard + w_e * price(t) * |a_t| + w_s * |a_t - a_{t-1}|)

        Where:
            C_soft = (T_in - T_set)^2                              (soft quadratic comfort penalty)
            C_hard = max(0, 21 - T_in) + max(0, T_in - 24)        (linear hard violation penalty)

        Args:
            temperature (float): Current indoor temperature in degrees Celsius.
            action_continuous (float): Continuous HVAC action in [-1, 1].

        Returns:
            float: Step reward (negative value; higher is better).
        """
        # Soft comfort penalty: quadratic deviation from setpoint (always active)
        c_soft = (temperature - self.comfort_setpoint) ** 2

        # Hard violation penalty: linear distance outside comfort zone
        # Matches Phase 1 formula: C_hard = max(0, 21 - T_in) + max(0, T_in - 24)
        c_hard = max(0, self.comfort_min - temperature) + max(0, temperature - self.comfort_max)

        # Energy penalty scaled by time-of-use electricity price
        normalized_time = self.current_step / self.steps_per_episode
        price = self._get_current_energy_price(normalized_time)
        energy_penalty = price * abs(action_continuous)

        # Smoothness penalty to discourage rapid HVAC switching
        smoothness_penalty = abs(action_continuous - self.previous_action)

        reward = -(
            self.w_soft * c_soft +
            self.w_hard * c_hard +
            self.w_energy * energy_penalty +
            self.w_smoothness * smoothness_penalty
        )

        return float(reward)

    def reset(self, seed: int = None, options: Dict = None) -> Tuple[np.ndarray, Dict]:
        """
        Reset the environment to an initial state for a new episode.

        Args:
            seed (int): Random seed for reproducibility.
            options (Dict): Additional options (unused).

        Returns:
            Tuple[np.ndarray, Dict]: Initial observation vector and an empty info dictionary.
        """
        super().reset(seed=seed)

        self.current_step = 0
        self.T_indoor = np.random.uniform(20.0, 25.0)
        self.T_outdoor = self._get_outdoor_temperature(0.0)
        self.previous_action = 0.0

        self.episode_cumulative_reward = 0.0
        self.comfort_violations = 0
        self.energy_cost = 0.0

        observation = self._get_observation()
        return observation, {}

    def _get_observation(self) -> np.ndarray:
        """
        Construct the current observation vector from environment state variables.

        Returns:
            np.ndarray: Observation vector [T_in, T_out, occ, time, a_{t-1}], dtype float32.
        """
        normalized_time = self.current_step / self.steps_per_episode
        occupancy = self._get_occupancy_level(normalized_time)

        observation = np.array([
            self.T_indoor,
            self.T_outdoor,
            occupancy,
            normalized_time,
            self.previous_action,
        ], dtype=np.float32)

        return observation

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """
        Execute one environment step given a discrete action.

        Args:
            action (int): Discrete action index (0 = Full Cool, 1 = Low Cool,
                2 = Idle, 3 = Low Heat, 4 = Full Heat).

        Returns:
            Tuple[np.ndarray, float, bool, bool, Dict]:
                - observation: Next state vector.
                - reward: Step reward.
                - terminated: Always False (no natural terminal state).
                - truncated: True when episode length is reached.
                - info: Dictionary with diagnostic metrics.
        """
        action_continuous = self.action_mapping[action]

        normalized_time = self.current_step / self.steps_per_episode
        self.T_outdoor = self._get_outdoor_temperature(normalized_time)
        occupancy = self._get_occupancy_level(normalized_time)

        self.T_indoor = self._update_indoor_temperature(action_continuous, occupancy)

        reward = self._calculate_reward(self.T_indoor, action_continuous)

        self.episode_cumulative_reward += reward
        if self.T_indoor < self.comfort_min or self.T_indoor > self.comfort_max:
            self.comfort_violations += 1

        price = self._get_current_energy_price(normalized_time)
        self.energy_cost += price * abs(action_continuous)

        self.previous_action = action_continuous
        self.current_step += 1

        terminated = False
        truncated = self.current_step >= self.steps_per_episode

        observation = self._get_observation()

        info = {
            "temperature": self.T_indoor,
            "cumulative_reward": self.episode_cumulative_reward,
            "comfort_violation": int(
                self.T_indoor < self.comfort_min or self.T_indoor > self.comfort_max
            ),
            "energy_cost": self.energy_cost,
            "step": self.current_step,
        }

        return observation, reward, terminated, truncated, info

    def render(self) -> None:
        """
        Render the current environment state.

        Not implemented for Phase 2; placeholder for visualization in Phase 3.
        """
        pass

    def close(self) -> None:
        """
        Clean up environment resources.
        """
        pass
