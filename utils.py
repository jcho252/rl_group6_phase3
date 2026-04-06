"""
AISE 4030 - Reinforcement Learning Project Phase 3
Utility Functions Module

This module provides utility functions for configuration loading, plotting results,
logging metrics, and other common operations across the project.

Author: Group 6
Date: March 2026
"""

import csv
import json
import logging
import os

import matplotlib.pyplot as plt
import numpy as np
import yaml
from typing import Any, Dict, List


def load_config(config_path: str) -> Dict[str, Any]:
    """
    Load configuration from a YAML file.

    Args:
        config_path (str): Path to the configuration YAML file.

    Returns:
        Dict[str, Any]: Parsed configuration dictionary.

    Raises:
        FileNotFoundError: If the config file does not exist.
        yaml.YAMLError: If YAML parsing fails.
    """
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    return config


def save_config(config: Dict[str, Any], config_path: str) -> None:
    """
    Save a configuration dictionary to a YAML file.

    Args:
        config (Dict[str, Any]): Configuration dictionary to save.
        config_path (str): Destination file path.
    """
    parent_dir = os.path.dirname(config_path)
    if parent_dir:
        os.makedirs(parent_dir, exist_ok=True)

    with open(config_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False, sort_keys=False)


def setup_logging(log_dir: str = "logs", log_file: str = "training.log") -> logging.Logger:
    """
    Set up file and console logging.

    Args:
        log_dir (str): Directory to write log files.
        log_file (str): Log file name.

    Returns:
        logging.Logger: Configured logger instance.
    """
    os.makedirs(log_dir, exist_ok=True)

    logger = logging.getLogger(__name__)
    logger.setLevel(logging.INFO)

    fh = logging.FileHandler(os.path.join(log_dir, log_file))
    fh.setLevel(logging.INFO)

    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)

    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    fh.setFormatter(formatter)
    ch.setFormatter(formatter)

    logger.addHandler(fh)
    logger.addHandler(ch)

    return logger


def plot_training_results(
    episodes: List[int],
    rewards: List[float],
    losses: List[float],
    output_dir: str = "dqn_results",
) -> None:
    """
    Plot training rewards and Q-losses over episodes and save to disk.

    Args:
        episodes (List[int]): Episode numbers for the x-axis.
        rewards (List[float]): Cumulative episode rewards.
        losses (List[float]): Average Q-loss per episode.
        output_dir (str): Directory to save the output figure.
    """
    os.makedirs(output_dir, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].plot(episodes, rewards, 'b-', linewidth=2)
    axes[0].set_xlabel('Episode')
    axes[0].set_ylabel('Cumulative Reward')
    axes[0].set_title('Training Reward per Episode')
    axes[0].grid(True, alpha=0.3)

    if losses:
        axes[1].plot(episodes[:len(losses)], losses, 'r-', linewidth=2)
        axes[1].set_xlabel('Episode')
        axes[1].set_ylabel('Q-Loss (MSE)')
        axes[1].set_title('Training Loss per Episode')
        axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'training_curves.png'), dpi=100)
    plt.close()


def plot_temperature_profile(
    temperatures: List[float],
    comfort_min: float = 21.0,
    comfort_max: float = 24.0,
    output_dir: str = "dqn_results",
    filename: str = "temperature_profile.png",
) -> None:
    """
    Plot indoor temperature over an episode with comfort zone shading.

    Args:
        temperatures (List[float]): Indoor temperature at each time step.
        comfort_min (float): Lower bound of the comfort zone in degrees Celsius.
        comfort_max (float): Upper bound of the comfort zone in degrees Celsius.
        output_dir (str): Directory to save the output figure.
        filename (str): Output filename.
    """
    os.makedirs(output_dir, exist_ok=True)

    fig, ax = plt.subplots(figsize=(12, 6))

    ax.plot(temperatures, 'b-', linewidth=2, label='Indoor Temperature')
    ax.axhline(comfort_min, color='g', linestyle='--', linewidth=2, label='Comfort Min')
    ax.axhline(comfort_max, color='r', linestyle='--', linewidth=2, label='Comfort Max')
    ax.fill_between(
        range(len(temperatures)), comfort_min, comfort_max,
        alpha=0.2, color='green', label='Comfort Zone'
    )

    ax.set_xlabel('Time Step')
    ax.set_ylabel('Temperature (C)')
    ax.set_title('Indoor Temperature Profile (Single Episode)')
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, filename), dpi=100)
    plt.close()


def plot_hvac_actions(
    actions: List[int],
    action_mapping: Dict[int, str] = None,
    output_dir: str = "dqn_results",
    filename: str = "hvac_actions.png",
) -> None:
    """
    Plot discrete HVAC actions taken over an episode as a bar chart.

    Args:
        actions (List[int]): Sequence of discrete action indices (0-4).
        action_mapping (Dict[int, str]): Optional mapping from action index to label string.
        output_dir (str): Directory to save the output figure.
        filename (str): Output filename.
    """
    if action_mapping is None:
        action_mapping = {
            0: "Full Cool",
            1: "Low Cool",
            2: "Idle",
            3: "Low Heat",
            4: "Full Heat",
        }

    os.makedirs(output_dir, exist_ok=True)

    fig, ax = plt.subplots(figsize=(12, 6))

    colors = ['blue', 'cyan', 'gray', 'orange', 'red']
    color_list = [colors[a] for a in actions]

    ax.bar(range(len(actions)), actions, color=color_list, alpha=0.7)
    ax.set_xlabel('Time Step')
    ax.set_ylabel('Action Index')
    ax.set_title('HVAC Actions Over Episode')
    ax.set_ylim(-0.5, 4.5)
    ax.set_yticks([0, 1, 2, 3, 4])
    ax.set_yticklabels(['Full Cool', 'Low Cool', 'Idle', 'Low Heat', 'Full Heat'])
    ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, filename), dpi=100)
    plt.close()


def save_training_history(
    history: Dict[str, List],
    output_dir: str = "dqn_results",
    filename: str = "training_history.json",
) -> None:
    """
    Save training history to a JSON file, converting numpy types to native Python.

    Args:
        history (Dict[str, List]): Training history with lists of scalar values.
        output_dir (str): Directory to save the output file.
        filename (str): Output filename.
    """
    os.makedirs(output_dir, exist_ok=True)

    json_history = {}
    for key, values in history.items():
        if not values:
            json_history[key] = values
            continue
        if isinstance(values[0], np.ndarray):
            json_history[key] = [v.tolist() for v in values]
        elif isinstance(values[0], (np.integer, np.floating)):
            json_history[key] = [float(v) for v in values]
        else:
            json_history[key] = values

    with open(os.path.join(output_dir, filename), 'w') as f:
        json.dump(json_history, f, indent=2)


def load_training_history(filepath: str) -> Dict[str, List]:
    """
    Load training history from a JSON file.

    Args:
        filepath (str): Path to the training history JSON file.

    Returns:
        Dict[str, List]: Training history dictionary.
    """
    with open(filepath, 'r') as f:
        history = json.load(f)

    return history


def compute_moving_average(values: List[float], window_size: int = 10) -> List[float]:
    """
    Compute a sliding-window moving average over a list of values.

    Args:
        values (List[float]): Input values.
        window_size (int): Number of steps to average over.

    Returns:
        List[float]: Moving average values, same length as input.
    """
    ma = []
    for i in range(len(values)):
        start = max(0, i - window_size + 1)
        ma.append(float(np.mean(values[start:i + 1])))

    return ma


def normalize_observations(
    observations: np.ndarray,
    obs_min: np.ndarray,
    obs_max: np.ndarray,
) -> np.ndarray:
    """
    Normalize observations to the [-1, 1] range using min-max scaling.

    Args:
        observations (np.ndarray): Raw observation array.
        obs_min (np.ndarray): Per-dimension minimum values.
        obs_max (np.ndarray): Per-dimension maximum values.

    Returns:
        np.ndarray: Normalized observations clipped to [-1, 1].
    """
    normalized = 2.0 * (observations - obs_min) / (obs_max - obs_min + 1e-8) - 1.0
    return np.clip(normalized, -1.0, 1.0)


def denormalize_observations(
    normalized: np.ndarray,
    obs_min: np.ndarray,
    obs_max: np.ndarray,
) -> np.ndarray:
    """
    Reverse min-max normalization to recover original observation scale.

    Args:
        normalized (np.ndarray): Normalized observations in [-1, 1].
        obs_min (np.ndarray): Per-dimension minimum values used during normalization.
        obs_max (np.ndarray): Per-dimension maximum values used during normalization.

    Returns:
        np.ndarray: Observations in original scale.
    """
    return (normalized + 1.0) / 2.0 * (obs_max - obs_min) + obs_min


def set_seed(seed: int) -> None:
    """
    Set random seeds across numpy and PyTorch for reproducible results.

    Args:
        seed (int): Integer seed value.
    """
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def save_metrics_csv(history: Dict[str, List], filepath: str) -> None:
    """
    Save training history to a CSV file for Phase 3 logging requirements.

    Writes one row per episode with all logged metric columns. The CSV can be
    loaded later for plotting without rerunning training.

    Args:
        history (Dict[str, List]): Training history dictionary where each key is
            a metric name and each value is a list of per-episode scalars.
        filepath (str): Destination CSV file path (e.g., "dqn_results/training_metrics.csv").
    """
    parent = os.path.dirname(filepath)
    if parent:
        os.makedirs(parent, exist_ok=True)

    if not history:
        return

    keys = list(history.keys())
    num_rows = len(history[keys[0]])

    with open(filepath, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        for i in range(num_rows):
            row = {}
            for k in keys:
                val = history[k][i]
                # Convert numpy scalars to native Python for CSV serialization
                if hasattr(val, "item"):
                    val = val.item()
                row[k] = val
            writer.writerow(row)


def _smooth(values: List[float], window: int = 50) -> np.ndarray:
    """
    Apply a centered rolling mean to a list of values.

    Args:
        values (List[float]): Raw per-episode metric values.
        window (int): Rolling window size. Default: 50

    Returns:
        np.ndarray: Smoothed values, same length as input.
    """
    arr = np.array(values, dtype=np.float64)
    smoothed = np.zeros_like(arr)
    for i in range(len(arr)):
        start = max(0, i - window + 1)
        smoothed[i] = arr[start : i + 1].mean()
    return smoothed


def _rolling_std(values: List[float], window: int = 50) -> np.ndarray:
    """
    Compute a rolling standard deviation for variance shading on plots.

    Args:
        values (List[float]): Raw per-episode metric values.
        window (int): Rolling window size. Default: 50

    Returns:
        np.ndarray: Rolling standard deviation, same length as input.
    """
    arr = np.array(values, dtype=np.float64)
    stds = np.zeros_like(arr)
    for i in range(len(arr)):
        start = max(0, i - window + 1)
        stds[i] = arr[start : i + 1].std()
    return stds


def plot_comparison_curves(
    dqn_history: Dict[str, List],
    ppo_history: Dict[str, List],
    output_dir: str = "comparison_results",
    smooth_window: int = 50,
) -> None:
    """
    Generate all four Phase 3 comparison plots and save them to output_dir.

    Produces the following figures:
        1. reward_comparison.png   — Smoothed reward curves for both agents overlaid,
                                     with shaded variance bands (learning speed + stability).
        2. loss_comparison.png     — Smoothed loss curves for both agents overlaid
                                     (DQN: Q-loss; PPO: actor loss + critic loss).
        3. exploration_schedule.png — DQN epsilon and PPO entropy coefficient over episodes.
        4. episode_length.png       — Episode length over training for both agents.

    All plots follow Phase 3 visualization standards:
        - Raw data shown as faint background; smoothed curve overlaid in solid color.
        - DQN in blue, PPO in orange throughout.
        - Labeled axes with units, legend, grid, consistent font size.

    Args:
        dqn_history (Dict[str, List]): Training history loaded from dqn_results/training_history.json.
        ppo_history (Dict[str, List]): Training history loaded from ppo_results/training_history.json.
        output_dir (str): Directory to save the output figures.
        smooth_window (int): Rolling window size for smoothing. Default: 50
    """
    os.makedirs(output_dir, exist_ok=True)

    dqn_eps = dqn_history.get("episodes", list(range(len(dqn_history.get("rewards", [])))))
    ppo_eps = ppo_history.get("episodes", list(range(len(ppo_history.get("rewards", [])))))

    plt.rcParams.update({"font.size": 12})

    # Plot 1: Reward comparison (learning speed + stability/variance)      #
    fig, ax = plt.subplots(figsize=(12, 6))

    dqn_r = dqn_history.get("rewards", [])
    ppo_r = ppo_history.get("rewards", [])

    if dqn_r:
        dqn_smooth = _smooth(dqn_r, smooth_window)
        dqn_std    = _rolling_std(dqn_r, smooth_window)
        ax.fill_between(
            dqn_eps,
            dqn_smooth - dqn_std,
            dqn_smooth + dqn_std,
            alpha=0.15, color="blue",
        )
        ax.plot(dqn_eps, dqn_r, color="blue", alpha=0.15, linewidth=0.8)
        ax.plot(dqn_eps, dqn_smooth, color="blue", linewidth=2.0, label="DQN (smoothed)")

    if ppo_r:
        ppo_smooth = _smooth(ppo_r, smooth_window)
        ppo_std    = _rolling_std(ppo_r, smooth_window)
        ax.fill_between(
            ppo_eps,
            ppo_smooth - ppo_std,
            ppo_smooth + ppo_std,
            alpha=0.15, color="orange",
        )
        ax.plot(ppo_eps, ppo_r, color="orange", alpha=0.15, linewidth=0.8)
        ax.plot(ppo_eps, ppo_smooth, color="orange", linewidth=2.0, label="PPO (smoothed)")

    ax.set_xlabel("Episode")
    ax.set_ylabel("Cumulative Reward")
    ax.set_title("Training Reward Comparison: DQN vs PPO")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "reward_comparison.png"), dpi=150)
    plt.close()

    # Plot 2: Loss convergence                                            #
    fig, ax = plt.subplots(figsize=(12, 6))

    dqn_loss = dqn_history.get("q_losses", [])
    ppo_actor = ppo_history.get("actor_losses", [])
    ppo_critic = ppo_history.get("critic_losses", [])

    if dqn_loss:
        dqn_ls = _smooth(dqn_loss, smooth_window)
        ax.plot(dqn_eps, dqn_loss, color="blue", alpha=0.15, linewidth=0.8)
        ax.plot(dqn_eps, dqn_ls, color="blue", linewidth=2.0, label="DQN Q-Loss (smoothed)")

    if ppo_actor:
        ppo_as = _smooth(ppo_actor, smooth_window)
        ax.plot(ppo_eps, ppo_actor, color="orange", alpha=0.15, linewidth=0.8)
        ax.plot(ppo_eps, ppo_as, color="orange", linewidth=2.0, label="PPO Actor Loss (smoothed)")

    if ppo_critic:
        ppo_cs = _smooth(ppo_critic, smooth_window)
        ax.plot(ppo_eps, ppo_critic, color="red", alpha=0.15, linewidth=0.8)
        ax.plot(ppo_eps, ppo_cs, color="red", linewidth=2.0, label="PPO Critic Loss (smoothed)")

    ax.set_xlabel("Episode")
    ax.set_ylabel("Loss")
    ax.set_title("Training Loss Comparison: DQN vs PPO")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "loss_comparison.png"), dpi=150)
    plt.close()

    # Plot 3: Exploration schedule                                         #
    fig, ax1 = plt.subplots(figsize=(12, 6))
    ax2 = ax1.twinx()

    dqn_eps_vals  = dqn_history.get("epsilons", [])
    ppo_ent_coefs = ppo_history.get("entropy_coefs", [])

    if dqn_eps_vals:
        ax1.plot(dqn_eps, dqn_eps_vals, color="blue", linewidth=2.0, label="DQN Epsilon")
        ax1.set_ylabel("DQN Epsilon", color="blue")
        ax1.tick_params(axis="y", labelcolor="blue")

    if ppo_ent_coefs:
        ax2.plot(ppo_eps, ppo_ent_coefs, color="orange", linewidth=2.0,
                 linestyle="--", label="PPO Entropy Coef")
        ax2.set_ylabel("PPO Entropy Coefficient", color="orange")
        ax2.tick_params(axis="y", labelcolor="orange")

    ax1.set_xlabel("Episode")
    ax1.set_title("Exploration Schedule: DQN Epsilon vs PPO Entropy Coefficient")
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right")
    ax1.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "exploration_schedule.png"), dpi=150)
    plt.close()

    # Plot 4: Episode length                                               #
    fig, ax = plt.subplots(figsize=(12, 6))

    dqn_lens = dqn_history.get("episode_lengths", [])
    ppo_lens = ppo_history.get("episode_lengths", [])

    if dqn_lens:
        dqn_ls = _smooth(dqn_lens, smooth_window)
        ax.plot(dqn_eps, dqn_lens, color="blue", alpha=0.15, linewidth=0.8)
        ax.plot(dqn_eps, dqn_ls, color="blue", linewidth=2.0, label="DQN (smoothed)")

    if ppo_lens:
        ppo_ls = _smooth(ppo_lens, smooth_window)
        ax.plot(ppo_eps, ppo_lens, color="orange", alpha=0.15, linewidth=0.8)
        ax.plot(ppo_eps, ppo_ls, color="orange", linewidth=2.0, label="PPO (smoothed)")

    ax.set_xlabel("Episode")
    ax.set_ylabel("Episode Length (steps)")
    ax.set_title("Episode Length Comparison: DQN vs PPO")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "episode_length.png"), dpi=150)
    plt.close()

    print(f"Saved: reward_comparison.png, loss_comparison.png, "
          f"exploration_schedule.png, episode_length.png")
