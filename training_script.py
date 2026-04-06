"""
AISE 4030 - Reinforcement Learning Project Phase 3
Training Script - Main Entry Point

Main entry point for training DQN (baseline) and PPO (advanced) agents on the
Smart Building Climate Control environment, and for generating comparison plots
after both agents have been trained.

Usage:
    python training_script.py --algo dqn      # Train DQN baseline
    python training_script.py --algo ppo      # Train PPO advanced
    python training_script.py --compare       # Generate comparison plots
    python training_script.py                 # Default: train DQN

Author: Group 6
Date: March 2026
"""

import argparse
import os

try:
    import torch
except ImportError:
    torch = None

from environment import SmartBuildingClimateControl

try:
    from dqn_agent import DQNAgent
except ImportError:
    DQNAgent = None

try:
    from ppo_agent import PPOAgent
except ImportError:
    PPOAgent = None

from utils import (
    load_config,
    save_config,
    set_seed,
    save_training_history,
    save_metrics_csv,
    plot_training_results,
    plot_comparison_curves,
)


# Environment info (Task 1 from Phase 2 — preserved for Phase 3)

def print_environment_info(env, device_str: str) -> None:
    """
    Print environment configuration and API verification output.

    Confirms state space, action space, device, and that at least one
    environment step executes correctly. Required output for Phase 2 Task 1.

    Args:
        env: The environment instance.
        device_str (str): Device being used for computation.
    """
    print("AISE 4030 - Reinforcement Learning Project Phase 3")
    print("Smart Building Climate Control - Group 6")
    print()

    print("Observation (State) Space:")
    print(f"  Type:  {type(env.observation_space).__name__}")
    print(f"  Shape: {env.observation_space.shape}")
    print(f"  Dtype: {env.observation_space.dtype}")
    print(f"  Low:   {env.observation_space.low}")
    print(f"  High:  {env.observation_space.high}")
    print()
    print("  State variables:")
    print(f"    [0] Indoor temperature (T_in):   [{env.observation_space.low[0]:.1f}, {env.observation_space.high[0]:.1f}] C")
    print(f"    [1] Outdoor temperature (T_out): [{env.observation_space.low[1]:.1f}, {env.observation_space.high[1]:.1f}] C")
    print(f"    [2] Occupancy level:             [{env.observation_space.low[2]:.2f}, {env.observation_space.high[2]:.2f}]")
    print(f"    [3] Time of day (normalized):    [{env.observation_space.low[3]:.2f}, {env.observation_space.high[3]:.2f}]")
    print(f"    [4] Previous action:             [{env.observation_space.low[4]:.2f}, {env.observation_space.high[4]:.2f}]")
    print()

    print("Action Space:")
    print(f"  Type:    {type(env.action_space).__name__}")
    print(f"  Actions: {env.action_space.n}")
    print()
    print("  Action mapping:")
    action_names = {0: "Full Cool", 1: "Low Cool", 2: "Idle", 3: "Low Heat", 4: "Full Heat"}
    action_vals  = {0: -1.0, 1: -0.5, 2: 0.0, 3: 0.5, 4: 1.0}
    for idx, name in action_names.items():
        print(f"    {idx}: {name:<12} (a = {action_vals[idx]:4.1f})")
    print()

    print(f"Computation device: {device_str}")
    if device_str == "cuda" and torch is not None and torch.cuda.is_available():
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
        print(f"  Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
    print()

    print("Environment parameters:")
    print(f"  Comfort range:   [{env.comfort_min}, {env.comfort_max}] C")
    print(f"  Comfort target:  {env.comfort_setpoint} C")
    print(f"  Discount factor: {env.gamma}")
    print(f"  Episode length:  {env.episode_duration} s ({env.episode_duration // 3600} hours)")
    print(f"  Step size:       {env.simulation_step_size} s ({env.simulation_step_size // 60} minutes)")
    print(f"  Steps/episode:   {env.steps_per_episode}")
    print()

    print("Reward function weights:")
    print(f"  Soft comfort penalty (w_soft):   {env.w_soft}")
    print(f"  Hard violation penalty (w_hard): {env.w_hard}")
    print(f"  Energy penalty (w_energy):       {env.w_energy}")
    print(f"  Smoothness penalty (w_smooth):   {env.w_smoothness}")
    print()

    observation, _ = env.reset()
    print("Environment verification:")
    print(f"  Initial observation shape: {observation.shape}")
    print(f"  Initial observation: {observation}")
    action = env.action_space.sample()
    next_obs, reward, _, _, _ = env.step(action)
    print(f"  Test step: action {action} ({action_names[action]}), reward = {reward:.4f}")
    print(f"  Next observation shape: {next_obs.shape}")
    print()
    print("Environment ready for training.")
    print()


# DQN Training

def train_dqn(config_path: str = "config.yaml") -> None:
    """
    Train the DQN baseline agent and save metrics to dqn_results/.

    Logs episode reward, Q-loss, epsilon, and buffer size every episode.
    Saves training history as both JSON and CSV. Runs periodic evaluation
    and saves model checkpoints.

    Args:
        config_path (str): Path to the configuration YAML file.
    """
    config = load_config(config_path)
    seed = config.get("training", {}).get("seed", 42)
    set_seed(seed)

    results_dir = config.get("dqn_paths", {}).get("results_dir", "dqn_results")
    models_dir  = config.get("dqn_paths", {}).get("models_dir",  "dqn_results/models")
    for d in [results_dir, models_dir,
              os.path.join(results_dir, "logs"),
              os.path.join(results_dir, "data")]:
        os.makedirs(d, exist_ok=True)

    env = SmartBuildingClimateControl(config)

    device_cfg = config.get("training", {}).get("device", "auto")
    if torch is None:
        device_str = "cpu"
    elif device_cfg == "auto":
        if torch.cuda.is_available():
            device_str = "cuda"
        elif torch.backends.mps.is_available():
            device_str = "mps"
        else:
            device_str = "cpu"
    else:
        device_str = device_cfg

    print_environment_info(env, device_str)

    if torch is None or DQNAgent is None:
        print("PyTorch or DQNAgent not available. Exiting.")
        env.close()
        return

    agent = DQNAgent(
        observation_space_shape=env.observation_space.shape,
        action_space_size=env.action_space.n,
        config=config,
        device=device_str,
    )

    print("DQN agent initialized:")
    print(f"  Device:         {device_str}")
    print(f"  Learning rate:  {config['dqn']['learning_rate']}")
    print(f"  Epsilon:        {config['dqn']['epsilon_start']} -> {config['dqn']['epsilon_end']}")
    print(f"  Replay buffer:  {config['dqn']['replay_buffer_size']}")
    print(f"  Batch size:     {config['dqn']['batch_size']}")
    print()

    train_cfg = config.get("training", {})
    num_episodes      = train_cfg.get("num_episodes", 500)
    max_steps         = train_cfg.get("max_steps_per_episode", 288)
    eval_frequency    = train_cfg.get("eval_frequency", 50)
    eval_episodes     = train_cfg.get("eval_episodes", 50)
    save_frequency    = train_cfg.get("save_frequency", 50)

    print(f"Starting DQN training: {num_episodes} episodes, {max_steps} steps/episode")
    print()

    history = {
        "episodes": [],
        "rewards": [],
        "q_losses": [],
        "epsilons": [],
        "episode_lengths": [],
        "buffer_sizes": [],
    }

    for episode in range(1, num_episodes + 1):
        stats = agent.train_episode(env, max_steps)

        history["episodes"].append(stats["episode"])
        history["rewards"].append(stats["reward"])
        history["q_losses"].append(stats["avg_loss"])
        history["epsilons"].append(stats["epsilon"])
        history["episode_lengths"].append(stats["steps"])
        history["buffer_sizes"].append(stats["buffer_size"])

        if episode % 10 == 0:
            print(
                f"Episode {episode:4d}/{num_episodes} | "
                f"Reward: {stats['reward']:8.2f} | "
                f"Loss: {stats['avg_loss']:7.4f} | "
                f"Epsilon: {stats['epsilon']:.4f} | "
                f"Buffer: {stats['buffer_size']}"
            )

        if episode % eval_frequency == 0:
            eval_stats = agent.evaluate(env, num_episodes=eval_episodes, max_steps=max_steps)
            print(
                f"  [Eval] Mean reward: {eval_stats['mean_reward']:.2f} "
                f"(+/- {eval_stats['std_reward']:.2f}) over {eval_episodes} episodes"
            )

        if episode % save_frequency == 0:
            ckpt = os.path.join(models_dir, f"dqn_episode_{episode}.pth")
            agent.save_model(ckpt)
            print(f"  Checkpoint saved: {ckpt}")

    print()
    print("DQN training complete.")

    final_path = os.path.join(models_dir, "final_model.pth")
    agent.save_model(final_path)
    print(f"Final model saved: {final_path}")

    # Phase 3 Final Performance metric: 50-episode evaluation in exploitation mode
    print()
    print("Running final evaluation (50 episodes, exploitation mode)...")
    final_eval = agent.evaluate(env, num_episodes=50, max_steps=max_steps)
    print(f"  DQN Final Performance: {final_eval['mean_reward']:.2f} +/- {final_eval['std_reward']:.2f}")
    import json as _json
    with open(os.path.join(results_dir, "final_eval.json"), "w") as f:
        _json.dump({
            "algorithm": "DQN",
            "mean_reward": final_eval["mean_reward"],
            "std_reward": final_eval["std_reward"],
            "num_eval_episodes": 50,
            "all_rewards": final_eval["all_rewards"],
        }, f, indent=2)
    print(f"  Final eval saved: {os.path.join(results_dir, 'final_eval.json')}")

    save_training_history(history, output_dir=results_dir, filename="training_history.json")
    save_metrics_csv(history, filepath=os.path.join(results_dir, "training_metrics.csv"))
    save_config(config, os.path.join(results_dir, "config_used.yaml"))

    plot_training_results(
        episodes=history["episodes"],
        rewards=history["rewards"],
        losses=history["q_losses"],
        output_dir=results_dir,
    )

    print(f"Results saved to: {results_dir}/")
    env.close()


# PPO Training

def train_ppo(config_path: str = "config.yaml") -> None:
    """
    Train the PPO advanced agent and save metrics to ppo_results/.

    Logs episode reward, actor loss, critic loss, entropy, and entropy
    coefficient every episode. Saves training history as both JSON and CSV.
    Runs periodic evaluation and saves model checkpoints.

    Args:
        config_path (str): Path to the configuration YAML file.
    """
    config = load_config(config_path)
    seed = config.get("training", {}).get("seed", 42)
    set_seed(seed)

    results_dir = config.get("ppo_paths", {}).get("results_dir", "ppo_results")
    models_dir  = config.get("ppo_paths", {}).get("models_dir",  "ppo_results/models")
    for d in [results_dir, models_dir,
              os.path.join(results_dir, "logs"),
              os.path.join(results_dir, "data")]:
        os.makedirs(d, exist_ok=True)

    env = SmartBuildingClimateControl(config)

    device_cfg = config.get("training", {}).get("device", "auto")
    if torch is None:
        device_str = "cpu"
    elif device_cfg == "auto":
        if torch.cuda.is_available():
            device_str = "cuda"
        elif torch.backends.mps.is_available():
            device_str = "mps"
        else:
            device_str = "cpu"
    else:
        device_str = device_cfg

    print_environment_info(env, device_str)

    if torch is None or PPOAgent is None:
        print("PyTorch or PPOAgent not available. Exiting.")
        env.close()
        return

    agent = PPOAgent(
        observation_space_shape=env.observation_space.shape,
        action_space_size=env.action_space.n,
        config=config,
        device=device_str,
    )

    print("PPO agent initialized:")
    print(f"  Device:        {device_str}")
    print(f"  Learning rate: {config['ppo']['learning_rate']}")
    print(f"  n_steps:       {config['ppo']['n_steps']}")
    print(f"  n_epochs:      {config['ppo']['n_epochs']}")
    print(f"  clip_range:    {config['ppo']['clip_range']}")
    print(f"  gae_lambda:    {config['ppo']['gae_lambda']}")
    print(f"  entropy_coef:  {config['ppo']['entropy_coef']} -> {config['ppo']['entropy_coef_end']}")
    print()

    train_cfg = config.get("training", {})
    num_episodes   = train_cfg.get("num_episodes", 500)
    max_steps      = train_cfg.get("max_steps_per_episode", 288)
    eval_frequency = train_cfg.get("eval_frequency", 50)
    eval_episodes  = train_cfg.get("eval_episodes", 50)
    save_frequency = train_cfg.get("save_frequency", 50)

    print(f"Starting PPO training: {num_episodes} episodes, {max_steps} steps/episode")
    print()

    history = {
        "episodes": [],
        "rewards": [],
        "actor_losses": [],
        "critic_losses": [],
        "entropies": [],
        "entropy_coefs": [],
        "episode_lengths": [],
        "approx_kls": [],
        "clip_fractions": [],
    }

    for episode in range(1, num_episodes + 1):
        stats = agent.train_episode(env, max_steps)

        history["episodes"].append(stats["episode"])
        history["rewards"].append(stats["reward"])
        history["actor_losses"].append(stats["actor_loss"])
        history["critic_losses"].append(stats["critic_loss"])
        history["entropies"].append(stats["entropy"])
        history["entropy_coefs"].append(stats["entropy_coef"])
        history["episode_lengths"].append(stats["steps"])
        history["approx_kls"].append(stats["approx_kl"])
        history["clip_fractions"].append(stats["clip_fraction"])

        if episode % 10 == 0:
            print(
                f"Episode {episode:4d}/{num_episodes} | "
                f"Reward: {stats['reward']:8.2f} | "
                f"Actor Loss: {stats['actor_loss']:7.4f} | "
                f"Critic Loss: {stats['critic_loss']:7.4f} | "
                f"Entropy: {stats['entropy']:.4f}"
            )

        if episode % eval_frequency == 0:
            eval_stats = agent.evaluate(env, num_episodes=eval_episodes, max_steps=max_steps)
            print(
                f"  [Eval] Mean reward: {eval_stats['mean_reward']:.2f} "
                f"(+/- {eval_stats['std_reward']:.2f}) over {eval_episodes} episodes"
            )

        if episode % save_frequency == 0:
            ckpt = os.path.join(models_dir, f"ppo_episode_{episode}.pth")
            agent.save_model(ckpt)
            print(f"  Checkpoint saved: {ckpt}")

    print()
    print("PPO training complete.")

    final_path = os.path.join(models_dir, "final_model.pth")
    agent.save_model(final_path)
    print(f"Final model saved: {final_path}")

    # Phase 3 Final Performance metric: 50-episode evaluation in exploitation mode
    print()
    print("Running final evaluation (50 episodes, exploitation mode)...")
    final_eval = agent.evaluate(env, num_episodes=50, max_steps=max_steps)
    print(f"  PPO Final Performance: {final_eval['mean_reward']:.2f} +/- {final_eval['std_reward']:.2f}")
    import json as _json
    with open(os.path.join(results_dir, "final_eval.json"), "w") as f:
        _json.dump({
            "algorithm": "PPO",
            "mean_reward": final_eval["mean_reward"],
            "std_reward": final_eval["std_reward"],
            "num_eval_episodes": 50,
            "all_rewards": final_eval["all_rewards"],
        }, f, indent=2)
    print(f"  Final eval saved: {os.path.join(results_dir, 'final_eval.json')}")

    save_training_history(history, output_dir=results_dir, filename="training_history.json")
    save_metrics_csv(history, filepath=os.path.join(results_dir, "training_metrics.csv"))
    save_config(config, os.path.join(results_dir, "config_used.yaml"))

    print(f"Results saved to: {results_dir}/")
    env.close()


# Comparison Plot Generation

def generate_comparison(config_path: str = "config.yaml") -> None:
    """
    Load saved training histories for both agents and generate comparison plots.

    Reads training_history.json from dqn_results/ and ppo_results/, then
    produces all four Phase 3 comparison metrics:
        1. Learning speed (reward curves, both agents overlaid, smoothed)
        2. Loss convergence (loss curves, both agents overlaid, smoothed)
        3. Stability / variance (shaded variance bands on reward curves)
        4. Exploration schedule (epsilon vs entropy coefficient)

    Saves all plots to comparison_results/.

    Args:
        config_path (str): Path to the configuration YAML file.
    """
    from utils import load_training_history

    config = load_config(config_path)
    dqn_results = config.get("dqn_paths", {}).get("results_dir", "dqn_results")
    ppo_results = config.get("ppo_paths", {}).get("results_dir", "ppo_results")
    out_dir = config.get("comparison_paths", {}).get("results_dir", "comparison_results")

    dqn_path = os.path.join(dqn_results, "training_history.json")
    ppo_path = os.path.join(ppo_results, "training_history.json")

    if not os.path.exists(dqn_path):
        print(f"DQN history not found: {dqn_path}")
        print("Run: python training_script.py --algo dqn  first.")
        return

    if not os.path.exists(ppo_path):
        print(f"PPO history not found: {ppo_path}")
        print("Run: python training_script.py --algo ppo  first.")
        return

    print("Loading training histories...")
    dqn_history = load_training_history(dqn_path)
    ppo_history = load_training_history(ppo_path)

    os.makedirs(out_dir, exist_ok=True)
    plot_comparison_curves(dqn_history, ppo_history, output_dir=out_dir)
    print(f"Comparison plots saved to: {out_dir}/")


# Entry point

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train DQN or PPO on Smart Building Climate Control"
    )
    parser.add_argument(
        "--algo",
        type=str,
        default="dqn",
        choices=["dqn", "ppo"],
        help="Algorithm to train: 'dqn' (baseline) or 'ppo' (advanced). Default: dqn",
    )
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Generate comparison plots from saved training histories (run after both agents are trained).",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config.yaml",
        help="Path to configuration YAML file. Default: config.yaml",
    )

    args = parser.parse_args()

    if args.compare:
        generate_comparison(args.config)
    elif args.algo == "ppo":
        train_ppo(args.config)
    else:
        train_dqn(args.config)
