"""
Plotting utilities for PPO experiments.

Generates learning curves and comparison plots.

Usage:
    python src/utils/plotting.py --experiments-dir experiments --output plots/
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# Set style
sns.set_theme(style="whitegrid")
plt.rcParams["figure.figsize"] = (12, 8)
plt.rcParams["font.size"] = 12


def load_eval_results(experiments_dir: str) -> Dict[str, List[dict]]:
    """Load evaluation results from all experiments."""
    experiments_path = Path(experiments_dir)
    results = {}
    
    for model_dir in experiments_path.iterdir():
        if model_dir.is_dir():
            eval_path = model_dir / "eval_results.json"
            if eval_path.exists():
                with open(eval_path) as f:
                    data = json.load(f)
                    results[model_dir.name] = data
    
    return results


def plot_learning_curves(
    experiments_dir: str = "experiments",
    output_path: str = "plots/learning_curves.png",
    title: str = "PPO Learning Curves on LunarLander-v3",
):
    """
    Plot learning curves for all experiments on a single plot.
    """
    results = load_eval_results(experiments_dir)
    
    if not results:
        print("No evaluation results found!")
        return
    
    # Create figure
    fig, ax = plt.subplots(figsize=(14, 8))
    
    # Color palette
    colors = sns.color_palette("husl", len(results))
    
    for idx, (config_name, data) in enumerate(sorted(results.items())):
        if "eval_history" not in data:
            continue
            
        history = data["eval_history"]
        timesteps = [h["timestep"] for h in history]
        mean_rewards = [h["mean_reward"] for h in history]
        std_rewards = [h["std_reward"] for h in history]
        
        # Plot mean with standard deviation band
        ax.plot(
            timesteps,
            mean_rewards,
            label=f"{config_name} (final: {data.get('final_mean_reward', 0):.1f})",
            color=colors[idx],
            linewidth=2,
        )
        ax.fill_between(
            timesteps,
            np.array(mean_rewards) - np.array(std_rewards),
            np.array(mean_rewards) + np.array(std_rewards),
            alpha=0.2,
            color=colors[idx],
        )
    
    ax.set_xlabel("Timesteps", fontsize=14)
    ax.set_ylabel("Mean Reward", fontsize=14)
    ax.set_title(title, fontsize=16, fontweight="bold")
    ax.legend(loc="lower right", fontsize=11)
    ax.axhline(y=200, color="gray", linestyle="--", alpha=0.5, label="Solved threshold")
    
    # Add grid
    ax.grid(True, alpha=0.3)
    
    # Save
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    
    print(f"Learning curves saved to {output_path}")


def plot_final_scores(
    experiments_dir: str = "experiments",
    output_path: str = "plots/final_scores.png",
    title: str = "Final Evaluation Scores by Configuration",
):
    """
    Plot bar chart of final evaluation scores.
    """
    results = load_eval_results(experiments_dir)
    
    if not results:
        print("No evaluation results found!")
        return
    
    # Extract final scores
    configs = []
    means = []
    stds = []
    
    for config_name, data in sorted(results.items()):
        configs.append(config_name)
        means.append(data.get("final_mean_reward", 0))
        stds.append(data.get("final_std_reward", 0))
    
    # Create bar chart
    fig, ax = plt.subplots(figsize=(12, 6))
    
    x = np.arange(len(configs))
    bars = ax.bar(x, means, yerr=stds, capsize=5, color=sns.color_palette("husl", len(configs)))
    
    ax.set_xlabel("Configuration", fontsize=14)
    ax.set_ylabel("Mean Reward (± std)", fontsize=14)
    ax.set_title(title, fontsize=16, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(configs, rotation=45, ha="right")
    ax.axhline(y=200, color="gray", linestyle="--", alpha=0.5, label="Solved threshold")
    
    # Add value labels on bars
    for bar, mean, std in zip(bars, means, stds):
        height = bar.get_height()
        ax.annotate(
            f"{mean:.1f}",
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=10,
        )
    
    ax.legend()
    ax.grid(True, alpha=0.3, axis="y")
    
    # Save
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    
    print(f"Final scores chart saved to {output_path}")


def plot_training_stability(
    experiments_dir: str = "experiments",
    output_path: str = "plots/training_stability.png",
    title: str = "Training Stability Analysis",
):
    """
    Plot variance/stability analysis across training.
    """
    results = load_eval_results(experiments_dir)
    
    if not results:
        print("No evaluation results found!")
        return
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    colors = sns.color_palette("husl", len(results))
    
    # Plot 1: Standard deviation over time
    ax1 = axes[0]
    for idx, (config_name, data) in enumerate(sorted(results.items())):
        if "eval_history" not in data:
            continue
            
        history = data["eval_history"]
        timesteps = [h["timestep"] for h in history]
        std_rewards = [h["std_reward"] for h in history]
        
        ax1.plot(timesteps, std_rewards, label=config_name, color=colors[idx], linewidth=2)
    
    ax1.set_xlabel("Timesteps", fontsize=12)
    ax1.set_ylabel("Reward Std Dev", fontsize=12)
    ax1.set_title("Variance Over Training", fontsize=14, fontweight="bold")
    ax1.legend(loc="upper right")
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Rolling average of reward improvement
    ax2 = axes[1]
    for idx, (config_name, data) in enumerate(sorted(results.items())):
        if "eval_history" not in data:
            continue
            
        history = data["eval_history"]
        mean_rewards = [h["mean_reward"] for h in history]
        
        # Calculate improvement rate
        improvements = np.diff(mean_rewards)
        timesteps = [h["timestep"] for h in history[1:]]
        
        ax2.plot(timesteps, improvements, label=config_name, color=colors[idx], linewidth=2, alpha=0.7)
    
    ax2.axhline(y=0, color="black", linestyle="-", alpha=0.3)
    ax2.set_xlabel("Timesteps", fontsize=12)
    ax2.set_ylabel("Reward Improvement", fontsize=12)
    ax2.set_title("Learning Rate (Reward Change)", fontsize=14, fontweight="bold")
    ax2.legend(loc="upper right")
    ax2.grid(True, alpha=0.3)
    
    # Save
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    
    print(f"Stability analysis saved to {output_path}")


def generate_all_plots(experiments_dir: str = "experiments", output_dir: str = "plots"):
    """Generate all plots."""
    plot_learning_curves(experiments_dir, f"{output_dir}/learning_curves.png")
    plot_final_scores(experiments_dir, f"{output_dir}/final_scores.png")
    plot_training_stability(experiments_dir, f"{output_dir}/training_stability.png")
    print(f"\nAll plots saved to {output_dir}/")


def main():
    parser = argparse.ArgumentParser(description="Generate plots for PPO experiments")
    parser.add_argument(
        "--experiments-dir",
        type=str,
        default="experiments",
        help="Directory containing experiment results",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="plots",
        help="Output directory for plots",
    )
    parser.add_argument(
        "--plot",
        type=str,
        choices=["learning", "scores", "stability", "all"],
        default="all",
        help="Which plot to generate",
    )
    
    args = parser.parse_args()
    
    if args.plot == "learning":
        plot_learning_curves(args.experiments_dir, f"{args.output}/learning_curves.png")
    elif args.plot == "scores":
        plot_final_scores(args.experiments_dir, f"{args.output}/final_scores.png")
    elif args.plot == "stability":
        plot_training_stability(args.experiments_dir, f"{args.output}/training_stability.png")
    else:
        generate_all_plots(args.experiments_dir, args.output)


if __name__ == "__main__":
    main()
