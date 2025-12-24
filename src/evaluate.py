"""
Evaluation Script for Custom PPO Models

Evaluates trained PPO models on LunarLander environment.

Usage:
    python src/evaluate.py --model experiments/baseline/model.pt --episodes 20
    python src/evaluate.py --all --episodes 20
"""

import argparse
import json
import sys
from pathlib import Path
from typing import List

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical


# Import the ActorCritic class from train.py
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


class ActorCritic(nn.Module):
    """Actor-Critic network (must match training architecture)."""
    
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        hidden_sizes: List[int] = [64, 64],
    ):
        super().__init__()
        
        # Build actor network
        actor_layers = []
        prev_size = state_dim
        for hidden_size in hidden_sizes:
            actor_layers.extend([
                nn.Linear(prev_size, hidden_size),
                nn.Tanh(),
            ])
            prev_size = hidden_size
        actor_layers.append(nn.Linear(prev_size, action_dim))
        self.actor = nn.Sequential(*actor_layers)
        
        # Build critic network
        critic_layers = []
        prev_size = state_dim
        for hidden_size in hidden_sizes:
            critic_layers.extend([
                nn.Linear(prev_size, hidden_size),
                nn.Tanh(),
            ])
            prev_size = hidden_size
        critic_layers.append(nn.Linear(prev_size, 1))
        self.critic = nn.Sequential(*critic_layers)
    
    def forward(self, state):
        action_logits = self.actor(state)
        value = self.critic(state)
        return action_logits, value


def load_model(model_path: str, device: str = "cpu"):
    """Load a trained model."""
    # Create environment to get dimensions
    env = gym.make("LunarLander-v3")
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n
    env.close()
    
    # Create network
    policy = ActorCritic(state_dim, action_dim).to(device)
    
    # Load weights
    checkpoint = torch.load(model_path, map_location=device)
    policy.load_state_dict(checkpoint["policy_state_dict"])
    policy.eval()
    
    return policy


def evaluate_model(
    model_path: str,
    n_episodes: int = 20,
    deterministic: bool = True,
    render: bool = False,
    verbose: bool = True,
) -> dict:
    """
    Evaluate a trained PPO model.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    policy = load_model(model_path, device)
    
    # Create environment
    render_mode = "human" if render else None
    env = gym.make("LunarLander-v3", render_mode=render_mode)
    
    episode_rewards = []
    episode_lengths = []
    
    for episode in range(n_episodes):
        state, _ = env.reset()
        done = False
        total_reward = 0
        steps = 0
        
        while not done:
            state_tensor = torch.tensor(state, dtype=torch.float32, device=device).unsqueeze(0)
            
            with torch.no_grad():
                action_logits, _ = policy(state_tensor)
                
                if deterministic:
                    action = action_logits.argmax(dim=-1).item()
                else:
                    dist = Categorical(logits=action_logits)
                    action = dist.sample().item()
            
            state, reward, terminated, truncated, _ = env.step(action)
            total_reward += reward
            steps += 1
            done = terminated or truncated
        
        episode_rewards.append(total_reward)
        episode_lengths.append(steps)
        
        if verbose:
            print(f"Episode {episode + 1}: Reward = {total_reward:.2f}, Steps = {steps}")
    
    env.close()
    
    # Calculate statistics
    results = {
        "n_episodes": n_episodes,
        "mean_reward": float(np.mean(episode_rewards)),
        "std_reward": float(np.std(episode_rewards)),
        "min_reward": float(np.min(episode_rewards)),
        "max_reward": float(np.max(episode_rewards)),
        "median_reward": float(np.median(episode_rewards)),
        "mean_length": float(np.mean(episode_lengths)),
        "std_length": float(np.std(episode_lengths)),
        "episode_rewards": episode_rewards,
        "episode_lengths": episode_lengths,
    }
    
    if verbose:
        print(f"\n{'='*40}")
        print("Evaluation Results")
        print(f"{'='*40}")
        print(f"Episodes: {n_episodes}")
        print(f"Mean Reward: {results['mean_reward']:.2f} ± {results['std_reward']:.2f}")
        print(f"Min Reward: {results['min_reward']:.2f}")
        print(f"Max Reward: {results['max_reward']:.2f}")
        print(f"Median Reward: {results['median_reward']:.2f}")
    
    return results


def evaluate_all_models(
    experiments_dir: str = "experiments",
    n_episodes: int = 20,
    output_file: str = "evaluation_results.json",
):
    """Evaluate all trained models."""
    experiments_path = Path(experiments_dir)
    
    if not experiments_path.exists():
        print(f"Experiments directory not found: {experiments_dir}")
        return
    
    all_results = {}
    
    for model_dir in experiments_path.iterdir():
        if model_dir.is_dir():
            model_path = model_dir / "model.pt"
            if model_path.exists():
                config_name = model_dir.name
                print(f"\n{'='*60}")
                print(f"Evaluating: {config_name}")
                print(f"{'='*60}")
                
                results = evaluate_model(str(model_path), n_episodes=n_episodes)
                all_results[config_name] = results
    
    # Save results
    with open(output_file, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nResults saved to {output_file}")
    
    # Print summary
    print(f"\n{'='*60}")
    print("EVALUATION SUMMARY")
    print(f"{'='*60}")
    print(f"{'Config':<20} {'Mean ± Std':<20} {'Min':<10} {'Max':<10}")
    print("-" * 60)
    for name, res in sorted(all_results.items(), key=lambda x: -x[1]["mean_reward"]):
        print(
            f"{name:<20} {res['mean_reward']:.2f} ± {res['std_reward']:.2f}    "
            f"{res['min_reward']:.2f}     {res['max_reward']:.2f}"
        )
    
    return all_results


def main():
    parser = argparse.ArgumentParser(description="Evaluate PPO models")
    parser.add_argument("--model", type=str, help="Path to model")
    parser.add_argument("--all", action="store_true", help="Evaluate all models")
    parser.add_argument("--episodes", type=int, default=20, help="Number of episodes")
    parser.add_argument("--render", action="store_true", help="Render environment")
    parser.add_argument("--experiments-dir", type=str, default="experiments")
    
    args = parser.parse_args()
    
    if args.all:
        evaluate_all_models(args.experiments_dir, args.episodes)
    elif args.model:
        results = evaluate_model(args.model, args.episodes, render=args.render)
        output_path = Path(args.model).parent / "final_evaluation.json"
        with open(output_path, "w") as f:
            json.dump(results, f, indent=2)
    else:
        print("Please specify --model or --all")


if __name__ == "__main__":
    main()
