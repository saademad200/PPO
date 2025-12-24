"""
Custom PPO Implementation for LunarLander-v3

A clean, from-scratch implementation of Proximal Policy Optimization using PyTorch.
This implementation includes:
- Actor-Critic neural network
- GAE (Generalized Advantage Estimation)
- PPO clipping objective
- Weights & Biases logging

Usage:
    python src/train.py --config baseline --timesteps 300000 --seed 42
    python src/train.py --config all --timesteps 300000 --seed 42
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical
import wandb

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from configs.experiments import get_config, get_all_config_names


# ==============================================================================
# Neural Network Architectures
# ==============================================================================

class ActorCritic(nn.Module):
    """
    Actor-Critic network for discrete action spaces.
    
    Architecture:
    - Shared feature extraction layers (optional)
    - Separate policy (actor) and value (critic) heads
    """
    
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        hidden_sizes: List[int] = [64, 64],
    ):
        super().__init__()
        
        self.state_dim = state_dim
        self.action_dim = action_dim
        
        # Build actor network (policy)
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
        
        # Build critic network (value function)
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
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize network weights using orthogonal initialization."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.orthogonal_(module.weight, gain=np.sqrt(2))
                nn.init.constant_(module.bias, 0.0)
    
    def forward(self, state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass returning action logits and state value."""
        action_logits = self.actor(state)
        value = self.critic(state)
        return action_logits, value
    
    def get_action_and_value(
        self,
        state: torch.Tensor,
        action: torch.Tensor = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Get action, log probability, entropy, and value.
        
        If action is provided, compute log prob for that action.
        Otherwise, sample a new action.
        """
        action_logits, value = self.forward(state)
        dist = Categorical(logits=action_logits)
        
        if action is None:
            action = dist.sample()
        
        log_prob = dist.log_prob(action)
        entropy = dist.entropy()
        
        return action, log_prob, entropy, value.squeeze(-1)
    
    def get_value(self, state: torch.Tensor) -> torch.Tensor:
        """Get state value only."""
        return self.critic(state).squeeze(-1)


# ==============================================================================
# Rollout Buffer
# ==============================================================================

class RolloutBuffer:
    """
    Buffer to store rollout data for PPO training.
    
    Stores states, actions, rewards, values, log probs, and dones.
    Computes advantages using GAE.
    """
    
    def __init__(
        self,
        buffer_size: int,
        state_dim: int,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        device: str = "cpu",
    ):
        self.buffer_size = buffer_size
        self.state_dim = state_dim
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.device = device
        
        self.reset()
    
    def reset(self):
        """Reset the buffer."""
        self.states = np.zeros((self.buffer_size, self.state_dim), dtype=np.float32)
        self.actions = np.zeros(self.buffer_size, dtype=np.int64)
        self.rewards = np.zeros(self.buffer_size, dtype=np.float32)
        self.values = np.zeros(self.buffer_size, dtype=np.float32)
        self.log_probs = np.zeros(self.buffer_size, dtype=np.float32)
        self.dones = np.zeros(self.buffer_size, dtype=np.float32)
        
        self.advantages = np.zeros(self.buffer_size, dtype=np.float32)
        self.returns = np.zeros(self.buffer_size, dtype=np.float32)
        
        self.ptr = 0
        self.path_start_idx = 0
    
    def add(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        value: float,
        log_prob: float,
        done: bool,
    ):
        """Add a transition to the buffer."""
        assert self.ptr < self.buffer_size
        
        self.states[self.ptr] = state
        self.actions[self.ptr] = action
        self.rewards[self.ptr] = reward
        self.values[self.ptr] = value
        self.log_probs[self.ptr] = log_prob
        self.dones[self.ptr] = done
        
        self.ptr += 1
    
    def compute_advantages(self, last_value: float, last_done: bool):
        """
        Compute advantages using Generalized Advantage Estimation (GAE).
        
        GAE formula:
        A_t = δ_t + (γλ)δ_{t+1} + (γλ)²δ_{t+2} + ...
        where δ_t = r_t + γV(s_{t+1}) - V(s_t)
        """
        last_gae_lam = 0
        
        for t in reversed(range(self.buffer_size)):
            if t == self.buffer_size - 1:
                next_non_terminal = 1.0 - last_done
                next_value = last_value
            else:
                next_non_terminal = 1.0 - self.dones[t + 1]
                next_value = self.values[t + 1]
            
            # TD error: δ_t = r_t + γV(s_{t+1}) - V(s_t)
            delta = (
                self.rewards[t]
                + self.gamma * next_value * next_non_terminal
                - self.values[t]
            )
            
            # GAE: A_t = δ_t + (γλ)A_{t+1}
            self.advantages[t] = last_gae_lam = (
                delta + self.gamma * self.gae_lambda * next_non_terminal * last_gae_lam
            )
        
        # Returns = Advantages + Values
        self.returns = self.advantages + self.values
    
    def get_batches(self, batch_size: int):
        """
        Generate random mini-batches from the buffer.
        
        Yields batches of (states, actions, old_log_probs, advantages, returns).
        """
        indices = np.random.permutation(self.buffer_size)
        
        for start in range(0, self.buffer_size, batch_size):
            end = start + batch_size
            batch_indices = indices[start:end]
            
            yield (
                torch.tensor(self.states[batch_indices], device=self.device),
                torch.tensor(self.actions[batch_indices], device=self.device),
                torch.tensor(self.log_probs[batch_indices], device=self.device),
                torch.tensor(self.advantages[batch_indices], device=self.device),
                torch.tensor(self.returns[batch_indices], device=self.device),
            )


# ==============================================================================
# PPO Agent
# ==============================================================================

class PPOAgent:
    """
    Proximal Policy Optimization (PPO) Agent.
    
    Implements the PPO-Clip algorithm with:
    - Clipped surrogate objective
    - Value function loss
    - Entropy bonus for exploration
    """
    
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        learning_rate: float = 3e-4,
        n_steps: int = 2048,
        batch_size: int = 64,
        n_epochs: int = 10,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_range: float = 0.2,
        ent_coef: float = 0.0,
        vf_coef: float = 0.5,
        max_grad_norm: float = 0.5,
        hidden_sizes: List[int] = [64, 64],
        device: str = "auto",
    ):
        # Set device
        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        
        print(f"Using device: {self.device}")
        
        # Store hyperparameters
        self.learning_rate = learning_rate
        self.n_steps = n_steps
        self.batch_size = batch_size
        self.n_epochs = n_epochs
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_range = clip_range
        self.ent_coef = ent_coef
        self.vf_coef = vf_coef
        self.max_grad_norm = max_grad_norm
        
        # Create actor-critic network
        self.policy = ActorCritic(
            state_dim=state_dim,
            action_dim=action_dim,
            hidden_sizes=hidden_sizes,
        ).to(self.device)
        
        # Optimizer
        self.optimizer = optim.Adam(self.policy.parameters(), lr=learning_rate, eps=1e-5)
        
        # Rollout buffer
        self.buffer = RolloutBuffer(
            buffer_size=n_steps,
            state_dim=state_dim,
            gamma=gamma,
            gae_lambda=gae_lambda,
            device=self.device,
        )
    
    def select_action(self, state: np.ndarray) -> Tuple[int, float, float]:
        """
        Select action given state.
        
        Returns action, log probability, and state value.
        """
        state_tensor = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        
        with torch.no_grad():
            action, log_prob, _, value = self.policy.get_action_and_value(state_tensor)
        
        return action.item(), log_prob.item(), value.item()
    
    def update(self) -> Dict[str, float]:
        """
        Perform PPO update using collected rollout data.
        
        Returns dictionary of training metrics.
        """
        # Normalize advantages
        advantages = self.buffer.advantages
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        self.buffer.advantages = advantages
        
        # Training metrics
        total_policy_loss = 0
        total_value_loss = 0
        total_entropy_loss = 0
        total_approx_kl = 0
        total_clip_fraction = 0
        n_updates = 0
        
        # Multiple epochs over the data
        for epoch in range(self.n_epochs):
            for batch in self.buffer.get_batches(self.batch_size):
                states, actions, old_log_probs, batch_advantages, returns = batch
                
                # Get current policy outputs
                _, new_log_probs, entropy, values = self.policy.get_action_and_value(
                    states, actions
                )
                
                # Compute policy ratio
                log_ratio = new_log_probs - old_log_probs
                ratio = torch.exp(log_ratio)
                
                # Clipped surrogate objective
                # L^CLIP = min(r_t * A_t, clip(r_t, 1-ε, 1+ε) * A_t)
                surrogate1 = ratio * batch_advantages
                surrogate2 = torch.clamp(ratio, 1 - self.clip_range, 1 + self.clip_range) * batch_advantages
                policy_loss = -torch.min(surrogate1, surrogate2).mean()
                
                # Value function loss (MSE)
                value_loss = 0.5 * ((values - returns) ** 2).mean()
                
                # Entropy loss (negative because we want to maximize entropy)
                entropy_loss = -entropy.mean()
                
                # Total loss
                loss = (
                    policy_loss
                    + self.vf_coef * value_loss
                    + self.ent_coef * entropy_loss
                )
                
                # Gradient update
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                self.optimizer.step()
                
                # Track metrics
                with torch.no_grad():
                    approx_kl = ((ratio - 1) - log_ratio).mean().item()
                    clip_fraction = ((ratio - 1).abs() > self.clip_range).float().mean().item()
                
                total_policy_loss += policy_loss.item()
                total_value_loss += value_loss.item()
                total_entropy_loss += entropy_loss.item()
                total_approx_kl += approx_kl
                total_clip_fraction += clip_fraction
                n_updates += 1
        
        # Average metrics
        metrics = {
            "policy_loss": total_policy_loss / n_updates,
            "value_loss": total_value_loss / n_updates,
            "entropy_loss": total_entropy_loss / n_updates,
            "approx_kl": total_approx_kl / n_updates,
            "clip_fraction": total_clip_fraction / n_updates,
        }
        
        return metrics
    
    def save(self, path: str):
        """Save the policy network."""
        torch.save({
            "policy_state_dict": self.policy.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
        }, path)
    
    def load(self, path: str):
        """Load the policy network."""
        checkpoint = torch.load(path, map_location=self.device)
        self.policy.load_state_dict(checkpoint["policy_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])


# ==============================================================================
# Training Loop
# ==============================================================================

def train_config(
    config_name: str,
    total_timesteps: int = 300000,
    seed: int = 42,
    eval_freq: int = 10000,
    n_eval_episodes: int = 10,
    save_dir: str = "experiments",
    wandb_project: str = "ppo-lunar-lander",
):
    """
    Train a PPO agent with the given configuration.
    """
    # Get configuration
    config = get_config(config_name)
    params = config["params"]
    
    print(f"\n{'='*60}")
    print(f"Training configuration: {config_name}")
    print(f"{'='*60}")
    print(f"Justification:\n{config['justification']}")
    print(f"\nExpected behavior:\n{config['expected_behavior']}")
    print(f"{'='*60}\n")
    
    # Set seeds for reproducibility
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
    
    # Create environment
    env = gym.make("LunarLander-v3")
    eval_env = gym.make("LunarLander-v3")
    
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n
    
    print(f"State dimension: {state_dim}")
    print(f"Action dimension: {action_dim}")
    
    # Parse network architecture
    hidden_sizes = params.get("policy_kwargs", {}).get("net_arch", [64, 64])
    
    # Create PPO agent
    agent = PPOAgent(
        state_dim=state_dim,
        action_dim=action_dim,
        learning_rate=params["learning_rate"],
        n_steps=params["n_steps"],
        batch_size=params["batch_size"],
        n_epochs=params["n_epochs"],
        gamma=params["gamma"],
        gae_lambda=params["gae_lambda"],
        clip_range=params["clip_range"],
        ent_coef=params["ent_coef"],
        vf_coef=params["vf_coef"],
        max_grad_norm=params["max_grad_norm"],
        hidden_sizes=hidden_sizes,
    )
    
    # Initialize W&B
    wandb.init(
        project=wandb_project,
        name=config_name,
        config={
            "config_name": config_name,
            "total_timesteps": total_timesteps,
            "seed": seed,
            **params,
        },
        tags=[config_name, "ppo", "lunar-lander", "custom-impl"],
        reinit=True,
    )
    
    # Training variables
    global_step = 0
    episode_rewards = []
    episode_lengths = []
    eval_results = []
    start_time = time.time()
    
    # Training loop
    state, _ = env.reset(seed=seed)
    episode_reward = 0
    episode_length = 0
    
    print(f"\nStarting training for {total_timesteps} timesteps...")
    
    while global_step < total_timesteps:
        # Collect rollout
        agent.buffer.reset()
        
        for step in range(agent.n_steps):
            # Select action
            action, log_prob, value = agent.select_action(state)
            
            # Take step in environment
            next_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            
            # Store transition
            agent.buffer.add(
                state=state,
                action=action,
                reward=reward,
                value=value,
                log_prob=log_prob,
                done=done,
            )
            
            state = next_state
            episode_reward += reward
            episode_length += 1
            global_step += 1
            
            # Episode ended
            if done:
                episode_rewards.append(episode_reward)
                episode_lengths.append(episode_length)
                
                wandb.log({
                    "train/episode_reward": episode_reward,
                    "train/episode_length": episode_length,
                    "train/timesteps": global_step,
                })
                
                # Reset
                state, _ = env.reset()
                episode_reward = 0
                episode_length = 0
            
            if global_step >= total_timesteps:
                break
        
        # Compute advantages (need final value for bootstrap)
        with torch.no_grad():
            last_value = agent.policy.get_value(
                torch.tensor(state, dtype=torch.float32, device=agent.device).unsqueeze(0)
            ).item()
        agent.buffer.compute_advantages(last_value, done)
        
        # Update policy
        metrics = agent.update()
        
        # Log training metrics
        wandb.log({
            "train/policy_loss": metrics["policy_loss"],
            "train/value_loss": metrics["value_loss"],
            "train/entropy_loss": metrics["entropy_loss"],
            "train/approx_kl": metrics["approx_kl"],
            "train/clip_fraction": metrics["clip_fraction"],
            "train/timesteps": global_step,
        })
        
        # Periodic evaluation
        if global_step % eval_freq < agent.n_steps:
            eval_mean, eval_std = evaluate_agent(agent, eval_env, n_eval_episodes)
            
            eval_results.append({
                "timestep": global_step,
                "mean_reward": eval_mean,
                "std_reward": eval_std,
            })
            
            wandb.log({
                "eval/mean_reward": eval_mean,
                "eval/std_reward": eval_std,
                "eval/timesteps": global_step,
            })
            
            elapsed = time.time() - start_time
            fps = global_step / elapsed
            print(
                f"Step {global_step:>7} | "
                f"Eval: {eval_mean:>7.1f} ± {eval_std:>5.1f} | "
                f"FPS: {fps:>5.0f} | "
                f"Recent train reward: {np.mean(episode_rewards[-10:]) if episode_rewards else 0:.1f}"
            )
    
    # Final evaluation
    print("\nFinal evaluation (20 episodes)...")
    final_mean, final_std = evaluate_agent(agent, eval_env, n_episodes=20)
    print(f"Final performance: {final_mean:.2f} ± {final_std:.2f}")
    
    wandb.log({
        "final/mean_reward": final_mean,
        "final/std_reward": final_std,
    })
    
    # Save model and results
    save_path = Path(save_dir) / config_name
    save_path.mkdir(parents=True, exist_ok=True)
    
    agent.save(save_path / "model.pt")
    print(f"Model saved to {save_path / 'model.pt'}")
    
    with open(save_path / "eval_results.json", "w") as f:
        json.dump({
            "config_name": config_name,
            "final_mean_reward": final_mean,
            "final_std_reward": final_std,
            "eval_history": eval_results,
        }, f, indent=2)
    
    wandb.finish()
    env.close()
    eval_env.close()
    
    return final_mean, final_std


def evaluate_agent(agent: PPOAgent, env, n_episodes: int = 10) -> Tuple[float, float]:
    """Evaluate agent over multiple episodes."""
    rewards = []
    
    for _ in range(n_episodes):
        state, _ = env.reset()
        episode_reward = 0
        done = False
        
        while not done:
            state_tensor = torch.tensor(state, dtype=torch.float32, device=agent.device).unsqueeze(0)
            with torch.no_grad():
                action_logits, _ = agent.policy(state_tensor)
                action = action_logits.argmax(dim=-1).item()  # Deterministic action
            
            state, reward, terminated, truncated, _ = env.step(action)
            episode_reward += reward
            done = terminated or truncated
        
        rewards.append(episode_reward)
    
    return np.mean(rewards), np.std(rewards)


def main():
    parser = argparse.ArgumentParser(description="Train PPO on LunarLander")
    parser.add_argument(
        "--config",
        type=str,
        default="baseline",
        help="Configuration name or 'all' to train all configs",
    )
    parser.add_argument(
        "--timesteps",
        type=int,
        default=300000,
        help="Total training timesteps",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility",
    )
    parser.add_argument(
        "--eval-freq",
        type=int,
        default=10000,
        help="Evaluation frequency in timesteps",
    )
    parser.add_argument(
        "--wandb-project",
        type=str,
        default="ppo-lunar-lander",
        help="W&B project name",
    )
    
    args = parser.parse_args()
    
    if args.config == "all":
        # Train all configurations
        configs = get_all_config_names()
        results = {}
        for config_name in configs:
            mean, std = train_config(
                config_name=config_name,
                total_timesteps=args.timesteps,
                seed=args.seed,
                eval_freq=args.eval_freq,
                wandb_project=args.wandb_project,
            )
            results[config_name] = {"mean": mean, "std": std}
        
        # Print summary
        print("\n" + "="*60)
        print("TRAINING COMPLETE - SUMMARY")
        print("="*60)
        for name, res in sorted(results.items(), key=lambda x: -x[1]["mean"]):
            print(f"{name}: {res['mean']:.2f} ± {res['std']:.2f}")
    else:
        # Train single configuration
        train_config(
            config_name=args.config,
            total_timesteps=args.timesteps,
            seed=args.seed,
            eval_freq=args.eval_freq,
            wandb_project=args.wandb_project,
        )


if __name__ == "__main__":
    main()
