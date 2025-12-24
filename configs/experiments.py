"""
PPO Experiment Configurations for LunarLander-v3

Each configuration is a dictionary of hyperparameters with:
- values: The hyperparameter settings
- justification: Why these values were chosen
- expected_behavior: What we expect to see during training
"""

CONFIGS = {
    "baseline": {
        "params": {
            "learning_rate": 3e-4,
            "n_steps": 2048,
            "batch_size": 64,
            "n_epochs": 10,
            "gamma": 0.99,
            "gae_lambda": 0.95,
            "clip_range": 0.2,
            "ent_coef": 0.0,
            "vf_coef": 0.5,
            "max_grad_norm": 0.5,
            "policy_kwargs": dict(net_arch=[64, 64]),
        },
        "justification": """
        Baseline configuration using Stable-Baselines3 defaults.
        - learning_rate=3e-4: Standard PPO learning rate, good starting point
        - n_steps=2048: Collects enough experience before updates
        - batch_size=64: Standard mini-batch size for SGD updates
        - n_epochs=10: Multiple passes over collected data
        - gamma=0.99: High discount for sparse reward environment
        - gae_lambda=0.95: Balanced bias-variance in advantage estimation
        - clip_range=0.2: Standard PPO clipping for stable updates
        - ent_coef=0.0: No entropy bonus (exploration via policy stochasticity)
        """,
        "expected_behavior": """
        Should achieve reasonable performance (~200 reward) but may not be optimal.
        Expect steady learning curve with moderate variance. May plateau early.
        """,
    },
    
    "conservative": {
        "params": {
            "learning_rate": 1e-4,
            "n_steps": 2048,
            "batch_size": 128,
            "n_epochs": 5,
            "gamma": 0.99,
            "gae_lambda": 0.98,
            "clip_range": 0.1,
            "ent_coef": 0.0,
            "vf_coef": 0.5,
            "max_grad_norm": 0.5,
            "policy_kwargs": dict(net_arch=[64, 64]),
        },
        "justification": """
        Conservative configuration prioritizing stability over speed.
        - learning_rate=1e-4: Lower LR prevents large, destabilizing updates
        - batch_size=128: Larger batches reduce gradient variance
        - n_epochs=5: Fewer epochs prevent overfitting to current batch
        - gae_lambda=0.98: Higher λ reduces bias in advantage estimation
        - clip_range=0.1: Smaller clip = more conservative policy updates
        
        Trade-off: Stability vs sample efficiency. We sacrifice learning speed
        for more reliable convergence.
        """,
        "expected_behavior": """
        Slower learning but more stable. Should avoid crashes/oscillations.
        Smoother learning curve. May underperform in final reward if 300k steps
        is insufficient for this conservative approach.
        """,
    },
    
    "aggressive": {
        "params": {
            "learning_rate": 5e-4,
            "n_steps": 1024,
            "batch_size": 32,
            "n_epochs": 15,
            "gamma": 0.99,
            "gae_lambda": 0.90,
            "clip_range": 0.3,
            "ent_coef": 0.01,
            "vf_coef": 0.5,
            "max_grad_norm": 0.5,
            "policy_kwargs": dict(net_arch=[64, 64]),
        },
        "justification": """
        Aggressive configuration for fast learning and exploration.
        - learning_rate=5e-4: Higher LR for faster parameter updates
        - n_steps=1024: Shorter rollouts = more frequent updates
        - batch_size=32: Smaller batches = more gradient updates per epoch
        - n_epochs=15: More updates to extract maximum from each rollout
        - gae_lambda=0.90: Lower λ for faster but noisier credit assignment
        - clip_range=0.3: Larger clip allows bigger policy changes
        - ent_coef=0.01: Entropy bonus encourages exploration
        
        Trade-off: Exploration/speed vs stability. We accept higher variance
        for potentially faster convergence.
        """,
        "expected_behavior": """
        Faster initial learning but higher variance. May oscillate or even crash
        due to aggressive updates. Could achieve high rewards quickly OR diverge.
        Learning curve will be noisy.
        """,
    },
    
    "sample_efficient": {
        "params": {
            "learning_rate": 7e-4,
            "n_steps": 512,
            "batch_size": 256,
            "n_epochs": 20,
            "gamma": 0.999,
            "gae_lambda": 0.95,
            "clip_range": 0.2,
            "ent_coef": 0.005,
            "vf_coef": 0.5,
            "max_grad_norm": 0.5,
            "policy_kwargs": dict(net_arch=[64, 64]),
        },
        "justification": """
        Designed to extract maximum learning from each sample.
        - learning_rate=7e-4: High LR to learn quickly from limited data
        - n_steps=512: Short rollouts for more frequent learning signals
        - batch_size=256: Large batch for stable gradient estimates
        - n_epochs=20: Many epochs to maximize sample usage
        - gamma=0.999: Higher discount considers longer horizons
        - ent_coef=0.005: Small entropy for exploration without too much noise
        
        Trade-off: Sample efficiency vs overfitting risk. Many epochs on small
        rollouts risks policy diverging from data distribution.
        """,
        "expected_behavior": """
        Should learn quickly initially. Risk of overfitting to recent experience.
        High n_epochs may cause policy to become too specialized. Watch for
        sudden performance drops indicating distribution shift issues.
        """,
    },
    
    "balanced": {
        "params": {
            "learning_rate": 2.5e-4,
            "n_steps": 1024,
            "batch_size": 64,
            "n_epochs": 8,
            "gamma": 0.995,
            "gae_lambda": 0.92,
            "clip_range": 0.15,
            "ent_coef": 0.005,
            "vf_coef": 0.5,
            "max_grad_norm": 0.5,
            "policy_kwargs": dict(net_arch=[64, 64]),
        },
        "justification": """
        Balanced configuration tuned for LunarLander characteristics.
        - learning_rate=2.5e-4: Slightly lower than default for stability
        - n_steps=1024: Moderate rollout for reasonable update frequency
        - n_epochs=8: Balanced updates (not too few, not too many)
        - gamma=0.995: Slightly higher for better credit assignment in landing
        - gae_lambda=0.92: Balance between bias and variance
        - clip_range=0.15: Slightly conservative for stable convergence
        - ent_coef=0.005: Small entropy bonus for continued exploration
        
        This config attempts to balance all trade-offs based on environment:
        - LunarLander has delayed rewards (landing) → higher gamma
        - Medium episode length → moderate n_steps
        - Need precision for landing → conservative clip_range
        """,
        "expected_behavior": """
        Should provide consistent, steady learning. Expected to achieve good
        final performance (~250+) with relatively low variance. Learning curve
        should be smooth with gradual improvement.
        """,
    },
}


def get_config(name: str) -> dict:
    """Get configuration by name."""
    if name not in CONFIGS:
        available = ", ".join(CONFIGS.keys())
        raise ValueError(f"Unknown config '{name}'. Available: {available}")
    return CONFIGS[name]


def get_all_config_names() -> list:
    """Get list of all configuration names."""
    return list(CONFIGS.keys())
