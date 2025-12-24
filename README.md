# PPO for LunarLander-v2

## Assignment 4: Reinforcement Learning (CSE 682)

This project implements **Proximal Policy Optimization (PPO) from scratch** using PyTorch for the LunarLander-v2 continuous control task with Weights & Biases experiment tracking.

## Key Features

- **Custom PPO Implementation**: Actor-Critic network, GAE, PPO clipping - all implemented from scratch
- **5 Hyperparameter Configurations**: Baseline, Conservative, Aggressive, Sample-Efficient, Balanced
- **W&B Integration**: Full experiment tracking and visualization
- **Reproducible**: Fixed random seeds for all experiments

## Project Structure

```
PPO/
├── requirements.txt          # Dependencies (PyTorch, Gymnasium, W&B)
├── README.md                 # This file
├── configs/
│   └── experiments.py        # 5 PPO configurations with justifications
├── src/
│   ├── train.py              # Custom PPO implementation + training
│   ├── evaluate.py           # Evaluation script
│   └── utils/
│       └── plotting.py       # Visualization utilities
├── experiments/              # Saved models (.pt files)
├── plots/                    # Generated figures
```

## Setup

1. **Create a virtual environment** (recommended):
   ```bash
   python -m venv venv
   source venv/bin/activate  # Linux/Mac
   # or: venv\Scripts\activate  # Windows
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Login to Weights & Biases**:
   ```bash
   wandb login
   ```

## Training

### Train a Single Configuration
```bash
python src/train.py --config baseline --timesteps 300000 --seed 42
```

### Train All 5 Configurations
```bash
python src/train.py --config all --timesteps 300000 --seed 42
```

### Available Configurations
- `baseline` - Default SB3 PPO settings
- `conservative` - Low learning rate, small clip range for stability
- `aggressive` - High entropy, larger clip range for exploration
- `sample_efficient` - Larger batch, more epochs per rollout
- `balanced` - Tuned configuration for LunarLander

### Command Line Arguments
```
--config        Configuration name or 'all' (default: baseline)
--timesteps     Total training timesteps (default: 300000)
--seed          Random seed (default: 42)
--eval-freq     Evaluation frequency in timesteps (default: 10000)
--wandb-project W&B project name (default: ppo-lunar-lander)
```

## Evaluation

### Evaluate a Single Model
```bash
python src/evaluate.py --model experiments/baseline/model.zip --episodes 20
```

### Evaluate All Models
```bash
python src/evaluate.py --all --episodes 20
```

### Watch Agent (with rendering)
```bash
python src/evaluate.py --model experiments/balanced/model.zip --episodes 5 --render
```

## Generate Plots

```bash
# Generate all plots
python src/utils/plotting.py --experiments-dir experiments --output plots

# Generate specific plot
python src/utils/plotting.py --plot learning  # Learning curves
python src/utils/plotting.py --plot scores    # Final score comparison
python src/utils/plotting.py --plot stability # Stability analysis
```

## Reproducibility

All experiments use a fixed random seed (default: 42) for reproducibility. To reproduce results:

```bash
# Run all experiments with the same seed
python src/train.py --config all --timesteps 300000 --seed 42
```

## Weights & Biases

Training metrics are logged to W&B:
- `train/episode_reward` - Episode rewards during training
- `eval/mean_reward` - Mean reward from periodic evaluations
- `train/policy_loss`, `train/value_loss` - PPO losses
- `train/entropy_loss`, `train/approx_kl` - PPO-specific metrics

## Author

Syed Saad Hasan Emad - IBA Karachi  
Course: CSE 682 Reinforcement Learning  
Instructor: Dr. Syed Ali Raza
