# MADDPG-Based Anti-Jamming Communication System

A Multi-Agent Deep Deterministic Policy Gradient (MADDPG) framework for intelligent anti-jamming in backscatter communication networks.

## Overview

This project applies cooperative multi-agent reinforcement learning to optimize communication between Source Users (SUs) and Destination Users (DUs) in the presence of a hostile jammer. Each agent independently learns to select a **reflection coefficient (α)** and **communication mode** (D2D or Relay) to maximize throughput while evading jamming interference.

The system leverages **Ambient Backscatter Communication** — SUs passively reflect the jammer's signal rather than transmitting actively, turning the adversarial signal into a communication carrier.

## Results

MADDPG outperforms all baselines after ~450 episodes of training:

| Method | Avg Reward | Success Rate | Throughput (bits/s/Hz) |
|---|---|---|---|
| Direct Transmission (DT) | 1.3715 | 0.932 | 0.3860 |
| Greedy Strategy | 1.4607 | 0.979 | 0.3808 |
| Frequency Hopping (FH) | 1.4551 | 0.946 | 0.4307 |
| **MADDPG (Agent)** | **1.9488** | **~0.98+** | **~0.75+** |

<p style="display: flex; justify-content: center; align-items: center;">
  <img src="training_results_with_throughput_20251106_114235.png" width="80%" alt=""/>
</p>

## Project Structure

```
├── main.py           # Training loop, hyperparameters, evaluation
├── maddpg.py         # Actor/Critic networks, MADDPGAgent class
├── environment.py    # Multi-agent comm environment
└── baselines.py      # DT, Greedy, and Frequency Hopping baselines
```

## Environment

- **Agents:** 5 SU-DU pairs operating concurrently
- **Area:** 120×120 m² grid, all nodes mobile (random walk each step)
- **Jammer:** Single hostile jammer, slow random movement
- **Relay Base Station (rBS):** Fixed at center, used in Relay mode
- **State (dim=8):** JNR, channel gains (log10), normalized SU-DU distance
- **Action (dim=2):** `[α ∈ [-1,1] → [0, α_max]]`, `[mode: D2D or Relay]`
- **Reward:** Shaped around SINR threshold with throughput bonus and energy penalty

## Key Components

**Actor Network:** 4-layer MLP (256→256→128→action) with LayerNorm + ReLU + Tanh output

**Critic Network:** Centralized, processes all agents' states+actions (5-layer MLP, input dim = `(state_dim + action_dim) × num_agents`)

**Training Enhancements:**
- Prioritized Experience Replay (PER)
- Expert-biased exploration (imitation from greedy policy during warmup)
- OU noise with annealing
- TD3-style target smoothing

## Hyperparameters

| Parameter | Value |
|---|---|
| Episodes | 450 |
| Steps/Episode | 1,000 |
| Batch Size | 256 |
| Replay Buffer | 150,000 |
| Actor LR | 0.0015 |
| Critic LR | 0.003 |
| Discount (γ) | 0.99 |
| Soft update (τ) | 0.01 |
| Warmup Steps | 5,000 |

## Baselines

- **Direct Transmission (DT):** Always transmits D2D with fixed α=0.2, ignores channel state
- **Greedy Strategy:** Picks D2D or Relay based on instantaneous SINR, fixed α=0.2
- **Frequency Hopping (FH):** Probabilistic channel hopping over 40 channels (10 jammed), expected reward computed analytically

## Installation

```bash
pip install torch numpy matplotlib
```

## Usage

```bash
python main.py
```

Training runs for 450 episodes × 1000 steps. Results and plots are saved automatically with a timestamp.

For faster training process, consider using platforms like Kaggle or Google Colab
