# Towards Intelligible Human-Robot Interaction: An Active Inference Approach to Occluded Pedestrian Scenarios

<!-- [![Conference](https://img.shields.io/badge/HRI-2026-blue)](https://humanrobotinteraction.org/2026/) -->

This repository contains the official implementation of the paper **Towards Intelligible Human-Robot Interaction: An Active Inference Approach to Occluded Pedestrian Scenarios** accepted to the **21st ACM/IEEE International Conference on Human-Robot Interaction (HRI 2026)**.

## Abstract

The sudden appearance of occluded pedestrians presents a critical safety challenge in autonomous driving. Conventional rule-based or purely data-driven approaches struggle with the inherent high uncertainty of these long-tail scenarios. To tackle this challenge, we propose a novel framework grounded in Active Inference, which endows the agent with a human-like, belief-driven mechanism. Our framework leverages a Rao-Blackwellized Particle Filter (RBPF) to efficiently estimate the pedestrian's hybrid state. To emulate human-like cognitive processes under uncertainty, we introduce a Conditional Belief Reset mechanism and a Hypothesis Injection technique to explicitly model beliefs about the pedestrian's multiple latent intentions. Planning is achieved via a Cross-Entropy Method (CEM) enhanced Model Predictive Path Integral (MPPI) controller, which synergizes the efficient, iterative search of CEM with the inherent robustness of MPPI. Simulation experiments demonstrate that our approach significantly reduces the collision rate compared to reactive, rule-based, and reinforcement learning (RL) baselines, while also exhibiting explainable and human-like driving behavior that reflects the agent's internal belief state.

![Framework](assets/framework.png)

## Installation

1. Clone this repository.
2. Install the required dependencies:

```bash
pip install -r requirements.txt
```

> **Note:** This project relies heavily on [JAX](https://github.com/google/jax) for high-performance geometric computations and probability density functions, and [PyTorch](https://pytorch.org/) for RL baselines.

## Project Structure

The codebase is organized into the following modules:

- **`cogni_drive/`**: The main Python package.
  - **`core/`**: Fundamental algorithms and utilities.
    - Includes JAX-based implementations for `geometry`, `collision` detection, `kalman_filter`, and `probability` distributions.
  - **`interfaces/`**: Essential interfaces for Agent-Environment interaction, abstracted based on the definition of the Markov Blanket (e.g., Action, Sensation).
  - **`blueprints/`**: Definitions of common tools and components (e.g., Planners) potentially used across systems.
  - **`systems/`**: Core system implementations.
    - **`agents/`**: Agent architectures including the proposed Active Inference agent, as well as Reactive, Rule-based, and RL baselines.
    - **`environments/`**: Simulation environments, specifically the `occluded_pedestrian` scenarios.

- **`scripts/`**: Demonstration and benchmarking scripts.
  - **`demo_agent.ipynb`**: General demonstration of the agent.
  - **`aif_agent/`**: Specific demos for the Active Inference agent under various scenarios (e.g., `demo_agent_sudden_appearance.ipynb`, `demo_agent_hesitation.ipynb`).
  - **`demo_rl_agent.ipynb`**: Demonstration of the Reinforcement Learning baseline.
  - **`demo_agent_rule.ipynb`** / **`demo_agent_reactive.ipynb`**: Baselines demos.

## Usage

To run the demonstrations, start the Jupyter Notebook server:

```bash
jupyter notebook scripts/demo_agent.ipynb
```

You can also explore specific behaviors in the `scripts/aif_agent/` directory to see how the agent handles different pedestrian intentions (e.g., feint and retreat, hidden acceleration).

## Citation

If you use this code in your research, please cite our HRI 2026 paper:

```bibtex
@inproceedings{chen2026intelligible,
  author    = {Chen, Kai and Huang, Yuyao and Chen, Guang},
  title     = {Towards Intelligible Human-Robot Interaction: An Active Inference Approach to Occluded Pedestrian Scenarios},
  booktitle = {Proceedings of the 21st ACM/IEEE International Conference on Human-Robot Interaction (HRI '26)},
  year      = {2026},
  month     = {March},
  publisher = {ACM},
  address   = {New York, NY, USA},
  location  = {Edinburgh, Scotland Uk},
  pages     = {10 pages},
  doi       = {10.1145/3757279.3788670}
}
```
