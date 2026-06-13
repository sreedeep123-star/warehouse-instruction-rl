# Instruction-Following Reinforcement Learning Agent for Warehouse Robotics

An implementation of a goal-conditioned Deep Q-Network (DQN) agent designed to solve autonomous navigation tasks within a simulated warehouse environment. Built using **PyTorch** and **Gymnasium**, this project demonstrates multi-modal state processing (fusing spatial coordinates with discrete textual/categorical instructions) and robust reward engineering—core components highly relevant to industrial robotics and fulfillment automation.

---

## 🚀 Key Features

* **Custom Gymnasium Environment:** A $5 \times 5$ GridWorld warehouse simulating obstacle-free paths to variable target shelves.
* **Multi-Modal State Fusion:** Features a preprocessing pipeline that one-hot encodes textual/discrete mission instructions and concatenates them with spatial state coordinates before feeding them into the network.
* **Stable Deep Q-Learning:** Implements experience replay buffers and a decoupled target network architecture to stabilize value-function convergence.
* **Reward Engineering:** Utilizes a custom sparse-reward mechanism with a continuous step penalty ($-0.1$) to force the agent to discover mathematically optimal trajectories.

---

## 📂 Repository Structure

```text
warehouse_rl/
│
├── env/
│   ├── __init__.py
│   └── warehouse_env.py     # Custom Gymnasium environment mapping positions & targets
│
├── agents/
│   ├── __init__.py
│   └── dqn_agent.py         # PyTorch DQN architecture & experience replay buffer
│
├── train.py                 # Main training loop with tracking and synchronization
├── evaluate.py              # Zero-exploration evaluation script for computing success metrics
├── warehouse_dqn.pth        # Saved production weights of the trained model
└── learning_curve.png       # Training convergence visualization plot
