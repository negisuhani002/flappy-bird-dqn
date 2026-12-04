# Flappy Bird using Deep Q-Network (DQN)

## Overview
This project implements a Deep Q-Network (DQN) agent to learn and play Flappy Bird using Reinforcement Learning and PyTorch.

The project covers neural network-based Q-value estimation, ε-greedy action selection, Experience Replay, Target Networks, training, and evaluation of the learned policy.

## Environment
- Environment: `FlappyBird-v0`
- Observation Space: 12 features
- Action Space: 2 actions
- Algorithm: Deep Q-Network (DQN)
- Goal: Navigate through pipes and maximize cumulative reward.

## Technologies Used
- Python
- PyTorch
- Gymnasium
- Flappy Bird Gymnasium
- NumPy
- PyYAML

## Project Workflow

### 1. Environment Setup
- Created the Flappy Bird environment using Gymnasium.
- Initialized the state and action dimensions.
- Configured the environment for training and visualization.

### 2. Hyperparameter Configuration
- Learning rate (α): 0.001
- Discount factor (γ): 0.99
- Initial exploration rate (ε): 1.0
- Minimum exploration rate: 0.05
- Epsilon decay: 0.9995
- Mini-batch size: 32
- Replay memory capacity: 100,000

### 3. DQN Implementation
- Implemented a neural network using PyTorch to estimate Q-values.
- Used ReLU activation in the hidden layer.
- Selected actions using an ε-greedy policy.

### 4. Experience Replay
- Stored state, action, reward, next state, and termination information in a replay memory buffer.
- Randomly sampled mini-batches to train the network.
- Used replay memory to reduce correlations between consecutive experiences.

### 5. Target Network
- Maintained a separate target network for stable Q-value estimation.
- Periodically synchronized the target network with the policy network.

### 6. Training and Evaluation
- Trained the agent through repeated interactions with the environment.
- Used the learned policy to select actions during evaluation.
- Monitored episode rewards to assess learning performance.

## Key Learnings
- Understanding Deep Q-Networks (DQN)
- Implementing neural networks for Q-value estimation
- Understanding Experience Replay and Target Networks
- Balancing exploration and exploitation using ε-greedy policy
- Applying Bellman equation for Q-value updates
- Training and evaluating Reinforcement Learning agents using Gymnasium

## Conclusion
This project provided practical experience in Deep Reinforcement Learning by implementing a DQN agent to play Flappy Bird. It helped demonstrate how neural networks, Experience Replay, and Target Networks can be combined to learn an effective policy through interaction with an environment.
