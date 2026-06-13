import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random
from collections import deque

class QNetwork(nn.Module):
    """
    Deep Q-Network that takes the concatenated multi-modal state representation
    and outputs Q-values for each possible action.
    """
    def __init__(self, state_dim, action_dim):
        super(QNetwork, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(state_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, action_dim)
        )
        
    def forward(self, x):
        return self.network(x)


class DQNAgent:
    def __init__(self, action_dim=4, lr=1e-3, gamma=0.99, buffer_size=10000, batch_size=64):
        self.action_dim = action_dim
        self.gamma = gamma
        self.batch_size = batch_size
        
        # State dimension = 2 (pos_x, pos_y) + 2 (one-hot encoded instruction) = 4
        self.state_dim = 4 
        
        # Main network and Target network (for training stability)
        self.q_network = QNetwork(self.state_dim, self.action_dim)
        self.target_network = QNetwork(self.state_dim, self.action_dim)
        self.target_network.load_state_dict(self.q_network.state_dict())
        
        self.optimizer = optim.Adam(self.q_network.parameters(), lr=lr)
        self.memory = deque(maxlen=buffer_size)
        
        # Exploration parameters
        self.epsilon = 1.0
        self.epsilon_decay = 0.995
        self.epsilon_min = 0.05

    def preprocess(self, obs):
        """
        Converts the multi-modal Dict observation into a single flat tensor.
        Splits position and one-hot encodes the text/discrete instruction.
        """
        pos = obs["agent_pos"]
        instruction = obs["instruction"]
        
        # One-hot encoding for instruction (0 -> [1, 0], 1 -> [0, 1])
        one_hot_instruction = np.zeros(2, dtype=np.float32)
        one_hot_instruction[instruction] = 1.0
        
        # Concatenate position and instruction mapping
        flat_state = np.concatenate([pos, one_hot_instruction]).astype(np.float32)
        return torch.FloatTensor(flat_state)

    def select_action(self, state_obs):
        """Epsilon-greedy action selection."""
        if random.random() < self.epsilon:
            return random.randint(0, self.action_dim - 1)
        
        state_tensor = self.preprocess(state_obs).unsqueeze(0) # Add batch dimension
        with torch.no_grad():
            q_values = self.q_network(state_tensor)
        return int(torch.argmax(q_values).item())

    def store_transition(self, state, action, reward, next_state, done):
        """Saves a transition experience to memory."""
        self.memory.append((state, action, reward, next_state, done))

    def train_step(self):
        """Samples a batch from memory and performs one gradient descent update."""
        if len(self.memory) < self.batch_size:
            return None # Not enough experiences yet
            
        batch = random.sample(self.memory, self.batch_size)
        
        # Extract and preprocess batches
        states = torch.stack([self.preprocess(s[0]) for s in batch])
        actions = torch.LongTensor([s[1] for s in batch]).unsqueeze(1)
        rewards = torch.FloatTensor([s[2] for s in batch]).unsqueeze(1)
        next_states = torch.stack([self.preprocess(s[3]) for s in batch])
        dones = torch.FloatTensor([s[4] for s in batch]).unsqueeze(1)
        
        # Current Q-values predicted by the main network
        current_q = self.q_network(states).gather(1, actions)
        
        # Max Q-values for next states predicted by target network
        with torch.no_grad():
            next_q = self.target_network(next_states).max(1)[0].unsqueeze(1)
            target_q = rewards + (self.gamma * next_q * (1 - dones))
            
        # Compute Mean Squared Error Loss
        loss = nn.MSELoss()(current_q, target_q)
        
        # Optimize the model
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        # Decay exploration rate
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay
            
        return loss.item()

    def update_target_network(self):
        """Synchronizes the target network weights with the main network."""
        self.target_network.load_state_dict(self.q_network.state_dict())
