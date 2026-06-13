import torch
import numpy as np
from env.warehouse_env import WarehouseEnv
from agents.dqn_agent import DQNAgent

def evaluate_agent(num_episodes=100):
    env = WarehouseEnv()
    agent = DQNAgent(action_dim=4)
    
    # Load the trained weights and set evaluation mode
    agent.q_network.load_state_dict(torch.load("warehouse_dqn.pth"))
    agent.q_network.eval()
    
    # Force agent to only take greedy actions (no exploration)
    agent.epsilon = 0.0 
    
    success_count = 0
    total_steps = []
    
    print(f"Evaluating trained agent over {num_episodes} test episodes...\n")
    
    for episode in range(1, num_episodes + 1):
        state, info = env.reset()
        done = False
        steps = 0
        
        while not done:
            action = agent.select_action(state)
            next_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            state = next_state
            steps += 1
            
            if terminated: # Hit the correct shelf
                success_count += 1
                
        total_steps.append(steps)
        
    success_rate = (success_count / num_episodes) * 100
    avg_steps = np.mean(total_steps)
    
    print("--- Evaluation Results ---")
    print(f"Success Rate:         {success_rate:.1f}%")
    print(f"Average Steps Taken:  {avg_steps:.2f} steps")
    print("--------------------------")

if __name__ == "__main__":
    evaluate_agent()
