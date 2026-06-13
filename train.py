import numpy as np
import matplotlib.pyplot as plt
from env.warehouse_env import WarehouseEnv
from agents.dqn_agent import DQNAgent

def train_agent(num_episodes=600, target_update_freq=10):
    env = WarehouseEnv()
    agent = DQNAgent(action_dim=4, lr=0.001, batch_size=64)
    
    rewards_history = []
    moving_avg_rewards = []
    losses = []
    
    print("Starting training... Watch the agent learn to navigate the warehouse!\n")
    
    for episode in range(1, num_episodes + 1):
        state, info = env.reset()
        episode_reward = 0
        done = False
        
        while not done:
            # 1. Action selection (Epsilon-greedy)
            action = agent.select_action(state)
            
            # 2. Step environment
            next_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            
            # 3. Store experience
            agent.store_transition(state, action, reward, next_state, done)
            
            # 4. Train network
            loss = agent.train_step()
            if loss is not None:
                losses.append(loss)
                
            state = next_state
            episode_reward += reward
            
        rewards_history.append(episode_reward)
        
        # Calculate a 50-episode moving average to track steady improvement
        if len(rewards_history) >= 50:
            avg = np.mean(rewards_history[-50:])
        else:
            avg = np.mean(rewards_history)
        moving_avg_rewards.append(avg)
        
        # Periodically sync target network
        if episode % target_update_freq == 0:
            agent.update_target_network()
            
        # Print progress metrics every 50 episodes
        if episode % 50 == 0:
            print(f"Episode {episode:3d}/{num_episodes} | "
                  f"Moving Avg Reward: {avg:6.2f} | "
                  f"Epsilon: {agent.epsilon:.3f}")
            
    print("\nTraining completed successfully!")
    
    # Save the trained model weights
    import torch
    torch.save(agent.q_network.state_dict(), "warehouse_dqn.pth")
    print("Trained model saved as 'warehouse_dqn.pth'")
    
    return rewards_history, moving_avg_rewards

if __name__ == "__main__":
    rewards, moving_avgs = train_agent()
    
    # Generate the performance plot
    plt.figure(figsize=(10, 5))
    plt.plot(rewards, alpha=0.3, label="Episode Reward", color="gray")
    plt.plot(moving_avgs, label="50-Ep Moving Average", color="blue", linewidth=2)
    plt.title("DQN Learning Curve: Warehouse Instruction-Following Agent")
    plt.xlabel("Episode")
    plt.ylabel("Reward")
    plt.legend()
    plt.grid(True)
    plt.savefig("learning_curve.png")
    print("Learning curve visualization saved as 'learning_curve.png'")
