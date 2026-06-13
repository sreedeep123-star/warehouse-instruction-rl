import gymnasium as gym
from gymnasium import spaces
import numpy as np

class WarehouseEnv(gym.Env):
    """
    A custom environment where an agent must follow instructions to navigate 
    to specific shelves in a simulated warehouse.
    """
    metadata = {"render_modes": ["ansi"]}

    def __init__(self):
        super(WarehouseEnv, self).__init__()

        # Grid size definition (5x5 warehouse grid)
        self.grid_size = 5
        
        # Actions: 0: Up, 1: Down, 2: Left, 3: Right
        self.action_space = spaces.Discrete(4)

        # Multi-modal Observation Space: Agent position + Task Instruction
        # Instruction IDs: 0 = "Go to Item Alpha", 1 = "Go to Item Beta"
        self.observation_space = spaces.Dict({
            "agent_pos": spaces.Box(low=0, high=self.grid_size-1, shape=(2,), dtype=np.int32),
            "instruction": spaces.Discrete(2) 
        })

        # Fixed coordinates for shelves/items in the warehouse
        self.shelf_locations = {
            0: np.array([0, 4], dtype=np.int32),  # Item Alpha at top right
            1: np.array([4, 4], dtype=np.int32)   # Item Beta at bottom right
        }

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        
        # Always start the agent at the top-left corner [0, 0]
        self.agent_pos = np.array([0, 0], dtype=np.int32)
        
        # Randomly assign an instruction (0 or 1)
        self.current_instruction = self.np_random.choice([0, 1])
        self.target_pos = self.shelf_locations[self.current_instruction]
        
        self.timestep = 0
        self.max_timesteps = 20  # Prevent infinite loops during early training

        return self._get_obs(), self._get_info()

    def step(self, action):
        self.timestep += 1
        
        # Apply action and stay within grid boundaries
        if action == 0:   # Up
            self.agent_pos[0] = max(0, self.agent_pos[0] - 1)
        elif action == 1: # Down
            self.agent_pos[0] = min(self.grid_size - 1, self.agent_pos[0] + 1)
        elif action == 2: # Left
            self.agent_pos[1] = max(0, self.agent_pos[1] - 1)
        elif action == 3: # Right
            self.agent_pos[1] = min(self.grid_size - 1, self.agent_pos[1] + 1)

        # Check if agent reached the correct target shelf
        reached_target = np.array_equal(self.agent_pos, self.target_pos)
        
        # Reward Engineering
        if reached_target:
            reward = 10.0
            terminated = True
        else:
            reward = -0.1  # Step penalty to encourage finding the shortest path
            terminated = False

        # Truncate if agent takes too long
        truncated = self.timestep >= self.max_timesteps
        
        return self._get_obs(), reward, terminated, truncated, self._get_info()

    def _get_obs(self):
        return {
            "agent_pos": self.agent_pos.copy(),
            "instruction": int(self.current_instruction)
        }

    def _get_info(self):
        # Useful debugging metrics
        return {
            "distance_to_target": int(np.sum(np.abs(self.agent_pos - self.target_pos)))
        }
