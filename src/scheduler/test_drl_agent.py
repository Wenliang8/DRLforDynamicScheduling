from drl_agent import DRLAgent
import numpy as np

# Fake environment dimensions
state_dim = 5
action_dim = 3

agent = DRLAgent(state_dim, action_dim)

# Create fake state
state = np.random.rand(state_dim)

# Test action selection
action = agent.choose_action(state)
print("Action chosen:", action)

# Create fake transition
next_state = np.random.rand(state_dim)
reward = 1.0

agent.store(state, action, reward, next_state)

# Try learning
agent.learn()

print("DRL agent test completed successfully.")
