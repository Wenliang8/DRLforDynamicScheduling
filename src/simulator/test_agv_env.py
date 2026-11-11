from agv_env import AGVEnv

env = AGVEnv(num_agvs=3)
state = env.reset()

for step in range(10):
    action = 0  # always choose AGV 0 for testing
    next_state, reward, done = env.step(action)
    print(f"Step {step}, Reward: {reward}, Done: {done}")
